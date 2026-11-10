"""第六版无训练测试：历史费率、因果特征、净收益标签和真实成交一致性。"""

import argparse
from dataclasses import replace, asdict
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from test_research_v2 import synthetic_stream
from sc_features_v2 import make_decisions
from fees import Fees
from market import Execution, execution_features, executable_labels, backtest
from models import SPECS, estimator, predict
from train import configurations, choose_threshold, passed, main
from audit import label_checks, trade_checks, equal
import train as training
import audit as auditing


class FixedPrediction:
    """可序列化的固定预测替身；没有fit方法，不可能训练。"""

    def predict(self, x):
        """输出固定值，只用于检验文件、回测和审计流程是否衔接。"""
        return np.full(len(x), 10.)


def decisions(times=(0,)):
    """每个时间点给定强做多预测，仅测试撮合不拟合模型。"""
    return pd.DataFrame({"ts_ns": np.rint(np.array(times) * 1e9).astype(np.int64), "trade_date": "2026-06-15",
                         "session_id": "s", "close_ns": int(100e9), "spread": 1., "pred_long": 10., "pred_short": -10.})


def books(seconds=(0, .5, 1, 5.5, 8.5, 10.5, 20, 20.5, 25.5), bid=None):
    """构造精确一跳盘口，量为整数手。"""
    seconds = np.array(seconds)
    bid = np.full(len(seconds), 100.) if bid is None else np.array(bid)
    return {"s": pd.DataFrame({"ts_ns": np.rint(seconds * 1e9).astype(np.int64), "bid_price1": bid,
                                "ask_price1": bid + .1, "bid_volume1": 5., "ask_volume1": 5.})}


class FeeTests(unittest.TestCase):
    """费率以交易日、合约和开平性质为键。"""

    def test_historical_and_effective_date(self):
        """不能把25日生效降费套到24日的交易。"""
        fees = Fees()
        self.assertEqual(fees.round_trip("2026-06-24", "2026-06-24"), (40., 240.))
        self.assertEqual(fees.round_trip("2026-06-25", "2026-06-25"), (20., 0.))
        self.assertEqual(fees.round_trip("2026-06-23", "2026-06-24"), (40., 40.))
        self.assertFalse(fees.account_confirmed)

    def test_broker_addons_are_separate(self):
        """用户明确提供加收后才可标注账户口径。"""
        fees = Fees(1., 2., 3.)
        self.assertEqual(fees.round_trip("2026-06-15", "2026-06-15"), (41., 242.))
        self.assertTrue(Fees(0, 0, 0).account_confirmed)
        with self.assertRaises(ValueError):
            Fees(1.)
        with self.assertRaises(ValueError):
            Fees(-1, 0, 0)

    def test_unknown_contract_or_date_is_not_extrapolated(self):
        """必须拒绝任意外推费率。"""
        for day, contract in [("2026-09-17", "sc2608"), ("2026-06-15", "sc2609")]:
            with self.assertRaises(ValueError):
                Fees().exchange(day, contract)


class CausalTests(unittest.TestCase):
    """执行特征只来自当前及历史，不跨异常片段。"""

    def test_feature_prefix(self):
        """截断未来后新增14个因子的历史前缀不变。"""
        stream = synthetic_stream(240)
        d, _ = make_decisions(stream)
        full, names = execution_features(d, stream)
        last = d.ts_ns.iloc[40]
        partial, _ = execution_features(d[d.ts_ns <= last], stream[stream.ts_ns <= last])
        self.assertEqual(len(names), 14)
        pd.testing.assert_frame_equal(full[full.ts_ns <= last][names].reset_index(drop=True), partial[names].reset_index(drop=True))

    def test_reset_feature_context(self):
        """异常后不能保留异常前的快照间隔历史。"""
        stream = synthetic_stream(240)
        stream.loc[120, "feature_valid"] = False
        d, _ = make_decisions(stream)
        full, _ = execution_features(d, stream)
        self.assertTrue(np.isfinite(full.filter(regex='^exec_').to_numpy()).all())
        self.assertFalse(((full.ts_ns > stream.ts_ns.iloc[120]) & (full.ts_ns < stream.ts_ns.iloc[120] + int(30e9))).any())


class ExecutionTests(unittest.TestCase):
    """标签必须与成交方式及费用完全对应。"""

    def test_label_and_trade_match_both_directions(self):
        """固定价差一跳加双边滑点两跳及2.8跳费用，合计亏580元。"""
        for slip in (0, 1, 2):
            for sign in (1, -1):
                d, q = decisions(), books()
                d["pred_long"], d["pred_short"] = (10., -10.) if sign == 1 else (-10., 10.)
                config = replace(Execution(), slip_ticks=slip)
                labels = executable_labels(d, q, Fees(), config)
                t, a = backtest(d, q, Fees(), 5, .5, config)
                self.assertEqual(a["unresolved_positions"], 0)
                self.assertEqual(t.open_fee_cny.iloc[0], 40.)
                self.assertEqual(t.close_fee_cny.iloc[0], 240.)
                self.assertAlmostEqual(t.net_cny.iloc[0], -100 - 200 * slip - 280)
                side = "long" if sign == 1 else "short"
                self.assertAlmostEqual(labels[f"target_5_{side}"].iloc[0], t.net_cny.iloc[0] / 100)
                self.assertEqual(str(labels.target_5_exit_ns.dtype), "Int64")

    def test_next_quote_has_real_latency(self):
        """不能用发信号时便宜的价格成交，也不能用中间价成交。"""
        q = books(bid=[100, 101, 101, 101, 101, 101, 101, 101, 101])
        t, _ = backtest(decisions(), q, Fees(), 5, .5)
        self.assertAlmostEqual(t.entry_price.iloc[0], 101.2)
        self.assertEqual(t.entry_ns.iloc[0], int(.5e9))
        self.assertEqual(t.exit_ns.iloc[0], int(5.5e9))

    def test_cancelled_order_labels_are_zero(self):
        """不可成交的信号没有仓位收益，仍保留在决策流。"""
        q = books(seconds=[0, 3, 6, 9, 11])
        d = decisions()
        label = executable_labels(d, q, Fees())
        self.assertEqual(label.target_5_entry_state.iloc[0], "cancelled")
        self.assertEqual(label.target_5_long.iloc[0], 0.)
        t, a = backtest(d, q, Fees(), 5, .5)
        self.assertTrue(t.empty)
        self.assertEqual(a["entry_timeout"], 1)

    def test_spread_widens_at_entry(self):
        """入场价差限制与标签取消条件相同。"""
        q = books()
        q["s"].loc[1, "ask_price1"] += .4
        labels = executable_labels(decisions(), q, Fees())
        self.assertEqual(labels.target_5_long.iloc[0], 0.)
        self.assertEqual(backtest(decisions(), q, Fees(), 5, .5)[1]["entry_spread_cancel"], 1)

    def test_missing_exit_keeps_decision_and_open_position(self):
        """不能因未来数据不完整预先删掉开仓机会。"""
        q, d = books(seconds=[0, .5, 1]), decisions()
        labels = executable_labels(d, q, Fees())
        self.assertEqual(len(labels), len(d))
        self.assertTrue(pd.isna(labels.target_5_long.iloc[0]))
        t, a = backtest(labels, q, Fees(), 5, .5)
        self.assertEqual(a["unresolved_positions"], 1)
        self.assertEqual(len(a["open_positions"]), 1)
        self.assertTrue(t.empty)

    def test_late_exit_kept_in_label_and_pnl(self):
        """迟到退出的损失不能被标签容差消掉。"""
        d, q = decisions(), books(seconds=[0, .5, 1, 12], bid=[100, 100, 100, 99])
        labels = executable_labels(d, q, Fees())
        t, a = backtest(d, q, Fees(), 5, .5)
        self.assertEqual(a["late_exits"], 1)
        self.assertAlmostEqual(labels.target_5_long.iloc[0], t.net_cny.iloc[0] / 100)

    def test_future_targets_cannot_change_orders(self):
        """交易函数无论标签被改成什么都不改变决策。"""
        d, q = decisions(), books()
        old, _ = backtest(d, q, Fees(), 5, .5)
        d["target_5_long"], d["evaluation_anchor"] = np.nan, False
        new, _ = backtest(d, q, Fees(), 5, .5)
        pd.testing.assert_frame_equal(old, new)

    def test_daily_stop_and_disabled_gate(self):
        """触线不再开仓；零交易不应伪称盈利。"""
        t, a = backtest(decisions([0, 20]), books(), Fees(), 5, .5, replace(Execution(), daily_loss=500))
        self.assertEqual(len(t), 1)
        self.assertEqual(a["daily_blocks"], 1)
        self.assertTrue(backtest(decisions(), books(), Fees(), 5, .5, enabled=False)[0].empty)

    def test_probability_gate_is_additional(self):
        """盈利概率模型不以类别平衡后的分数冒充真实概率。"""
        d = decisions()
        d["profit_probability_long"], d["profit_probability_short"] = .3, .2
        self.assertTrue(backtest(d, books(), Fees(), 5, .5)[0].empty)

    def test_invalid_probability_cannot_open_positions(self):
        """缺失、越界或单侧概率必须报错，不能绕过概率门槛。"""
        for value in (np.nan, -1, 1.01):
            d = decisions()
            d["profit_probability_long"], d["profit_probability_short"] = value, .5
            with self.assertRaises(ValueError):
                backtest(d, books(), Fees(), 5, .5)
        d = decisions()
        d["profit_probability_long"] = .8
        with self.assertRaises(ValueError):
            backtest(d, books(), Fees(), 5, .5)


class ModelTests(unittest.TestCase):
    """只使用构造和推理替身，禁止测试偷偷训练。"""

    def test_construction_and_budget(self):
        """固定30组且线程参数可构造。"""
        self.assertEqual(len(configurations({"features": {"a": ["x"], "b": ["x"]}})), 30)
        for spec in SPECS:
            self.assertTrue(hasattr(estimator(spec, 4), "predict"))

    def test_prediction_is_label_blind(self):
        """模型推理不会读目标列。"""
        d = decisions()
        d["x"] = 1.
        bundle = {"features": ["x"], "lower": pd.Series({"x": 0.}), "upper": pd.Series({"x": 2.}),
                  "models": {side: SimpleNamespace(predict=lambda x: x[:, 0]) for side in ("long", "short")}, "classifiers": {}}
        old = predict(bundle, d)
        d["target_5_long"] = 999.
        pd.testing.assert_frame_equal(old, predict(bundle, d))

    def test_zero_trades_are_not_profitable(self):
        """正收益样本不足或零交易都否决门控。"""
        for n, pnl in [(0, 0), (1, 1000), (30, -1)]:
            self.assertFalse(passed([{"trades": n, "net_cny": pnl, "unresolved_positions": 0}]))

    def test_plan_only_does_not_train(self):
        """检查计划必须能在任何拟合都会报错的情况下执行。"""
        p = {"configs": list(range(30)), "prepared": {"features": {"a": ["x"]}, "fee_basis": "测试", "execution": {}}}
        with patch("train.plan", return_value=p), patch("train.fit", side_effect=AssertionError("禁止训练")), patch("builtins.print"):
            main(argparse.Namespace(workers=1, threads=1, plan_only=True, resume=False))


class AuditTests(unittest.TestCase):
    """用可辨认错误检查独立审计，全部使用人工数据，不训练模型。"""

    def test_independent_label_check_detects_corruption(self):
        """标签被改为盈利后，独立报价计算必须发现问题。"""
        q, f, ex = books(), Fees(), Execution()
        d = executable_labels(decisions(), q, f, ex)
        self.assertEqual(label_checks(d, q, f, ex)["label_values"], 6)
        d.loc[0, "target_5_long"] += 1
        with self.assertRaises(AssertionError):
            label_checks(d, q, f, ex)

    def test_independent_trade_check_detects_mid_fill_and_fee_error(self):
        """逐笔审计必须拒绝中间价成交与错误费用。"""
        q, d, f, ex = books(), decisions(), Fees(), Execution()
        t, _ = backtest(d, q, f, 5, .5, ex)
        self.assertEqual(trade_checks(t, d, q, f, 5, .5, ex), 1)
        wrong = t.copy()
        wrong.loc[0, "entry_price"] = 100.05
        with self.assertRaises(AssertionError):
            trade_checks(wrong, d, q, f, 5, .5, ex)
        wrong = t.copy()
        wrong.loc[0, "close_fee_cny"] = 20
        with self.assertRaises(AssertionError):
            trade_checks(wrong, d, q, f, 5, .5, ex)

    def test_timestamp_precision(self):
        """真实日期的大纳秒整数不得转换浮点后比较。"""
        q, d = books(), decisions()
        offset = 1781485200123456789
        q["s"]["ts_ns"] += offset
        d["ts_ns"] += offset
        d["close_ns"] += offset
        t, _ = backtest(d, q, Fees(), 5, .5)
        self.assertEqual(trade_checks(t, d, q, Fees(), 5, .5, Execution()), 1)

    def test_metrics_comparison_rejects_missing_keys(self):
        """不能忽略未平仓之类的缺失字段。"""
        with self.assertRaises(AssertionError):
            equal({"net_cny": 0, "unresolved_positions": 1}, {"net_cny": 0})

    def test_artifact_pipeline_with_non_training_stubs(self):
        """人工七行数据和固定预测替身贯通保存、冻结、回测及独立审计，不训练。"""
        pieces, quotes = [], {}
        for i, day in enumerate(training.DATES):
            d, q = decisions(), books()["s"]
            offset = 1781485200123456789 + i * int(86400e9)
            d["ts_ns"] += offset
            d["close_ns"] += offset
            d["trade_date"], d["session_id"] = day, day
            d["x"], d["z"] = 1., 2.
            q["ts_ns"] += offset
            quotes[day] = q
            pieces.append(d.drop(columns=["pred_long", "pred_short"]))
        data = executable_labels(pd.concat(pieces, ignore_index=True), quotes, Fees())
        prepared = {"features": {"a": ["x"], "b": ["x", "z"]}, "fees": asdict(Fees()),
                    "execution": asdict(Execution()), "fee_basis": "人工测试"}
        experiment = {"prepared": prepared, "configs": configurations(prepared), "threads_per_model": 1, "boundary": "人工测试"}

        def bundle_without_training(config, frame, features, threads):
            """直接组装固定输出与已知统计，不拟合参数。"""
            h = config["horizon"]
            means = {s: float(frame.groupby("trade_date")[f"target_{h}_{s}"].mean().mean()) for s in ("long", "short")}
            return {"config": config, "features": features, "lower": frame[features].quantile(.005),
                    "upper": frame[features].quantile(.995), "training_dates": sorted(frame.trade_date.unique()),
                    "training_rows": len(frame), "training_means": means,
                    "models": {s: FixedPrediction() for s in ("long", "short")},
                    "classifiers": {s: .6 for s in ("long", "short")} if config["spec"]["kind"] == "hurdle" else {}}

        with tempfile.TemporaryDirectory(prefix="sc_v6_no_training_") as folder:
            root = Path(folder)
            destination = root / "train"
            for name in ("search", "models", "predictions", "trades"):
                (destination / name).mkdir(parents=True)
            training.dump(destination / "experiment_plan.json", experiment)
            with patch.object(training, "load_context", return_value=(data, quotes)), \
                 patch.object(training, "fit", side_effect=bundle_without_training), \
                 patch.object(training, "ROOT", root), patch.object(auditing, "OUT", root), \
                 patch.object(auditing, "plan", return_value=experiment), patch("builtins.print"):
                records = [training.search(c, prepared, 1, destination) for c in experiment["configs"]]
                training.save_table(records, destination)
                training.finalize(records, experiment, destination)
                auditing.audit_training(data, quotes)
            self.assertEqual(auditing.read(destination / "独立审计.json")["configs"], 30)


if __name__ == "__main__":
    unittest.main()
