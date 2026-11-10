"""第五版不训练测试：输入时间结构、预测周期、配置和撮合对齐。"""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from test_research_v2 import book, decision, synthetic_stream
from sc_features_v2 import make_decisions
from sc_inputs_v5 import temporal_inputs, input_catalog
from sc_models_v5 import SPECS, specs_for, make_config, restrict_training, predict_candidate, estimator_for
from sc_backtest_v2 import simulate, TRADE_COLUMNS
from sc_backtest_v5 import simulate_horizon
from run_research_v5 import mark_evaluation, rank_results, run


class InputStructureTests(unittest.TestCase):
    """历史多帧必须按过去时间匹配，不能跨异常段或删除缺帧决策。"""

    def test_temporal_prefix_is_causal(self):
        """多帧输入在截断未来后仍与原前缀一致。"""
        stream = synthetic_stream(240)
        d, _ = make_decisions(stream)
        sets = {"候选144": ["imbalance_l1", "momentum_3s"], "基线176": ["spread", "momentum_3s"]}
        full = temporal_inputs(d, stream, sets)
        last = d.ts_ns.iloc[55]
        prefix = temporal_inputs(d[d.ts_ns<=last], stream[stream.ts_ns<=last], sets)
        pd.testing.assert_frame_equal(full[full.ts_ns<=last].reset_index(drop=True), prefix)
        self.assertEqual(len(full), len(d))
        self.assertEqual(full.lag10s_missing.iloc[0], 1)
        self.assertEqual(full.lag10s__momentum_3s.iloc[0], 0)
        valid = full.lag10s_missing==0
        self.assertTrue(full.loc[valid, "lag10s_age"].between(10, 12).all())

    def test_bad_quote_resets_sequence(self):
        """异常五档后的第一个可决策截面不能引用异常前的旧帧。"""
        stream = synthetic_stream(300)
        stream.loc[150, "feature_valid"] = False
        d, _ = make_decisions(stream)
        result = temporal_inputs(d, stream, {"x": ["spread"]})
        next_rows = result[result.ts_ns>stream.ts_ns.iloc[150]]
        self.assertEqual(next_rows.lag10s_missing.iloc[0], 1)
        self.assertEqual(next_rows.lag1s_missing.iloc[0], 1)

    def test_pure_snapshot_excludes_rolling_features(self):
        """纯截面模式不把历史滚动统计混入，对两组相同截面只跑一份。"""
        base = {"候选144": ["spread", "momentum_3s", "last_mid_offset"], "基线176": ["spread", "momentum_3s", "last_mid_offset"]}
        info = {"spread": {"类别": "盘口"}, "momentum_3s": {"类别": "量价"}, "last_mid_offset": {"类别": "量价"}}
        catalog = input_catalog(base, info)
        self.assertEqual(catalog["snapshot"]["共同当前截面"], ["spread", "last_mid_offset"])
        self.assertIn("lag3s__momentum_3s", catalog["sequence_3s"]["候选144"])
        self.assertNotIn("lag10s__momentum_3s", catalog["sequence_3s"]["候选144"])
        self.assertIn("lag10s__momentum_3s", catalog["sequence_10s"]["候选144"])


class MultiHorizonTests(unittest.TestCase):
    """本类只做数据、构造和推理替身检查，不调用任何真实模型fit。"""

    def test_eight_seconds_reproduces_old_execution(self):
        """8秒撮合应与原先经过审计的实现逐列一致。"""
        q = book([0, 1, 5, 9, 11])
        old, old_audit = simulate(decision(), q, .5)
        new, audit = simulate_horizon(decision(), q, .5, 8)
        pd.testing.assert_frame_equal(old, new[TRADE_COLUMNS])
        self.assertEqual(old_audit, audit)

    def test_exit_matches_horizon_not_fixed_eight(self):
        """三个周期在相同报价流上应得到不同且正确的退出时刻。"""
        q = book([0, 1, 6, 9, 11])
        for h, exit_second in [(5, 6), (8, 9), (10, 11)]:
            tr, _ = simulate_horizon(decision(), q, .5, h)
            self.assertEqual(tr.exit_ns.iloc[0], int(exit_second*1e9))
            self.assertEqual(tr.intended_exit_ns.iloc[0], int(h*1e9)+int(.1e9))
            self.assertAlmostEqual(tr.net_cny.iloc[0], -140.)

    def test_disabled_and_missing_exit_remain_explicit(self):
        """不交易分支不下单；缺少退出报价不会静默忽略已开仓。"""
        tr, au = simulate_horizon(decision(), book([0, 1]), .5, 10)
        self.assertTrue(tr.empty)
        self.assertEqual(au["unresolved_positions"], 1)
        tr, au = simulate_horizon(decision(), book([0, 1]), .5, 5, enabled=False)
        self.assertEqual(au["signals"], 0)

    def test_evaluation_has_common_13_second_anchors(self):
        """缺失标签仅改变指标锚点，不改变完整决策流。"""
        d = pd.DataFrame({"session_id": "s", "ts_ns": np.arange(40, dtype=np.int64)*int(1e9), "y5": 0., "y8": 0., "y10": 0.})
        d.loc[0, "y10"] = np.nan
        result = mark_evaluation(d)
        self.assertEqual(len(result), 40)
        self.assertEqual(result[result.evaluation_anchor].index.tolist(), [1, 14, 27])

    def test_training_dates_are_strict_and_recent_window_is_real(self):
        """最近1日只使用17日，不能错误地只是给旧样本减小权重。"""
        d = pd.DataFrame({"trade_date": ["2026-06-15", "2026-06-16", "2026-06-17", "2026-06-18"]})
        t = restrict_training(d, list(d.trade_date[:3]), "last1", "2026-06-18")
        self.assertEqual(t.trade_date.tolist(), ["2026-06-17"])
        with self.assertRaises(ValueError):
            restrict_training(d, list(d.trade_date), "expanding", "2026-06-18")

    def test_config_identifies_time_input_horizon_and_history(self):
        """三个不同时间轴的改动必须产生不同配置编号。"""
        a = make_config(SPECS[0], "x", 8)
        b = make_config(SPECS[0], "x", 8, input_mode="sequence_3s")
        c = make_config(SPECS[0], "x", 5)
        d = make_config(SPECS[0], "x", 8, history="last1")
        self.assertEqual(len({x["id"] for x in [a, b, c, d]}), 4)
        self.assertEqual(len(specs_for("quick")), 8)
        self.assertEqual(len(specs_for("full")), 17)

    def test_xgboost_class_encoding_and_label_blind_inference(self):
        """XGBoost的0/1/2编码按跌/平/涨输出，改标签不应影响推理。"""
        model = SimpleNamespace(classes_=np.array([0, 1, 2]), predict_proba=lambda x: np.tile([.2, .3, .5], (len(x), 1)))
        bundle = {"features": ["x"], "model": model, "config": {"spec": {"kind": "xgb"}},
                  "scaler": SimpleNamespace(transform=lambda x: x), "lower": pd.Series({"x": 0}), "upper": pd.Series({"x": 5})}
        d = pd.DataFrame({"x": [1., 2.], "y8": [-1, 1]})
        before = predict_candidate(bundle, d)
        d["y8"] = 999
        np.testing.assert_array_equal(before, predict_candidate(bundle, d))
        np.testing.assert_allclose(before[0], [.2, .3, .5])

    def test_estimator_construction_does_not_fit(self):
        """可检查所有参数是否被对应库接受，但绝不训练模型。"""
        for spec in SPECS:
            self.assertTrue(hasattr(estimator_for(spec), "fit"))

    def test_plan_only_never_enters_training(self):
        """使用替身计划检查plan-only分支即使fit不可用也能正常返回。"""
        plan = {"profile": "full", "features": {"x": ["a"]}, "input_catalog": {"summary": {"x": ["a"]}},
                "specs": SPECS, "horizons": [5, 8, 10], "initial_config_count": 168,
                "max_config_count": 222, "rows": 1, "boundary": "测试"}
        with patch("run_research_v5.make_plan", return_value=plan), patch("run_research_v5.fit_candidate", side_effect=AssertionError("禁止训练")), patch("builtins.print"):
            run("full", plan_only=True)


if __name__ == "__main__":
    unittest.main()
