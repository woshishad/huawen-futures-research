"""第二版关键约束测试：因果性、执行延迟、断流和真实不交易分支。"""

import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sc_data_research import prepare_stream
from sc_features_v2 import make_decisions, add_labels, quote_lookup, spaced_sample
from sc_backtest_v2 import simulate, summarize


def synthetic_stream(n=200):
    """创建带完整五档与累计成交量的半秒快照。"""
    t0 = pd.Timestamp("2026-06-15 09:00:01", tz="Asia/Shanghai").value
    ts = t0+np.arange(n, dtype=np.int64)*500_000_000
    clock = pd.to_datetime(ts, utc=True).tz_convert("Asia/Shanghai")
    p = 500+np.floor(np.arange(n)/10)*.1
    raw = pd.DataFrame({"trade_date": "2026-06-15", "action_day": "2026-06-15", "instrument_id": "sc2608",
                        "local_recv_timestamp_ns": ts, "persist_timestamp_ns": ts+10000,
                        "update_time": clock.strftime("%H:%M:%S.%f"), "trade_volume": np.arange(n)+10,
                        "trade_balance": (np.arange(n)+10)*500000, "open_interest": 1000+np.arange(n),
                        "last_price": p, "lower_limit_price": 400, "upper_limit_price": 600})
    for i in range(1, 6):
        raw[f"bid_price{i}"] = p-(i-1)*.1
        raw[f"ask_price{i}"] = p+i*.1
        raw[f"bid_volume{i}"] = i+2
        raw[f"ask_volume{i}"] = i+1
    return prepare_stream(raw)


def decision(t=0):
    """创建一个不带任何未来字段的做多决策。"""
    return pd.DataFrame([dict(trade_date="d", session_id="s", ts_ns=t, close_ns=int(100e9),
                              spread=1., long_score=.8, short_score=-.8)])


def book(seconds):
    """构造独立报价流，便于精确验证成交使用的是哪一条报价。"""
    return {"s": pd.DataFrame({"ts_ns": np.array(seconds)*int(1e9), "bid_price1": 100., "ask_price1": 100.1})}


class CausalityTests(unittest.TestCase):
    """修改未来数据后，历史特征与历史决策时点必须完全相同。"""

    def test_future_mutation_cannot_change_past_features(self):
        """整段计算与截断历史计算所得前缀一致。"""
        stream = synthetic_stream()
        full, cols = make_decisions(stream)
        prefix, _ = make_decisions(stream.iloc[:150].copy())
        actual = full[full.ts_ns <= stream.ts_ns.iloc[149]].reset_index(drop=True)
        pd.testing.assert_frame_equal(actual[cols+["ts_ns"]], prefix[cols+["ts_ns"]])

    def test_real_spacing_not_bucket_spacing(self):
        """9.9秒和10秒虽跨桶，仍必须被当作相邻样本处理。"""
        d = pd.DataFrame({"session_id": "s", "ts_ns": np.array([9.9, 10., 20.])*1e9})
        result = spaced_sample(d)
        self.assertEqual(list(result.index), [0, 2])

    def test_labels_do_not_filter_decisions(self):
        """时段尾部缺失标签仍保留决策，标签纳秒时间不转浮点存储。"""
        stream = synthetic_stream()
        d, _ = make_decisions(stream)
        labeled = add_labels(d, quote_lookup(stream))
        self.assertEqual(len(d), len(labeled))
        self.assertTrue(labeled.y8.isna().any())
        self.assertEqual(labeled.ts_ns.dtype, np.dtype("int64"))

    def test_gap_resets_feature_history(self):
        """已发生的大间隔后必须重新积累30秒历史。"""
        stream = synthetic_stream()
        stream.loc[100:, "ts_ns"] += int(10e9)
        d, _ = make_decisions(stream)
        restart = stream.ts_ns.iloc[100]
        self.assertFalse(((d.ts_ns >= restart) & (d.ts_ns < restart+int(30e9))).any())

    def test_nan_and_off_tick_rejected(self):
        """所有盘口字段要通过有限值和最小跳动检查。"""
        d = synthetic_stream()
        raw = d.copy()
        raw.loc[3, "ask_volume5"] = np.nan
        raw.loc[4, "ask_price3"] += .01
        cleaned = prepare_stream(raw)
        self.assertFalse(cleaned.feature_valid.iloc[3])
        self.assertFalse(cleaned.feature_valid.iloc[4])

    def test_midnight_clock_missing_keeps_night_quote(self):
        """午夜行情时间为空时仍可用本条接收时间归入夜盘，且不伪造时钟偏移。"""
        raw = synthetic_stream(3).copy()
        ns = pd.Timestamp("2026-06-13 00:00:00.025", tz="Asia/Shanghai").value
        raw.loc[0, "local_recv_timestamp_ns"] = ns
        raw.loc[0, "update_time"] = None
        raw.loc[0, "action_day"] = "2026-06-13"
        d = prepare_stream(raw)
        row = d[d.ts_ns == ns].iloc[0]
        self.assertEqual(row.session_name, "夜盘")
        self.assertTrue(row.feature_valid)
        self.assertTrue(row.market_clock_missing)
        self.assertTrue(pd.isna(row.clock_offset_ms))


class ExecutionTests(unittest.TestCase):
    """检查延迟、对手价、缺失退出、盯市回撤和成本。"""

    def test_delay_bid_ask_fees_and_short(self):
        """100毫秒延迟后吃下一快照；多空双边手续费都必须扣除。"""
        q = book([0, 1, 9])
        tr, _ = simulate(decision(), q, .5)
        self.assertEqual(tr.entry_ns.iloc[0], int(1e9))
        self.assertAlmostEqual(tr.net_cny.iloc[0], -140)
        d = decision()
        d.long_score, d.short_score = -.8, .8
        short, _ = simulate(d, q, .5)
        self.assertAlmostEqual(short.net_cny.iloc[0], -140)

    def test_late_exit_is_not_discarded(self):
        """未来退出超过2秒容差仍成交、记账并标记延迟。"""
        tr, audit = simulate(decision(), book([0, 1, 15]), .5)
        self.assertEqual(len(tr), 1)
        self.assertEqual(audit["late_exits"], 1)
        self.assertEqual(tr.exit_ns.iloc[0], int(15e9))

    def test_missing_exit_counted_not_silent(self):
        """已开仓但数据终止时要报告未平仓，不能宣称完整净收益。"""
        tr, audit = simulate(decision(), book([0, 1]), .5)
        self.assertEqual(audit["signals"], 1)
        self.assertEqual(audit["unresolved_positions"], 1)

    def test_no_go_really_prevents_orders(self):
        """不交易门控必须影响实际撮合，而不只是输出一行标记。"""
        tr, audit = simulate(decision(), book([0, 1, 9]), .5, enabled=False)
        self.assertTrue(tr.empty)
        self.assertEqual(audit["signals"], 0)

    def test_open_position_loss_in_drawdown(self):
        """持仓过程曾大幅亏损、最终盈利时，回撤仍应覆盖该损失。"""
        q = book([0, 1, 5, 9])
        q["s"].loc[2, ["bid_price1", "ask_price1"]] = [99, 99.1]
        q["s"].loc[3, ["bid_price1", "ask_price1"]] = [101, 101.1]
        tr, audit = simulate(decision(), q, .5)
        result = summarize(tr, audit)
        self.assertEqual(result["realized_drawdown"], 0)
        self.assertAlmostEqual(result["mtm_drawdown"], 1140)

    def test_pending_order_blocks_next_signal(self):
        """前笔下单至退出期间不接受第二笔开仓。"""
        d = pd.concat([decision(), decision(int(.5e9))], ignore_index=True)
        tr, _ = simulate(d, book([0, 1, 9, 10]), .5)
        self.assertEqual(len(tr), 1)

    def test_future_labels_are_not_read_by_execution(self):
        """无标签和被任意篡改的标签必须得到同样的订单与成交。"""
        d = decision()
        base, a = simulate(d, book([0, 1, 9]), .5)
        d["y8"], d["net_long"], d["net_short"] = np.nan, 1e9, -1e9
        result, b = simulate(d, book([0, 1, 9]), .5)
        pd.testing.assert_frame_equal(base, result)
        self.assertEqual(a, b)

    def test_slippage_integer_ticks(self):
        """成交滑点严格落在最小跳动网格上。"""
        with self.assertRaises(ValueError):
            simulate(decision(), book([0, 1, 9]), .5, slip_ticks=.5)
        tr, _ = simulate(decision(), book([0, 1, 9]), .5, slip_ticks=1)
        self.assertAlmostEqual(tr.net_cny.iloc[0], -340)


if __name__ == "__main__":
    unittest.main()
