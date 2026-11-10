"""策略测试使用合成快照和预测，不调用真实模型拟合。"""

from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from strategy import Rules, signals, simulate, gate
from audit_predictions import check_probabilities
from run_strategy import audit_trades


def predictions():
    """构造相同决策点的双周期看多预测和已知因子。"""
    p = pd.DataFrame({"ts_ns": np.arange(4, dtype=np.int64) * int(1e9), "trade_date": "d",
                      "session_id": "s", "session_name": "早盘一", "close_ns": int(100e9),
                      "spread": 1., "p_up": .75, "p_down": .1, "p_flat": .15,
                      "target": 1., "evaluation_anchor": True})
    f = pd.DataFrame({"ts_ns": p.ts_ns, "weighted_imbalance": .3, "volume_5s": 2., "feature_context_id": "c"})
    return p, p.copy(), f


def decision(times=(0,), direction=1):
    """直接创建候选信号，单测撮合和风控而不依赖模型。"""
    return pd.DataFrame({"ts_ns": np.rint(np.array(times) * 1e9).astype(np.int64), "trade_date": "d",
                         "session_id": "s", "close_ns": int(200e9), "direction": direction, "eligible": True})


def books(seconds=None, bids=None):
    """一跳价差、一手以上对手盘，可精确控制延迟和跳空。"""
    seconds = np.arange(0, 100, .5) if seconds is None else np.array(seconds)
    bids = np.full(len(seconds), 100.) if bids is None else np.array(bids)
    return {"s": pd.DataFrame({"ts_ns": np.rint(seconds * 1e9).astype(np.int64), "bid_price1": bids,
                                "ask_price1": bids + .1, "bid_volume1": 5., "ask_volume1": 5.})}


class SignalTests(unittest.TestCase):
    """检查未来标签隔离、顺序、同时间对齐和异常后确认重置。"""

    def test_labels_and_anchor_do_not_change_signals(self):
        """缺标签仍保留全部当前决策。"""
        p, c, f = predictions()
        expected = signals(p, c, f)
        p["target"], p["evaluation_anchor"] = np.nan, False
        c["target"] = -999
        pd.testing.assert_frame_equal(expected, signals(p, c, f))
        self.assertEqual(expected.eligible.tolist(), [False, True, True, True])
        self.assertEqual(len(expected), 4)

    def test_prefix_is_causal(self):
        """删掉未来或修改未来盘口不改变已发生的信号。"""
        p, c, f = predictions()
        expected = signals(p, c, f).iloc[:3].reset_index(drop=True)
        pd.testing.assert_frame_equal(expected, signals(p.iloc[:3], c.iloc[:3], f.iloc[:3]))
        f.loc[3, "weighted_imbalance"] = -1.
        p.loc[3, "p_up"] = .01
        pd.testing.assert_frame_equal(expected, signals(p, c, f).iloc[:3].reset_index(drop=True))

    def test_confirmation_resets_context_and_gap(self):
        """连续确认不跨片段，也不跨两秒以上断流。"""
        p, c, f = predictions()
        f.loc[2:, "feature_context_id"] = "new"
        self.assertFalse(signals(p, c, f).eligible.iloc[2])
        for frame in (p, c, f):
            frame.loc[2:, "ts_ns"] += int(5e9)
        f["feature_context_id"] = "c"
        self.assertFalse(signals(p, c, f).eligible.iloc[2])

    def test_opposite_confirmation_and_missing_row_rejected(self):
        """反向确认不交易，缺失确认不能偷偷删主决策。"""
        p, c, f = predictions()
        c["p_up"], c["p_down"] = .1, .75
        self.assertFalse(signals(p, c, f).eligible.any())
        with self.assertRaises(ValueError):
            signals(p, c.iloc[:-1], f)


class ExecutionTests(unittest.TestCase):
    """验证bid/ask、最小跳动、延迟与日内风控。"""

    def test_bid_ask_cost_and_deadline(self):
        """一跳固定价差下净损失为140元，不以mid成交。"""
        q, d = books(), decision()
        t, checks = simulate(d, q)
        self.assertEqual(checks["unresolved_positions"], 0)
        self.assertAlmostEqual(t.entry_price.iloc[0], 100.1)
        self.assertAlmostEqual(t.exit_price.iloc[0], 100.)
        self.assertEqual(t.entry_ns.iloc[0], int(.5e9))
        self.assertEqual(t.exit_ns.iloc[0], int(5.5e9))
        self.assertEqual(t.net_cny.iloc[0], -140.)
        audit_trades(t, d, q, Rules())

    def test_short_and_slippage_cost(self):
        """做空同样支付价差，双边滑点共扣两跳。"""
        rules = replace(Rules(), slip_ticks=1, stop_loss_ticks=100)
        q, d = books(), decision(direction=-1)
        t, _ = simulate(d, q, rules)
        self.assertAlmostEqual(t.entry_price.iloc[0], 99.9)
        self.assertAlmostEqual(t.exit_price.iloc[0], 100.2)
        self.assertAlmostEqual(t.net_cny.iloc[0], -340.)
        audit_trades(t, d, q, rules)

    def test_stop_trigger_needs_later_quote(self):
        """止损按已观察平仓侧触发，实际成交允许更坏的跳空价格。"""
        q = books([0, .5, 1, 1.5, 6], [100, 100, 99.8, 99.5, 100])
        t, _ = simulate(decision(), q)
        self.assertEqual(t.exit_reason.iloc[0], "价格止损")
        self.assertEqual(t.exit_trigger_ns.iloc[0], int(1e9))
        self.assertEqual(t.exit_ns.iloc[0], int(1.5e9))
        self.assertAlmostEqual(t.exit_price.iloc[0], 99.5)

    def test_take_profit_trigger_and_fill_are_different(self):
        """止盈触发价不保证随后仍能成交。"""
        q = books([0, .5, 1, 1.5, 6], [100, 100, 100.5, 100.4, 100])
        t, _ = simulate(decision(), q)
        self.assertEqual(t.exit_reason.iloc[0], "价格止盈")
        self.assertAlmostEqual(t.exit_price.iloc[0], 100.4)

    def test_entry_spread_depth_and_timeout(self):
        """入场时重新检查价差、对手盘和等待期限。"""
        q = books()
        q["s"].loc[1, "ask_price1"] = 100.3
        t, a = simulate(decision(), q)
        self.assertTrue(t.empty)
        self.assertEqual(a["entry_spread_cancel"], 1)
        q = books()
        q["s"].loc[1, "ask_volume1"] = 0
        self.assertEqual(simulate(decision(), q)[1]["depth_cancel"], 1)
        self.assertEqual(simulate(decision(), books([0, 4, 6]))[1]["entry_timeout"], 1)

    def test_daily_loss_and_count_limit(self):
        """只能根据已完成或当前持仓损益限制后续开仓。"""
        d = decision([0, 20, 40])
        t, a = simulate(d, books(), replace(Rules(), daily_loss_cny=100))
        self.assertEqual(len(t), 1)
        self.assertEqual(t.exit_reason.iloc[0], "日内止损")
        self.assertEqual(a["daily_loss_blocks"], 2)
        t, a = simulate(d, books(), replace(Rules(), max_trades_per_day=1))
        self.assertEqual(len(t), 1)
        self.assertEqual(a["daily_limit_blocks"], 2)

    def test_cooldown_and_disabled(self):
        """冷却和门控直接约束真实撮合，不只是报告标签。"""
        t, _ = simulate(decision([0, 6, 16]), books())
        self.assertEqual(t.decision_ns.tolist(), [0, int(16e9)])
        t, a = simulate(decision(), books(), enabled=False)
        self.assertTrue(t.empty)
        self.assertEqual(a["signals"], 0)

    def test_daily_stop_during_exit_latency_remains_latched(self):
        """退出等待期间触及日内止损，即使成交时恢复也不能再次开仓。"""
        q = books([0, .5, 5.05, 5.2, 20, 20.5, 25.2], [100, 100, 99.8, 100, 100, 100, 100])
        t, a = simulate(decision([0, 20]), q, replace(Rules(), daily_loss_cny=250))
        self.assertEqual(len(t), 1)
        self.assertAlmostEqual(t.net_cny.iloc[0], -140.)
        self.assertEqual(a["daily_loss_blocks"], 1)

    def test_missing_exit_blocks_next_session(self):
        """未平仓必须保留账目且不能在下一时段再开仓。"""
        d = decision([0, 20])
        d.loc[1, "session_id"] = "next"
        q = books([0, .5, 1])
        q["next"] = books([20, 20.5, 26])["s"]
        t, a = simulate(d, q)
        self.assertTrue(t.empty)
        self.assertEqual(a["unresolved_positions"], 1)
        self.assertEqual(len(a["open_positions"]), 1)
        self.assertEqual(a["signals"], 1)

    def test_late_exit_not_dropped(self):
        """断流后的迟到退出必须计入真实损益并标记。"""
        t, a = simulate(decision(), books([0, .5, 1, 12], [100, 100, 100, 99]))
        self.assertEqual(len(t), 1)
        self.assertEqual(a["late_exits"], 1)
        self.assertEqual(t.net_cny.iloc[0], -1140.)

    def test_zero_latency_still_uses_next_quote(self):
        """零延迟也不允许用决策同快照成交。"""
        t, _ = simulate(decision(), books(), replace(Rules(), latency_seconds=0))
        self.assertEqual(t.entry_ns.iloc[0], int(.5e9))
        self.assertEqual(t.exit_ns.iloc[0], int(5.5e9))

    def test_future_after_exit_cannot_change_trade(self):
        """退出后的行情变化不应回写既有成交。"""
        q = books()
        expected, _ = simulate(decision(), q)
        q["s"].loc[q["s"].ts_ns > int(6e9), ["bid_price1", "ask_price1"]] += 20
        actual, _ = simulate(decision(), q)
        pd.testing.assert_frame_equal(expected, actual)


class AuditTests(unittest.TestCase):
    """浮点兼容不能掩盖错误概率，门控必须拒绝亏损和小样本。"""

    def test_probability_precision_and_invalid_values(self):
        """仅接受机器精度以内的归一化误差。"""
        check_probabilities(np.array([[.2, .3, .5]], dtype=np.float32))
        for values in ([[.2, .3, .6]], [[-.1, .6, .5]], [[np.nan, .3, .7]]):
            with self.assertRaises(AssertionError):
                check_probabilities(np.array(values))

    def test_gate(self):
        """必须同时通过标准和滑点压力场景。"""
        good = {"trades": 20, "net_cny": 100., "unresolved_positions": 0}
        self.assertTrue(gate(good, good, good, good))
        for bad in ({**good, "net_cny": -1}, {**good, "trades": 19}, {**good, "unresolved_positions": 1}):
            self.assertFalse(gate(good, good, good, bad))

    def test_invalid_rules(self):
        """拒绝负费用与分数跳滑点。"""
        for kwargs in ({"fee_per_side": -1}, {"slip_ticks": .5}, {"max_trades_per_day": 0}):
            with self.assertRaises(ValueError):
                Rules(**kwargs)


if __name__ == "__main__":
    unittest.main()
