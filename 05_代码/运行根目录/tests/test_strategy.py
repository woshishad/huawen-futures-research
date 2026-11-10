import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import sc_short_horizon_strategy as strategy


class TimingTests(unittest.TestCase):
    """验证历史取值和未来标签的时间边界。"""

    def test_lagged_values_never_use_future_observation(self):
        """历史滞后值不得读取目标时点之后的观测。"""
        timestamps = np.array([0, 500_000_000, 1_500_000_000, 3_000_000_000], dtype=np.int64)
        values = np.array([10.0, 20.0, 30.0, 40.0])
        result = strategy.lagged_values(values, timestamps, lag_seconds=1.0, tolerance_seconds=2.0)
        self.assertTrue(np.isnan(result[0]))
        self.assertTrue(np.isnan(result[1]))
        self.assertEqual(result[2], 20.0)
        self.assertEqual(result[3], 30.0)

    def test_future_indices_respect_horizon_and_tolerance(self):
        """未来快照必须同时满足预测周期和最大延迟约束。"""
        timestamps = np.array([0, 7_000_000_000, 8_500_000_000, 20_000_000_000], dtype=np.int64)
        result = strategy.future_indices(timestamps, horizon_seconds=8.0, tolerance_seconds=1.0)
        self.assertEqual(result[0], 2)
        self.assertEqual(result[1], -1)
        self.assertEqual(result[-1], -1)


class BacktestTests(unittest.TestCase):
    """验证回测成交价格和不可重叠持仓规则。"""

    def test_long_uses_ask_to_enter_and_bid_to_exit(self):
        """多头必须按 ask 开仓、按未来 bid 平仓，并正确扣费。"""
        row = {
            "trade_date": "2026-01-01",
            "session_id": "s1",
            "local_recv_timestamp_ns": 1_000_000_000,
            "future_timestamp_ns": 9_000_000_000,
            "direction_score": 0.8,
            "spread_ticks": 2.0,
            "bid_price1": 99.9,
            "ask_price1": 100.1,
            "future_bid1": 100.4,
            "future_ask1": 100.6,
        }
        trades = strategy.backtest(pd.DataFrame([row]), threshold=0.5, fee_per_side=20.0)
        self.assertEqual(len(trades), 1)
        self.assertAlmostEqual(trades.iloc[0]["entry_price"], 100.1)
        self.assertAlmostEqual(trades.iloc[0]["exit_price"], 100.4)
        self.assertAlmostEqual(trades.iloc[0]["gross_pnl_cny"], 300.0)
        self.assertAlmostEqual(trades.iloc[0]["net_pnl_cny"], 260.0)

    def test_non_overlapping_rule(self):
        """前一笔持仓退出前不得再次开仓。"""
        rows = []
        for second in (1, 2):
            rows.append(
                {
                    "trade_date": "2026-01-01",
                    "session_id": "s1",
                    "local_recv_timestamp_ns": second * 1_000_000_000,
                    "future_timestamp_ns": (second + 8) * 1_000_000_000,
                    "direction_score": 0.8,
                    "spread_ticks": 1.0,
                    "bid_price1": 100.0,
                    "ask_price1": 100.1,
                    "future_bid1": 100.2,
                    "future_ask1": 100.3,
                }
            )
        trades = strategy.backtest(pd.DataFrame(rows), threshold=0.5)
        self.assertEqual(len(trades), 1)


if __name__ == "__main__":
    unittest.main()
