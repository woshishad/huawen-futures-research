"""诊断关键边界测试：成本、延迟、八秒上界及精确时间连接。"""

import unittest
import numpy as np
import pandas as pd
from opportunities import best_windows, scan_session, Execution, Fees, time_column


class OpportunityTests(unittest.TestCase):
    """只验证计算口径，不拟合模型或挑选交易阈值。"""

    def test_long_short_costs(self):
        """一跳100元，往返280元再加两跳滑点，正确区分多空报价。"""
        qt = np.array([0, 100_000_000, 200_000_000, 300_000_000], dtype=np.int64)
        bid = np.array([100, 107, 93, 100])
        ask = bid + 1
        net, exits, _, _, _ = best_windows(qt, bid, ask, np.array([0]), np.array([300_000_000]), 2.8, Execution())
        np.testing.assert_allclose(net, [[1.2, 1.2]])
        np.testing.assert_array_equal(exits, [[1, 2]])

    def test_strict_eight_seconds(self):
        """恰好八秒可以退出，晚一纳秒的更高收益不属于窗口。"""
        qt = np.array([0, 100_000_000, 8_000_000_000, 8_000_000_001], dtype=np.int64)
        bid = np.array([100, 100, 107, 120])
        net, exits, _, _, _ = best_windows(qt, bid, bid+1, np.array([0]), np.array([8_000_000_000]), 2.8, Execution())
        self.assertAlmostEqual(net[0, 0], 1.2)
        self.assertEqual(exits[0, 0], 2)

    def test_profit_trigger_can_reverse(self):
        """观察到浮盈后延迟执行会亏损，不能把触发报价冒充成交报价。"""
        qt = np.array([0, 100_000_000, 200_000_000], dtype=np.int64)
        bid = np.array([100, 107, 100])
        net, _, triggers, firsts, first_net = best_windows(qt, bid, bid+1, np.array([0]), np.array([200_000_000]), 2.8, Execution())
        self.assertAlmostEqual(net[0, 0], 1.2)
        self.assertEqual(triggers[0, 0], 1)
        self.assertEqual(firsts[0, 0], 2)
        self.assertAlmostEqual(first_net[0, 0], -5.8)

    def test_timeout_and_fixed_exit(self):
        """入场超过两秒取消；固定退出迟到与严格八秒窗口分开计算。"""
        origin = 1781593100000000001
        t = origin + np.array([0, 100_000_000, 8_100_000_000, 20_000_000_000], dtype=np.int64)
        g = pd.DataFrame({"ts_ns": t, "bid_price1": [10., 10., 10.7, 10.7], "ask_price1": [10.1, 10.1, 10.8, 10.8],
                          "bid_volume1": 1, "ask_volume1": 1, "trade_date": "2026-06-16", "session_id": "测试",
                          "close_ns": origin + 100_000_000_000, "coverage": "已有决策", "is_decision": True, "prediction_available": True})
        result = scan_session(g, Fees(), Execution())
        self.assertAlmostEqual(result.fixed_long.iloc[0], 1.2)
        self.assertAlmostEqual(result.fixed_holding_seconds.iloc[0], 8.)
        self.assertTrue(result.entry_allowed.iloc[0])
        self.assertFalse(result.timely_entry.iloc[1])
        self.assertEqual(result.label_long.iloc[1], 0.)
        self.assertTrue(pd.isna(result.entry_ns.iloc[1]))

    def test_no_future_quote_no_profit(self):
        """窗口内没有可退出报价时保持未知，不填充收益或借用未来报价。"""
        qt = np.array([0, 9_000_000_000], dtype=np.int64)
        net, exits, _, _, _ = best_windows(qt, np.array([100, 120]), np.array([101, 121]), np.array([0]), np.array([8_000_000_000]), 2.8, Execution())
        self.assertTrue(np.isnan(net).all())
        self.assertTrue((exits == -1).all())

    def test_ns_precision(self):
        """现代日期的纳秒时间不能经过浮点转换，否则邻近时点会连接错误。"""
        qt = np.array([1781593100000000001, 1781593100000000002], dtype=np.int64)
        result = time_column(qt, np.array([0, -1, 1]))
        self.assertEqual(result[0], 1781593100000000001)
        self.assertTrue(pd.isna(result[1]))
        self.assertEqual(result[2], 1781593100000000002)


if __name__ == "__main__":
    unittest.main()
