"""独立审计器及成本压力重撮合的合成边界测试。"""

import unittest
from dataclasses import replace
from audit12 import replay_one, replay_strategy, average_precision
from common12 import *


class AuditTests(unittest.TestCase):
    """无真实成交时仍覆盖止盈回撤、额外滑点、额外费用和未知退出。"""

    def fixture(self):
        """构造真实最小跳动及高精度纳秒报价，不使用中间价成交。"""
        origin = 1781593100000000001
        times = origin+np.array([0, .1, 1, 1.1, 8.1, 9]).__mul__(1e9).astype(np.int64)
        bids = np.array([100, 100, 108, 100, 100, 100])
        quotes = pd.DataFrame(dict(ts_ns=times, bid_price1=bids*TICK, ask_price1=(bids+1)*TICK,
                                   bid_volume1=10., ask_volume1=10.))
        data = pd.DataFrame(dict(ts_ns=[origin], trade_date=[DATES[1]], session_id=["s"], close_ns=[origin+100*10**9], spread=[1.]))
        return data, quotes

    def test_delayed_take_can_lose(self):
        """触发后行情回撤，不能把止盈触发价当实际平仓价。"""
        d, q = self.fixture()
        r = replay_one(next(d.itertuples(index=False)), q, "long")
        self.assertEqual(r["reason"], "止盈")
        self.assertEqual(r["exit_ns"], int(q.ts_ns.iloc[3]))
        self.assertAlmostEqual(r["net"], -580.)

    def test_slippage_changes_path(self):
        """滑点变大使原来的止盈失效，必须重演触发而非只改最终损益。"""
        d, q = self.fixture()
        ex = replace(EX, slip_ticks=2)
        r = replay_one(next(d.itertuples(index=False)), q, "long", ex)
        self.assertEqual(r["reason"], "到期")
        self.assertEqual(r["exit_ns"], int(q.ts_ns.iloc[4]))
        self.assertAlmostEqual(r["net"], -780.)
        production = outcomes(d, {"s": q}, POLICIES["take2_stop10"], ex)
        self.assertAlmostEqual(r["net"], production.net_long.iloc[0]*TICK_VALUE)

    def test_extra_fee_changes_stop(self):
        """额外费用可让入场后立即触发净止损，仍延迟至下一报价平仓。"""
        d, q = self.fixture()
        r = replay_one(next(d.itertuples(index=False)), q, "long", extra_fee=600.)
        self.assertEqual(r["reason"], "止损")
        self.assertEqual(r["trigger_ns"], int(q.ts_ns.iloc[1]))
        self.assertEqual(r["exit_ns"], int(q.ts_ns.iloc[2]))
        self.assertAlmostEqual(r["net"], -380.)

    def test_unknown_exit(self):
        """无退出报价时不能用零收益或末条旧报价伪造平仓。"""
        d, q = self.fixture()
        trades, audit = replay_strategy(d.assign(pred_long=1., pred_short=-1.), {"s": q.iloc[:2]})
        self.assertEqual(len(trades), 0)
        self.assertEqual(audit["unresolved_positions"], 1)

    def test_weighted_tied_ap(self):
        """同分组整体计算精度，金额权重不等价于样本个数。"""
        self.assertAlmostEqual(average_precision([1, 0], [.5, .5]), .5)
        self.assertAlmostEqual(average_precision([1, 0], [.5, .5], [1, 9]), .1)
        self.assertAlmostEqual(average_precision([1, 0], [.8, .2], [1, 9]), 1.)


if __name__ == "__main__":
    unittest.main()
