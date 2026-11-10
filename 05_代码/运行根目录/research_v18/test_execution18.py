"""Synthetic tests guarantee delayed fills after a low positive-profit trigger."""

from common18 import *
from audit18 import replay_one
from types import SimpleNamespace
import unittest


class ExecutionTests(unittest.TestCase):
    def fixture(self, sign=1):
        ns = np.array([0, .5, 1., 1.5, 2., 2.5, 8., 8.5])*1e9
        bid = np.array([100., 100., 100.7, 100.6, 101., 100.8, 100.5, 100.4])
        ask = bid+.1
        if sign == -1:
            bid, ask = 200-ask, 200-bid
        quotes = pd.DataFrame(dict(ts_ns=ns.astype(np.int64), bid_price1=bid, ask_price1=ask, bid_volume1=10, ask_volume1=10))
        row = SimpleNamespace(ts_ns=0, trade_date=DATES[2], spread=1., close_ns=100_000_000_000)
        return row, quotes

    def test_long_trigger_is_not_fill(self):
        row, quotes = self.fixture()
        result = replay_one(row, quotes, "long", POLICIES["take02"])
        self.assertEqual(result["trigger_ns"], 1_000_000_000)
        self.assertEqual(result["exit_ns"], 1_500_000_000)
        self.assertAlmostEqual(result["net_cny"], 20.)

    def test_short_bid_entry_ask_exit(self):
        row, quotes = self.fixture(-1)
        result = replay_one(row, quotes, "short", POLICIES["take02"])
        self.assertEqual(result["trigger_ns"], 1_000_000_000)
        self.assertAlmostEqual(result["entry_price"], quotes.bid_price1.iloc[1]-.1)
        self.assertAlmostEqual(result["exit_price"], quotes.ask_price1.iloc[3]+.1)
        self.assertAlmostEqual(result["net_cny"], 20.)

    def test_old_take_waits_for_larger_profit(self):
        row, quotes = self.fixture()
        result = replay_one(row, quotes, "long", POLICIES["take2"])
        self.assertEqual(result["trigger_ns"], 2_000_000_000)
        self.assertEqual(result["exit_ns"], 2_500_000_000)


if __name__ == "__main__":
    unittest.main()
