"""Test matching boundaries and opportunity episode definitions."""

from common17 import *
from prepare17 import episodes
from profile17 import matching
from check17 import condition
import unittest


class Tests(unittest.TestCase):
    def fixture(self):
        t = np.arange(0, 200, dtype=np.int64)*1_000_000_000
        d = pd.DataFrame(dict(ts_ns=t, session_id="s", trade_date=DATES[0], label_resolved=True,
                             spread_bin=1, vol_bin=1, opportunity_long=False))
        d.loc[[50,51,52,80], "opportunity_long"] = True
        d["episode_long"], d["episode_first_long"] = episodes(d, "long")
        return d

    def test_first_is_not_maximum_future_profit(self):
        d = self.fixture()
        self.assertEqual(d.index[d.episode_first_long].tolist(), [50,80])

    def test_episode_session_boundary(self):
        d = self.fixture()
        d.loc[51:, "session_id"] = "s2"
        _, first = episodes(d, "long")
        self.assertEqual(d.index[first].tolist(), [50,51,80])

    def test_matching_uses_context_and_excludes_profit_neighborhood(self):
        d = self.fixture()
        pairs = matching(d, "long")
        self.assertEqual(len(pairs), 6)
        for p in pairs.itertuples():
            self.assertFalse(d.opportunity_long.iloc[p.control_row])
            self.assertTrue(abs(p.positive_ns-p.control_ns) <= 300_000_000_000)
            self.assertTrue((abs(d.loc[d.opportunity_long, "ts_ns"]-p.control_ns) > 8_000_000_000).all())

    def test_matching_does_not_cross_spread_or_volatility(self):
        d = self.fixture()
        d.loc[~d.opportunity_long, "vol_bin"] = 3
        self.assertTrue(matching(d, "long").empty)

    def test_condition_only_reads_selected_current_factor(self):
        values = np.zeros((3,len(FEATURES)), np.float32)
        values[0,0] = 2.
        rule = dict(factor=FEATURES[0], direction="high", threshold=1.)
        before = condition(values, np.array([0]), rule)
        values[1:] = 10000.
        np.testing.assert_array_equal(before, condition(values, np.array([0]), rule))


if __name__ == "__main__":
    unittest.main()
