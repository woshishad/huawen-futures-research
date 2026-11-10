"""Economic invariants for delayed side-specific excursion targets and filters."""

from common22 import *
from prepare22 import measure
from types import SimpleNamespace
import unittest


class SpaceTests(unittest.TestCase):
    def fixture(self, step=500_000_000):
        times = np.arange(0, 8_500_000_001, step, dtype=np.int64)
        bid = np.full(len(times), 1000, dtype=np.int64)
        ask = bid+1
        volumes = np.ones(len(times), dtype=np.int64)*10
        row = SimpleNamespace(ts_ns=0, spread=1., close_ns=100_000_000_000, trade_date=DATES[0])
        q = SimpleNamespace(resolved=True, reason="resolved", last_label_ns=8_000_000_000)
        return row, (times, bid, ask, volumes.copy(), volumes.copy()), q

    def test_flat_market_loses_spread_fees_and_two_slips(self):
        row, arrays, q = self.fixture()
        result = measure(row, arrays, q)
        self.assertTrue(result["resolved"])
        for side in SIDES:
            self.assertAlmostEqual(result[f"mfe_net_{side}"], -5.8)
            self.assertAlmostEqual(result[f"mae_net_{side}"], 5.8)
            self.assertEqual(result[f"profit_before_stop_{side}"], 0)

    def test_rising_path_has_long_profit_and_short_risk(self):
        row, arrays, q = self.fixture()
        arrays[1][2:] += 10
        arrays[2][2:] += 10
        result = measure(row, arrays, q)
        self.assertAlmostEqual(result["mfe_net_long"], 4.2)
        self.assertAlmostEqual(result["mae_net_long"], 0.)
        self.assertAlmostEqual(result["mfe_net_short"], -15.8)
        self.assertAlmostEqual(result["mae_net_short"], 15.8)

    def test_price_after_eight_seconds_not_in_target(self):
        row, arrays, q = self.fixture()
        before = measure(row, arrays, q)
        arrays[1][arrays[0] > 8_000_000_000] += 100
        arrays[2][arrays[0] > 8_000_000_000] += 100
        self.assertEqual(before, measure(row, arrays, q))

    def test_unreachable_spike_before_close_latency_not_counted(self):
        row, arrays, q = self.fixture(step=50_000_000)
        arrays[1][3] += 50
        arrays[2][3] += 50
        result = measure(row, arrays, q)
        self.assertAlmostEqual(result["mfe_net_long"], -5.8)

    def test_future_entry_spread_cancellation_only_censors_label(self):
        row, arrays, q = self.fixture()
        arrays[2][1] = arrays[1][1]+5
        result = measure(row, arrays, q)
        self.assertFalse(result["resolved"])
        self.assertFalse(result["filled"])
        self.assertEqual(result["reason"], "entry_cancelled")

    def fixture_scores(self):
        scores = pd.DataFrame(dict(ts_ns=[1, 2, 3], trade_date=[DATES[3]]*3, session_id=["s"]*3,
            close_ns=[100_000_000_000]*3, spread=[1., 1., 1.], pred_long=[1., 1., .2], pred_short=[.2, .2, 1.]))
        f = pd.DataFrame(dict(ts_ns=[1, 2, 3], p_up=[.7, .7, .1], p_down=[.1, .1, .7],
            predicted_range8=[8.]*3, mfe_mean_long=[-2.]*3, mfe_mean_short=[-3.]*3,
            mfe_q80_long=[1., 2., 3.], mfe_q80_short=[1., 2., 3.],
            mae_q80_long=[10., 10.01, 5.], mae_q80_short=[5., 5., 5.], resolved=[False]*3))
        return scores, f

    def test_upper_quantile_gate_does_not_claim_positive_mean(self):
        scores, f = self.fixture_scores()
        self.assertTrue(apply_filter(scores, f, "mean_space")[["pred_long", "pred_short"]].lt(0).all().all())
        upper = apply_filter(scores, f, "upper_space")
        self.assertEqual(int(upper[["pred_long", "pred_short"]].gt(0).sum().sum()), 3)

    def test_side_risk_and_future_validity_are_separate(self):
        scores, f = self.fixture_scores()
        result = apply_filter(scores, f, "upper_risk")
        self.assertGreater(result.pred_long.iloc[0], 0)
        self.assertLess(result.pred_long.iloc[1], 0)
        self.assertGreater(result.pred_short.iloc[2], 0)
        f["resolved"] = True
        pd.testing.assert_frame_equal(result, apply_filter(scores, f, "upper_risk"))

    def test_rejected_preferred_side_is_not_reversed(self):
        scores, f = self.fixture_scores()
        f.loc[0, ["p_up", "p_down"]] = [.1, .8]
        result = apply_filter(scores, f, "upper_space")
        self.assertTrue(result.loc[0, ["pred_long", "pred_short"]].lt(0).all())


if __name__ == "__main__":
    unittest.main()
