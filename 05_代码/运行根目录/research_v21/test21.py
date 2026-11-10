"""Tests distinguish future target construction from strictly past features."""

from common21 import *
from prepare21 import quote_targets
from types import SimpleNamespace
import unittest


class VolatilityTests(unittest.TestCase):
    def fixture(self):
        times = np.arange(0, 25)*500_000_000
        bid = np.full(25, 1000, dtype=np.int64)
        ask = bid+1
        return times, bid, ask, 4

    def test_future_changes_targets_but_not_past_features(self):
        times, bid, ask, i = self.fixture()
        original = quote_targets(times, bid, ask, i)
        bid[i+1:] += np.arange(len(bid)-i-1)
        ask[i+1:] = bid[i+1:]+1
        changed = quote_targets(times, bid, ask, i)
        self.assertEqual(original["past_range8"], changed["past_range8"])
        self.assertEqual(original["past_rv8"], changed["past_rv8"])
        self.assertEqual(changed["direction"], 2)
        self.assertGreater(changed["range8"], 0)

    def test_after_horizon_price_does_not_change_target(self):
        times, bid, ask, i = self.fixture()
        first = quote_targets(times, bid, ask, i)
        mask = times > times[i]+8_000_000_000
        bid[mask] += 300
        ask[mask] += 300
        second = quote_targets(times, bid, ask, i)
        self.assertEqual(first, second)

    def test_oscillation_has_amplitude_without_direction(self):
        times, bid, ask, i = self.fixture()
        bid[i+2:i+5] += 10
        ask[i+2:i+5] += 10
        target = quote_targets(times, bid, ask, i)
        self.assertEqual(target["direction"], 1)
        self.assertEqual(target["range8"], 10)
        self.assertGreater(target["rv8"], target["range8"])

    def test_future_quote_gap_makes_only_label_unresolved(self):
        times, bid, ask, i = self.fixture()
        keep = (times < 4_000_000_000) | (times > 7_000_000_000)
        result = quote_targets(times[keep], bid[keep], ask[keep], i)
        self.assertFalse(result["resolved"])
        self.assertEqual(result["reason"], "quote_gap")
        self.assertTrue(np.isfinite(result["past_range8"]))

    def scores(self):
        scores = pd.DataFrame(dict(ts_ns=[1, 2, 3], trade_date=[DATES[3]]*3, session_id=["s"]*3,
                                   close_ns=[100_000_000_000]*3, spread=[1., 1., 1.],
                                   pred_long=[1., -1., 1.], pred_short=[.5, 1., .5]))
        forecast = pd.DataFrame(dict(ts_ns=[1, 2, 3], p_up=[.7, .1, .1], p_down=[.1, .8, .8],
                                     past_range8=[10., 1., 20.], predicted_range8=[6.8, 6., 20.],
                                     resolved=[False, True, True]))
        return scores, forecast

    def test_cost_buffer_and_direction_filter(self):
        scores, forecast = self.scores()
        result = apply_filter(scores, forecast, "predicted_amplitude")
        self.assertGreater(result.pred_long.iloc[0], 0)
        self.assertLess(result.pred_short.iloc[1], 0)
        self.assertTrue(result[["pred_long", "pred_short"]].iloc[2].lt(0).all())
        self.assertFalse(forecast.resolved.iloc[0])  # Unknown future label did not suppress signal.
        np.testing.assert_allclose(cost_ticks(scores), 5.8)

    def test_model_matrix_excludes_future_columns(self):
        b = SimpleNamespace(values=np.arange(12).reshape(3, 4))
        labels = pd.DataFrame(dict(past_range8=[1, 2, 3], past_rv8=[2, 3, 4], range8=[20, 30, 40], direction=[0, 1, 2]))
        x = feature_matrix(b, labels, np.array([0, 1]))
        labels[["range8", "direction"]] = 9999
        np.testing.assert_array_equal(x, feature_matrix(b, labels, np.array([0, 1])))


if __name__ == "__main__":
    unittest.main()
