"""No 8s cost gate and no 8s close deadline; preserve causal directional inputs."""

from common23 import *
from types import SimpleNamespace
import unittest


class IndependentHorizonTests(unittest.TestCase):
    def forecasts(self):
        return pd.DataFrame(dict(ts_ns=[1, 2, 3], trade_date=[DATES[3]]*3, session_id=["s"]*3,
            close_ns=[100_000_000_000]*3, spread=[1., 2., 1.], p_up=[.7, .1, .2], p_down=[.1, .8, .3],
            predicted_range8=[1., 3., 2.], future_mfe=[-10., -20., 30.], resolved=[False]*3))

    def test_new_direction_entry_does_not_require_short_profit(self):
        f = self.forecasts()
        s = direction_signal(f)
        self.assertGreater(s.pred_long.iloc[0], 0)
        self.assertGreater(s.pred_short.iloc[1], 0)
        f[["future_mfe", "resolved"]] = 999
        pd.testing.assert_frame_equal(s, direction_signal(f))

    def test_relative_volatility_not_full_cost_threshold(self):
        f = self.forecasts()
        s = direction_signal(f, threshold=2.)
        self.assertLess(s.pred_long.iloc[0], 0)
        self.assertGreater(s.pred_short.iloc[1], 0)
        self.assertLess(f.predicted_range8.iloc[1], f.spread.iloc[1]+2+2.8)

    def test_rank_source_rejects_opposite_side(self):
        f = self.forecasts()
        source = f[META].copy()
        source["pred_long"] = [-.5, .01, -.3]
        source["pred_short"] = [.01, -.5, -.2]
        self.assertTrue(direction_signal(f, source)[["pred_long", "pred_short"]].le(0).all().all())

    def test_reference_must_precede_forecast(self):
        f = self.forecasts()
        with self.assertRaises(AssertionError):
            relative_threshold(f, f)

    def fixture(self):
        times = np.arange(0, 125_000_000_001, 500_000_000, dtype=np.int64)
        bid = np.full(len(times), 1000, dtype=np.int64)
        ask = bid+1
        volume = np.full(len(times), 10)
        row = SimpleNamespace(ts_ns=0, spread=1., close_ns=200_000_000_000, trade_date=DATES[3])
        return row, (times, bid, ask, volume, volume)

    def test_flat_position_closes_at_long_deadline_not_eight(self):
        row, arrays = self.fixture()
        for policy in ("hold30", "hold60", "hold120"):
            q = resolve(row, arrays, "long", POLICIES[policy])
            self.assertEqual(q["trigger_ns"], int(POLICIES[policy]["horizon"]*1e9))
            self.assertGreater(q["exit_ns"], 8_000_000_000)
            self.assertEqual(q["reason"], "到期")

    def test_profit_after_eight_seconds_remains_tradable(self):
        row, arrays = self.fixture()
        arrays[1][arrays[0] >= 20_000_000_000] += 8
        arrays[2][arrays[0] >= 20_000_000_000] += 8
        q = resolve(row, arrays, "long", POLICIES["hold60"])
        self.assertEqual(q["trigger_ns"], 20_000_000_000)
        self.assertAlmostEqual(q["net_cny"], 220.)

    def test_stop_can_close_before_eight_seconds(self):
        row, arrays = self.fixture()
        arrays[1][arrays[0] >= 2_000_000_000] -= 5
        arrays[2][arrays[0] >= 2_000_000_000] -= 5
        q = resolve(row, arrays, "long", POLICIES["hold60"])
        self.assertEqual(q["reason"], "止损")
        self.assertLess(q["exit_ns"], 8_000_000_000)


if __name__ == "__main__":
    unittest.main()
