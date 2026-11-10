"""Tests for leakage boundaries and economically consistent inference."""

import unittest
from common19 import *
from model19 import constrained_logistic, probability, fit_offset, infer
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge


class FusionTests(unittest.TestCase):
    def test_temporal_split_purges_actual_late_resolution(self):
        frame = pd.DataFrame(dict(ts_ns=np.arange(100, dtype=np.int64)*1_000_000_000))
        labels = pd.DataFrame(dict(exit_long=frame.ts_ns+8_500_000_000,
                                   exit_short=frame.ts_ns+9_000_000_000,
                                   occupied_ns=frame.ts_ns+500_000_000))
        labels.loc[5, "exit_short"] = 90_000_000_000
        labels.loc[6, "occupied_ns"] = 90_000_000_000
        fit, cal, boundary = temporal_split(frame, labels, np.arange(100))
        self.assertEqual(boundary, 70_000_000_000)
        self.assertNotIn(5, fit)
        self.assertNotIn(6, fit)
        self.assertTrue((frame.ts_ns.iloc[fit]+10_000_000_000 < boundary).all())
        self.assertEqual(cal.tolist(), list(range(70, 100)))

    def test_monotonic_constraint_prevents_reversal(self):
        x = np.linspace(-2., 2., 300)[:, None]
        y = (x[:, 0] < 0).astype(int)
        model = constrained_logistic(x, y, np.ones(300), [0])
        self.assertGreaterEqual(model["beta"][1], -1e-10)
        self.assertTrue((np.diff(probability(model, x)) >= -1e-12).all())

    def test_offset_is_bounded_and_preserves_order(self):
        p = np.linspace(.001, .2, 200)
        result = fit_offset(p, np.zeros(200), np.ones(200))
        self.assertGreaterEqual(result["offset"], -1.5)
        self.assertLess(result["offset"], 0)
        shifted = expit(logit(p)+result["offset"])
        self.assertTrue((np.diff(shifted) > 0).all())

    def fixture(self):
        frame = pd.DataFrame(dict(ts_ns=[1, 2, 3], trade_date=[DATES[3]]*3,
                                  session_id=["s"]*3, close_ns=[100_000_000_000]*3, spread=[1., 2., 1.]))
        for base in ("cat", "gru"):
            for field in ("p_fill", "p_long", "p_short"):
                frame[f"raw_{base}_{field}"] = [.1, .2, .3]
        x = design(frame, CONFIGS["C_stable"]).to_numpy()
        scaler = StandardScaler().fit(x)
        ridge = Ridge().fit(scaler.transform(x), np.array([-1., 0., 1.]))
        heads = {"fill": dict(constant=.8)}
        for side, p in (("long", .75), ("short", .1)):
            heads[f"event_{side}"] = dict(constant=p)
            heads[f"net_{side}"] = ridge
        bundle = dict(name="C_stable", features=design(frame, CONFIGS["C_stable"]).columns.tolist(),
                      scaler=scaler, low=x.min(axis=0), high=x.max(axis=0), heads=heads,
                      calibration={k: dict(offset=0.) for k in ("fill", "long", "short")},
                      magnitudes={f"{k}_{s}": dict(groups=[dict(value=v), dict(value=v)])
                                  for s in SIDES for k, v in (("gain", 4.), ("loss", 6.))})
        return frame, bundle

    def test_expected_net_uses_fill_profit_and_net_magnitudes(self):
        frame, bundle = self.fixture()
        scores = infer(bundle, frame)
        np.testing.assert_allclose(scores.pred_long, .8*(.75*4-.25*6))
        np.testing.assert_allclose(scores.pred_short, .8*(.1*4-.9*6))
        np.testing.assert_allclose(scores.event_long, .8*.75)
        np.testing.assert_allclose(scores.breakeven_long, .6)

    def test_input_bounds_and_predictions_do_not_use_later_rows(self):
        frame, bundle = self.fixture()
        expected = infer(bundle, frame.iloc[:1])
        changed = frame.copy()
        changed.loc[1:, "raw_cat_p_long"] = .999999
        actual = infer(bundle, changed).iloc[:1]
        pd.testing.assert_frame_equal(expected, actual)
        outside = infer(bundle, changed)
        self.assertTrue(outside.outside_long.iloc[1:].all())
        self.assertTrue(np.isfinite(outside.pred_long).all())


if __name__ == "__main__":
    unittest.main()
