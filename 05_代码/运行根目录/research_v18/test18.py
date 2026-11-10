"""Focused checks for causal rule gating, feature isolation and time splitting."""

from common18 import *
from model18 import rows_for, weights
import unittest


class Tests(unittest.TestCase):
    def factors(self):
        f = pd.DataFrame(0., index=range(3), columns=FACTOR_NAMES)
        f.loc[0, STATE_FACTORS] = -2.
        f.loc[1, STATE_FACTORS] = 2.
        f.loc[0, ["momentum_1s", "ofi1_1s"]] = 1.
        f.loc[1, ["momentum_1s", "ofi1_1s"]] = -1.
        return f

    def test_separate_long_and_short(self):
        r = rule_features(self.factors(), {f: [-1., 1.] for f in STATE_FACTORS})
        self.assertEqual(r.gate_long.tolist(), [1., 0., 0.])
        self.assertEqual(r.gate_short.tolist(), [0., 1., 0.])

    def test_future_rows_cannot_change_current_rules(self):
        f = self.factors()
        thresholds = {f: [-1., 1.] for f in STATE_FACTORS}
        before = rule_features(f, thresholds).iloc[0]
        f.iloc[1:] = 10000.
        pd.testing.assert_series_equal(before, rule_features(f, thresholds).iloc[0])

    def test_labels_not_in_design(self):
        f = rule_features(self.factors(), {f: [-1., 1.] for f in STATE_FACTORS})
        f["spread"] = 1.
        for base in ("cat", "gru"):
            for field in BASE_FIELDS:
                f[f"{base}_{field}"] = .2
        before = design(f, True)
        f["future_best"] = 1000.
        f["opportunity_long"] = True
        f["net_long"] = 999.
        pd.testing.assert_frame_equal(before, design(f, True))

    def test_day_and_block_weights(self):
        frame = pd.DataFrame(dict(ts_ns=[0, 1, 8_000_000_000, 9_000_000_000], session_id=["a", "a", "b", "b"], trade_date=["d1", "d1", "d2", "d2"]))
        w = weights(frame)
        self.assertAlmostEqual(w[:2].sum(), w[2:].sum())

    def test_training_excludes_unfinished_label(self):
        frame = pd.DataFrame(dict(ts_ns=[0, 1_000_000_000, 100_000_000_000], session_id="a",
                                  trade_date=[DATES[2], DATES[2], DATES[3]], spread=1., close_ns=200_000_000_000))
        labels = pd.DataFrame(dict(net_long=[-1., 1., 1.], net_short=[1., -1., -1.],
                                   exit_long=[8_000_000_000, 101_000_000_000, 108_000_000_000],
                                   exit_short=[8_000_000_000, 9_000_000_000, 108_000_000_000]))
        rows, test, _ = rows_for(frame, labels, DATES[3])
        self.assertEqual(rows.tolist(), [0])
        self.assertEqual(test.tolist(), [2])


if __name__ == "__main__":
    unittest.main()
