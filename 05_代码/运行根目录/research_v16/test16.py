"""Focused tests for v16 sequence order, causal split and frozen plan."""

from common16 import *
from neural16 import Model, sequence_index, fit_scaler, inner_split
from sequence15 import FactorWindows, metadata
from unittest import TestCase, main
import torch


class V16Tests(TestCase):
    def fixture(self):
        n = 301
        times = np.arange(n, dtype=np.int64)*500_000_000
        d = pd.DataFrame(dict(ts_ns=times, trade_date="2026-06-15", session_id="s", close_ns=10**13, spread=1.))
        stream = pd.DataFrame(dict(ts_ns=times, block_id=0, gap_seconds=.5))
        values = (np.arange(n)[:, None]*1000+np.arange(438)).astype(np.float32)
        return FactorWindows(metadata(d, stream), values)

    def test_full_history_chronology(self):
        b = self.fixture()
        ix, extra, lengths = sequence_index(b, np.array([240]), 60)
        self.assertEqual(lengths[0], 121)
        np.testing.assert_array_equal(ix[0, :121], np.arange(120, 241))
        np.testing.assert_array_equal(b.values[ix[0, :121]], b.values[120:241])
        self.assertEqual(extra[0, 0, 0], .5)
        self.assertTrue((extra[0, 121:] == 0).all())

    def test_future_inputs_do_not_change_window(self):
        b = self.fixture()
        before = sequence_index(b, np.array([240]), 60)
        b.times[241:] += 100
        after = sequence_index(b, np.array([240]), 60)
        for x, y in zip(before, after):
            np.testing.assert_array_equal(x, y)

    def test_validation_does_not_fit_scale(self):
        b = self.fixture()
        before = fit_scaler(b, np.arange(120))
        b.values[120:] *= -100
        after = fit_scaler(b, np.arange(120))
        np.testing.assert_array_equal(before["mean"], after["mean"])
        np.testing.assert_array_equal(before["std"], after["std"])

    def test_inner_labels_complete_before_validation(self):
        b = self.fixture()
        labels = pd.DataFrame(dict(exit_long=b.times+8_000_000_000, exit_short=b.times+8_000_000_000))
        train, valid = inner_split(b, labels, np.arange(301))
        self.assertLess(b.times[train].max()+10_000_000_000, b.times[valid[0]])
        self.assertLess(labels.exit_long.iloc[train].max(), b.times[valid[0]])

    def test_plan_inputs_are_existing(self):
        plan = read(OUT / "plan.json") if (OUT / "plan.json").exists() else None
        if plan is not None:
            self.assertFalse(plan["independent_unseen"])
            for name in plan["inputs"]:
                self.assertTrue((ROOT / name).exists(), name)

    def test_shared_model_shape(self):
        model = Model(n_features=len(FEATURES), projection=16, hidden=12)
        x = torch.randn(3, 7, len(FEATURES) + 3)
        lengths = torch.tensor([7, 5, 3])
        y = model(x, lengths)
        self.assertEqual(tuple(y.shape), (3, 2))

    def test_model_is_causal_in_sequence_tail(self):
        model = Model(n_features=len(FEATURES), projection=16, hidden=12).eval()
        x = torch.randn(1, 7, len(FEATURES) + 3)
        lengths = torch.tensor([4])
        a = model(x, lengths).detach().numpy()
        x[:, 4:] = torch.randn(1, 3, len(FEATURES) + 3)
        b = model(x, lengths).detach().numpy()
        self.assertTrue(np.allclose(a, b, atol=1e-6))


if __name__ == "__main__":
    main()
