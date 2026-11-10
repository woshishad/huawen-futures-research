"""Focused regressions for boosting prefixes and forward-only tuning."""
import unittest
from common34 import *
from trees34 import models, predict
from select34 import rank, select


class TuningTests(unittest.TestCase):
    def test_prefix_matches_independently_fitted_short_path(self):
        rng = np.random.default_rng(123)
        x = rng.normal(size=(450, 8)); y = np.arange(len(x)) % 3
        net = rng.normal(size=(len(x), 2)); w = np.ones(len(x))
        for kind in ['cat', 'lgb']:
            c = dict(kind=kind, depth=4, lr=.01)
            ds, rs = models(c, 5); dl, rl = models(c, 12)
            ds.fit(x, y, sample_weight=w); dl.fit(x, y, sample_weight=w)
            if kind == 'cat':
                rs.fit(x, net, sample_weight=w); rl.fit(x, net, sample_weight=w)
            else:
                from sklearn.base import clone
                rs = [clone(rs).fit(x, net[:, j], sample_weight=w) for j in range(2)]
                rl = [clone(rl).fit(x, net[:, j], sample_weight=w) for j in range(2)]
            a = predict(dict(config=c, direction=ds, net=rs), x, 5)
            b = predict(dict(config=c, direction=dl, net=rl), x, 5)
            np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-10)

    def test_reject_final_dates_for_selection(self):
        with self.assertRaises(AssertionError): rank(pd.DataFrame(dict(phase=['final'])))

    def test_separate_direction_and_return_choices(self):
        t = pd.DataFrame([dict(model='direction', family='one', accuracy=.6, logloss=.9, rmse_bps=5., budget=10),
                          dict(model='return', family='one', accuracy=.4, logloss=.8, rmse_bps=3., budget=10)])
        selected = {r['role']: r['model'] for r in select(t)}
        self.assertEqual(selected, dict(accuracy='direction', logloss='return', net_rmse='return'))


if __name__ == '__main__': unittest.main()
