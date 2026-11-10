"""Regression checks for final score selection and executable lot accounting."""
import unittest

from common40 import NS, np, pd
from evaluate40 import frozen_scores
from execution40 import simulate


class FrozenScoresTests(unittest.TestCase):
    def setUp(self):
        self.scores = pd.DataFrame([
            dict(model='a', mode=mode, threshold=.4, vol_gate=gate,
                 phase='final', domain='all_points', day=day, true_positive=7)
            for mode in ['event', 'directed'] for gate in [0., 4.]
            for day in ['all', '2026-06-22']])
        self.selection = dict(roles=dict(event_f1=dict(
            model='a', mode='event', threshold=.4, vol_gate=4.), directed_f1=None))

    def test_reports_frozen_event_with_exact_gate_for_every_day(self):
        result = frozen_scores(self.scores, self.selection)
        self.assertEqual(len(result), 2)
        self.assertEqual(set(result.day), {'all', '2026-06-22'})
        self.assertEqual(set(result['mode']), {'event'})
        self.assertTrue(result.vol_gate.eq(4.).all())
        self.assertEqual(result.true_positive.sum(), 14)

    def test_missing_selected_model_fails_loudly(self):
        self.selection['roles']['event_f1']['model'] = 'missing'
        with self.assertRaises(ValueError):
            frozen_scores(self.scores, self.selection)

    def test_cash_preserves_empty_table_schema(self):
        result = frozen_scores(self.scores, dict(roles=dict(event_f1=None)))
        self.assertTrue(result.empty)
        self.assertIn('true_positive', result)


class LotAccountingTests(unittest.TestCase):
    def test_independent_hedged_lots_reserve_capacity_and_pay_own_costs(self):
        origin = 1781269351468832965
        qt = origin + np.arange(80, dtype=np.int64) * (NS // 2)
        session = dict(sid='s', day='d', close=origin + 100 * NS,
            qt=qt, bid=np.full(80, 100), ask=np.full(80, 101),
            bv=np.full(80, 10), av=np.full(80, 10),
            pt=origin + np.arange(3, dtype=np.int64) * NS,
            probs=np.tile([.2, .6, .2], (3, 1)), spread=np.ones(3),
            entry_sign=np.array([1, -1, 1]), carry=np.zeros((3, 2)))
        policy = dict(horizon=10, take=None, stop=None, manage='price',
                      spacing=0, daily_limit=20)
        trades, stats, daily, curve = simulate([session], policy, cap=2, trace=True)
        self.assertEqual(stats['trades'], 2)
        self.assertEqual(stats['capacity_blocks'], 1)
        self.assertEqual(stats['max_gross_lots'], 2)
        self.assertGreater(stats['hedged_quote_events'], 0)
        self.assertEqual(set(trades.direction), {1, -1})
        self.assertTrue((trades.entry_ns > trades.decision_ns).all())
        self.assertTrue((trades.exit_ns > trades.trigger_ns).all())
        np.testing.assert_array_equal(trades.net_cny, [-220., -220.])
        self.assertEqual(stats['net_cny'], -440.)
        self.assertEqual(stats['ending_cash_cny'], -440.)
        self.assertEqual(daily.net_cny.sum(), -440.)
        self.assertEqual(curve.equity_cny.iloc[-1], -440.)
        self.assertEqual(stats['unresolved_positions'], 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
