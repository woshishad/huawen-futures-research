"""Focused tests for economic gating, labels, and revised closing boundaries."""
import unittest
from types import SimpleNamespace
from common37 import *
from labels37 import resolve_label
from execution37 import simulate, prepare
from evaluate37 import signals
from train37 import split


class EconomicTests(unittest.TestCase):
    def market(self, seed=0, side=1, close=200):
        rng = np.random.default_rng(seed)
        qt = np.arange(0, 160*NS, NS//2, dtype=np.int64)
        bid = 5000+np.r_[0, rng.integers(-2, 3, len(qt)-1)].cumsum()
        arrays = qt, bid, bid+1, np.full(len(qt), 5), np.full(len(qt), 5)
        s = dict(sid='s', day='test', close=close*NS, qt=qt, bid=bid, ask=bid+1,
                 bv=arrays[3], av=arrays[4], pt=np.array([0]),
                 probs=np.array([[.1, .1, .8] if side == 1 else [.8, .1, .1]]),
                 spread=np.array([1.]), entry_sign=np.array([side]))
        return arrays, s

    def test_labels_match_account_for_single_lot(self):
        for seed in range(8):
            for side in [1, -1]:
                arrays, session = self.market(seed, side)
                row = SimpleNamespace(ts_ns=0, close_ns=session['close'], spread=1.)
                for policy in POLICIES.values():
                    expected = resolve_label(row, arrays, side, policy)
                    trades, stats, _, _ = simulate([session], policy, cap=1)
                    self.assertEqual(stats['unresolved_positions'], 0)
                    self.assertEqual(len(trades), 1)
                    self.assertEqual(expected['entry_ns'], trades.entry_ns.iloc[0])
                    self.assertEqual(expected['exit_ns'], trades.exit_ns.iloc[0])
                    self.assertEqual(expected['net'], trades.net_cny.iloc[0])

    def test_economic_gate_does_not_modify_reverse_probabilities(self):
        base = pd.DataFrame(dict(ts_ns=[0, NS, 2*NS], p_down=[.1, .8, .1], p_flat=[.1]*3, p_up=[.8, .1, .8]))
        pred = pd.DataFrame(dict(ts_ns=base.ts_ns))
        for side in ['long', 'short']:
            pred[f'direct_raw_balanced60_{side}'] = [200., -200., 200.]
            pred[f'direct_cal_balanced60_{side}'] = [200., -200., -200.]
        recipe = dict(policy='balanced60', probability=.5, mode='direct', margin=0)
        out = signals(base, pred, recipe)
        self.assertEqual(out.entry_sign.tolist(), [1, 0, 0])
        pd.testing.assert_frame_equal(out[base.columns], base)

    def test_close_buffer_and_last30s_entry_block(self):
        arrays, s = self.market(close=50)
        s['bid'][:] = 5000; s['ask'][:] = 5001
        trades, _, _, _ = simulate([s], POLICIES['trend120'])
        self.assertEqual(trades.trigger_ns.iloc[0], 40*NS)
        s['pt'] = np.array([20*NS])
        trades, _, _, _ = simulate([s], POLICIES['trend120'])
        self.assertEqual(len(trades), 0)

    def test_cancel_label_zero_and_unresolved_invalid(self):
        arrays, s = self.market()
        arrays[4][1:] = 0
        q = resolve_label(SimpleNamespace(ts_ns=0, close_ns=200*NS, spread=1.), arrays, 1, POLICIES['trend120'])
        self.assertFalse(q['filled']); self.assertEqual(q['net'], 0)
        arrays, s = self.market()
        arrays = tuple(a[:5] for a in arrays)
        arrays[1][:] = 5000; arrays[2][:] = 5001
        q = resolve_label(SimpleNamespace(ts_ns=0, close_ns=200*NS, spread=1.), arrays, 1, POLICIES['trend120'])
        self.assertFalse(q['valid']); self.assertTrue(np.isnan(q['net']))

    def test_purged_fit_and_calibration(self):
        start = int(pd.Timestamp('2026-06-15', tz='UTC').value)
        times = start+np.arange(3000)*NS
        meta = pd.DataFrame(dict(ts_ns=np.r_[times, int(pd.Timestamp('2026-06-17', tz='UTC').value)],
                                 trade_date=['2026-06-15']*3000+['2026-06-17']))
        labels = pd.DataFrame(dict(row_id=np.arange(3000), ts_ns=times, trade_date='2026-06-15',
                                  last_ns=times+120*NS, valid=True))
        fit, cal, _, boundary, cal_start = split(meta, labels, '2026-06-17')
        self.assertLess(fit.last_ns.max()+10*NS, cal_start)
        self.assertLess(cal.last_ns.max()+10*NS, boundary)
        self.assertFalse(set(fit.row_id) & set(cal.row_id))


if __name__ == '__main__':
    unittest.main()
