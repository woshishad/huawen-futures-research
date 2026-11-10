"""Portfolio behavior, capacity, cash, order timing, and future-prefix tests."""
import unittest
from copy import deepcopy
from types import SimpleNamespace
from common36 import *
from execution36 import prepare, simulate, NS
from execution29 import resolve


def fixture(signals, end=150, step=.5, depth=50, bid_ticks=5000):
    times = np.rint(np.arange(0, end+step/2, step)*NS).astype(np.int64)
    bid = np.full(len(times), bid_ticks, dtype=int)
    book = pd.DataFrame(dict(ts_ns=times, bid_price1=bid*TICK,
        ask_price1=(bid+1)*TICK, bid_volume1=depth, ask_volume1=depth))
    pred = pd.DataFrame([dict(ts_ns=int(t*NS), trade_date='test', session_id='s',
        close_ns=int((end+10)*NS), spread=1., p_down=p[0], p_flat=p[1], p_up=p[2])
        for t, p in signals])
    return prepare(pred, {'s': book}), pred, book


UP = [.1, .1, .8]
DOWN = [.8, .1, .1]
FLAT = [.2, .6, .2]


class PortfolioTests(unittest.TestCase):
    def run_policy(self, signals, name='reverse60_all', **kw):
        s, _, _ = fixture(signals, **kw)
        return simulate(s, POLICIES[name], trace=True)

    def test_add_every_point_and_gross_cap(self):
        t, a, _, c = self.run_policy([(i, UP) for i in range(15)], 'fixed60')
        self.assertEqual(a['filled_entries'], 10)
        self.assertEqual(a['capacity_blocks'], 5)
        self.assertEqual(a['max_gross_lots'], 10)
        self.assertEqual(len(t), 10)
        self.assertTrue((t.net_cny == -220).all())
        self.assertEqual(a['ending_cash_cny'], -2200)

    def test_pending_entries_reserve_capacity(self):
        s, _, _ = fixture([(i/100, UP) for i in range(30)])
        _, a, _, _ = simulate(s, POLICIES['fixed60'])
        self.assertEqual(a['max_reserved_lots'], 10)
        self.assertEqual(a['submitted_entries'], 10)

    def test_hedged_lots_count_gross_not_net(self):
        t, a, _, c = self.run_policy([(i, UP if i < 5 else DOWN) for i in range(12)], 'fixed60')
        self.assertTrue(((c.long_lots > 0) & (c.short_lots > 0)).any())
        self.assertEqual(a['max_gross_lots'], 10)
        self.assertEqual(a['capacity_blocks'], 2)

    def test_all_vs_latest_and_no_8second_forced_exit(self):
        points = [(0, UP), (1, UP), (2, UP), (4, DOWN)]
        all_t, _, _, _ = self.run_policy(points)
        one_t, _, _, _ = self.run_policy(points, 'reverse60_latest')
        self.assertEqual((all_t.exit_reason == 'reverse').sum(), 3)
        self.assertEqual((one_t.exit_reason == 'reverse').sum(), 1)
        self.assertEqual(int(one_t.loc[one_t.exit_reason == 'reverse', 'decision_ns'].iloc[0]), 2*NS)
        self.assertTrue((one_t.loc[one_t.direction == 1, 'holding_seconds'] > 8).any())

    def test_continued_opposite_points_close_one_each(self):
        points = [(0, UP), (1, UP), (2, UP), (4, DOWN), (5, DOWN), (6, DOWN)]
        t, _, _, _ = self.run_policy(points, 'reverse60_latest')
        longs = t[t.direction == 1]
        self.assertEqual(longs.decision_ns.tolist(), [2*NS, NS, 0])
        self.assertEqual(longs.prediction_ns.tolist(), [4*NS, 5*NS, 6*NS])

    def test_flat_keeps_position(self):
        t, _, _, _ = self.run_policy([(0, UP), (1, FLAT), (2, FLAT)])
        self.assertEqual(t.exit_reason.tolist(), ['deadline'])
        self.assertEqual(t.trigger_ns.iloc[0], 60*NS)

    def test_confirmation_resets_and_short_symmetry(self):
        points = [(0, DOWN), (1, UP), (2, UP), (3, FLAT), (4, UP), (5, UP), (6, UP)]
        t, _, _, _ = self.run_policy(points, 'confirm120_all')
        short = t[t.decision_ns == 0].iloc[0]
        self.assertEqual(short.trigger_ns, 6*NS)
        self.assertEqual(short.confirmation_start_ns, 4*NS)

    def test_confirmation_resets_after_gap(self):
        points = [(0, UP), (1, DOWN), (3, DOWN), (4, DOWN), (5, DOWN)]
        t, _, _, _ = self.run_policy(points, 'confirm120_all')
        first = t[t.decision_ns == 0].iloc[0]
        self.assertEqual(first.trigger_ns, 5*NS)

    def test_shared_depth_limits_simultaneous_closes(self):
        t, a, _, _ = self.run_policy([(0, UP), (1, UP), (2, UP), (4, DOWN)], depth=1)
        closes = t[t.direction == 1]
        self.assertEqual(closes.exit_ns.tolist(), [int(4.5*NS), 5*NS, int(5.5*NS)])
        self.assertGreater(a['exit_depth_waits'], 0)
        self.assertEqual(a['entry_depth_cancel'], 1)

    def test_tp_precedes_same_timestamp_reverse(self):
        s, _, _ = fixture([(0, UP), (2, DOWN)])
        idx = s[0]['qt'] >= 2*NS
        s[0]['bid'][idx] += 5; s[0]['ask'][idx] += 5
        t, _, _, _ = simulate(s, POLICIES['reverse60_all'])
        first = t[t.decision_ns == 0].iloc[0]
        self.assertEqual(first.exit_reason, 'take_profit')
        self.assertEqual(first.trigger_ns, 2*NS)
        self.assertEqual(first.net_cny, 280)

    def test_per_lot_stop_and_trailing(self):
        s, _, _ = fixture([(0, UP)])
        s[0]['bid'][s[0]['qt'] >= 2*NS] -= 8
        s[0]['ask'][s[0]['qt'] >= 2*NS] -= 8
        t, _, _, _ = simulate(s, POLICIES['fixed60'])
        self.assertEqual(t.exit_reason.iloc[0], 'stop_loss')
        s, _, _ = fixture([(0, UP)])
        s[0]['bid'][s[0]['qt'] >= 2*NS] += 7
        s[0]['ask'][s[0]['qt'] >= 2*NS] += 7
        s[0]['bid'][s[0]['qt'] >= 3*NS] -= 2
        s[0]['ask'][s[0]['qt'] >= 3*NS] -= 2
        t, _, _, _ = simulate(s, POLICIES['trail120'])
        self.assertEqual(t.exit_reason.iloc[0], 'trailing')

    def test_entry_timeout_and_spread_cancel(self):
        s, _, _ = fixture([(0, UP), (1, UP), (1.5, UP)], end=10)
        s[0]['close'] = 100*NS
        keep = (s[0]['qt'] == 0) | (s[0]['qt'] >= 6*NS)
        for k in ['qt', 'bid', 'ask', 'bv', 'av']:
            s[0][k] = s[0][k][keep]
        t, a, _, _ = simulate(s, POLICIES['fixed8'])
        self.assertEqual(len(t), 0)
        self.assertEqual(a['entry_timeout'], 2)
        self.assertEqual(a['stale_blocks'], 1)
        s, _, _ = fixture([(0, UP)])
        s[0]['ask'][1:] += 4
        _, a, _, _ = simulate(s, POLICIES['fixed60'])
        self.assertEqual(a['entry_spread_cancel'], 1)

    def test_capacity_released_only_after_fill_no_cooldown(self):
        s, _, _ = fixture([(0, UP), (8, UP), (8.5, UP)])
        t, a, _, _ = simulate(s, POLICIES['fixed8'], cap=1)
        self.assertEqual(t.decision_ns.tolist(), [0, int(8.5*NS)])
        self.assertEqual(a['capacity_blocks'], 1)

    def test_future_prefix_invariance(self):
        s, _, _ = fixture([(0, UP), (1, UP), (5, DOWN), (20, DOWN)])
        _, _, _, full = simulate(s, POLICIES['reverse60_latest'], trace=True)
        short = deepcopy(s)
        for k in ['qt', 'bid', 'ask', 'bv', 'av']:
            short[0][k] = short[0][k][s[0]['qt'] <= 10*NS]
        for k in ['pt', 'probs', 'spread']:
            short[0][k] = short[0][k][s[0]['pt'] <= 10*NS]
        _, _, _, prefix = simulate(short, POLICIES['reverse60_latest'], trace=True)
        pd.testing.assert_frame_equal(prefix, full[full.ts_ns <= 10*NS].reset_index(drop=True))

    def test_single_lot_matches_historical_engine(self):
        s, pred, book = fixture([(0, UP)])
        row = next(pred.itertuples(index=False))
        for name in ['fixed8', 'fixed60', 'fixed120', 'trail120']:
            spec = POLICIES[name]
            old = dict(horizon=spec['horizon'], take=spec['take']/100 if spec['take'] else None,
                       stop=spec['stop']/100 if spec['stop'] else float('inf'),
                       arm=spec['arm']/100 if spec['arm'] else None,
                       back=spec['back']/100 if spec['back'] else None, reverse=False, confirm=0.)
            q = resolve(row, book_arrays(book), 'long', old)
            t, a, _, _ = simulate(s, spec)
            self.assertEqual(t.exit_ns.iloc[0], q['exit_ns'])
            self.assertEqual(t.net_cny.iloc[0], q['net_cny'])

    def test_session_clipping_and_unresolved(self):
        s, _, _ = fixture([(0, UP)])
        s[0]['close'] = 50*NS
        t, _, _, _ = simulate(s, POLICIES['fixed120'])
        self.assertEqual(t.exit_reason.iloc[0], 'session_end')
        self.assertEqual(t.trigger_ns.iloc[0], 48*NS)
        s, _, _ = fixture([(0, UP)], end=3)
        s[0]['close'] = 200*NS
        _, a, _, _ = simulate(s, POLICIES['fixed60'])
        self.assertEqual(a['unresolved_positions'], 1)


if __name__ == '__main__':
    unittest.main()
