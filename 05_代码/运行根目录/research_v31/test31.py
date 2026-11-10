"""Behavior checks for the new costs, time boundaries and history representation."""
import unittest
from types import SimpleNamespace
from common31 import *
from execution31 import factor_resolve
from neural31 import window


class NewCostTests(unittest.TestCase):
    def setUp(self):
        times = (np.arange(0, 131, .5)*1e9).astype(np.int64)
        self.arrays = (times, np.full(len(times), 1000), np.full(len(times), 1001),
                       np.ones(len(times))*10, np.ones(len(times))*10)
        self.row = SimpleNamespace(ts_ns=0, spread=1., close_ns=200_000_000_000, trade_date='2026-06-22')

    def observations(self):
        times = (np.arange(1, 6, .5)*1e9).astype(np.int64)
        return pd.DataFrame(dict(ts_ns=times, p_up=.2, p_down=.7, p_flat=.1,
                                 ofi1_3s=1., weighted_imbalance=.2, micro_offset=.1, momentum_3s=1.))

    def test_flat_book_both_sides_pay_220(self):
        for side in SIDES:
            q = resolve(self.row, self.arrays, side, policy(8))
            self.assertEqual(q['net_cny'], -220.)
            self.assertEqual(q['open_fee_cny'], 20.)
            self.assertEqual(q['close_fee_cny'], 0.)
            self.assertEqual(q['open_slippage_cny'], 50.)
            self.assertEqual(q['close_slippage_cny'], 50.)

    def test_factor_exit_confirmation_and_cash(self):
        q = factor_resolve(self.row, self.arrays, 'long', policy(60, 'factor'), self.observations())
        self.assertEqual(q['trigger_ns'], 3_000_000_000)
        self.assertEqual(q['exit_ns'], 3_500_000_000)
        self.assertEqual(q['net_cny'], -220.)
        self.assertEqual(q['reason'], 'direction_decay')

    def test_factor_exit_ignores_future_after_fill(self):
        obs = self.observations()
        first = factor_resolve(self.row, self.arrays, 'long', policy(60, 'factor'), obs)
        arrays = tuple(a.copy() for a in self.arrays)
        arrays[1][10:] += 200
        arrays[2][10:] += 200
        obs.loc[obs.ts_ns > 4_000_000_000, ['p_down', 'p_up']] = [.1, .8]
        second = factor_resolve(self.row, arrays, 'long', policy(60, 'factor'), obs)
        self.assertEqual(first['net_cny'], second['net_cny'])
        self.assertEqual(first['exit_ns'], second['exit_ns'])

    def test_cost_changes_trigger_not_just_final_balance(self):
        arrays = tuple(a.copy() for a in self.arrays)
        arrays[1][4:] += 5
        arrays[2][4:] += 5
        new = resolve(self.row, arrays, 'long', policy(8))
        old = resolve(self.row, arrays, 'long', policy(8), cost=Costs(40, 240, 1))
        self.assertEqual(new['reason'], '止盈')
        self.assertEqual(old['reason'], '到期')
        self.assertLess(new['exit_ns'], old['exit_ns'])

    def test_purge_actual_label_end(self):
        base = 1_000_000_000_000
        times = np.array([base, base+20_000_000_000, base+40_000_000_000])
        meta = pd.DataFrame(dict(ts_ns=times, trade_date=[DATES[0], DATES[1], DATES[2]], session_id=['a', 'b', 'c']))
        lab = pd.DataFrame(dict(last_ns=[times[2]+1, times[1]+1, times[2]+1], y=[1., 1., 1.]))
        train, test, boundary = split(meta, lab, PHASES[0], needed=['y'])
        np.testing.assert_array_equal(train, [1])
        self.assertEqual(boundary, times[2])

    def test_window_keeps_every_observed_snapshot(self):
        full = pd.DataFrame(dict(ts_ns=np.arange(30)*500_000_000, factor_start_ns=0, gap_seconds=.5))
        ix, ex, length = window(full, np.array([19]), 8)
        self.assertEqual(length[0], 17)
        np.testing.assert_array_equal(ix[0, :17], np.arange(3, 20))
        prefix = full.iloc[:20].copy()
        np.testing.assert_array_equal(window(prefix, np.array([19]), 8)[0], ix)
        self.assertTrue((ex[0, 17:] == 0).all())

    def test_histogram_cache_budget_preserves_predictions(self):
        from xgboost import XGBClassifier
        rng = np.random.default_rng(31)
        x = rng.normal(size=(400, 16)).astype(np.float32)
        y = (x[:, 0] + x[:, 1] > 0).astype(int)
        params = dict(n_estimators=30, max_depth=4, max_bin=32, tree_method='hist',
                      n_jobs=2, random_state=2026)
        a = XGBClassifier(**params).fit(x, y)
        b = XGBClassifier(**params, max_cached_hist_node=2).fit(x, y)
        np.testing.assert_allclose(a.predict_proba(x), b.predict_proba(x), atol=1e-7)

    def test_historical_rank_has_no_first_fold_history(self):
        from evaluate31 import signals
        f = pd.DataFrame({name: [0] for name in META})
        f['ev_h8_long'], f['ev_h8_short'] = 2., 1.
        recipe = dict(model='cat438_dense', gate='rank_direction', target='h8', threshold=0.)
        s, obs = signals(recipe, PHASES[0], {('cat438_dense', PHASES[0]): f})
        self.assertIsNone(obs)
        self.assertTrue((s[['pred_long','pred_short']].to_numpy() < 0).all())

    def test_lightgbm_histogram_budget_preserves_predictions(self):
        from history31 import fit_head
        from model14 import classifier
        rng = np.random.default_rng(31)
        x = rng.normal(size=(600, 16)).astype(np.float32)
        y = (x[:, 0] + x[:, 1] > 0).astype(int)
        weights = np.ones(len(x))
        a = classifier('lgb', x, y, weights, threads=8)
        b = fit_head('lgb', x, y, weights)
        np.testing.assert_allclose(a.predict_proba(x), b.predict_proba(x), atol=1e-7)

    def test_independent_factor_exit_matches_with_confirmation_gaps(self):
        from audit31 import independent_factor
        qt,bid,ask,bv,av = self.arrays
        quotes = pd.DataFrame(dict(ts_ns=qt, bid_price1=bid*TICK, ask_price1=ask*TICK,
                                   bid_volume1=bv, ask_volume1=av))
        for side in SIDES:
            for gap in [False, True]:
                obs = self.observations()
                if side == 'short':
                    obs[['p_up','p_down']] = obs[['p_down','p_up']].to_numpy()
                if gap:
                    obs = obs[~obs.ts_ns.between(2_000_000_000, 3_000_000_000)]
                a = factor_resolve(self.row, self.arrays, side, policy(60,'factor'), obs)
                b = independent_factor(self.row, quotes, obs, side, policy(60,'factor'), EX, COST)
                for field in ['entry_ns','exit_ns','trigger_ns','net_cny','path_min','path_max','path_drawdown','reason']:
                    self.assertEqual(a[field], b[field])

    def test_factor_cost_update_prefix_invariant(self):
        x = np.load(ROOT/'output_v15/factors.npy', mmap_mode='r')[:101]
        whole, names = cost_factors(x)
        np.testing.assert_array_equal(cost_factors(x[:50])[0], whole[:50])
        self.assertEqual(len(names), 36)

    def test_exact_one_tick_pullback_uses_cash_comparison(self):
        from audit31 import independent_factor
        for side in SIDES:
            arrays = tuple(a.copy() for a in self.arrays)
            sign = 1 if side == 'long' else -1
            arrays[1][2:4] += sign*4
            arrays[2][2:4] += sign*4
            arrays[1][4:] += sign*3
            arrays[2][4:] += sign*3
            obs = self.observations().iloc[:4].copy()
            obs[['p_up','p_down']] = [.35, .4] if side == 'long' else [.4, .35]
            obs[['ofi1_3s','weighted_imbalance','micro_offset']] = 0.
            qt, bid, ask, bv, av = arrays
            quotes = pd.DataFrame(dict(ts_ns=qt, bid_price1=bid*TICK,
                ask_price1=ask*TICK, bid_volume1=bv, ask_volume1=av))
            a = factor_resolve(self.row, arrays, side, policy(60,'factor'), obs)
            b = independent_factor(self.row, quotes, obs, side, policy(60,'factor'), EX, COST)
            for result in [a, b]:
                self.assertEqual(result['reason'], 'profit_pullback')
                self.assertEqual(result['trigger_ns'], 2_000_000_000)
                self.assertEqual(result['net_cny'], 80.)


if __name__ == '__main__':
    unittest.main()
