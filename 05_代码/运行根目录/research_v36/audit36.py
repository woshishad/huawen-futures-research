"""Independent scalar execution replay and aggregate portfolio accounting."""
from common36 import *
from execution36 import prepare
from reference36 import replay


def ledger(trades, sessions, unresolved=None):
    unresolved = pd.DataFrame(unresolved or [])
    for _, g in trades.groupby('session_id'):
        s = next(s for s in sessions if s['sid'] == g.session_id.iloc[0])
        for timecol, pricecol, opening in [('entry_ns', 'entry_ticks', True), ('exit_ns', 'exit_ticks', False)]:
            k = np.searchsorted(s['qt'], g[timecol].to_numpy(np.int64))
            assert np.array_equal(s['qt'][k], g[timecol])
            buy = g.direction.to_numpy() == (1 if opening else -1)
            prices = np.where(buy, s['ask'][k], s['bid'][k])
            assert np.array_equal(prices, g[pricecol])
        fills = pd.concat([
            pd.DataFrame(dict(t=g.entry_ns, buy=g.direction.eq(1))),
            pd.DataFrame(dict(t=g.exit_ns, buy=g.direction.eq(-1)))])
        if len(unresolved):
            u = unresolved[unresolved.session_id.eq(s['sid'])]
            k = np.searchsorted(s['qt'], u.entry_ns.to_numpy(np.int64))
            assert np.array_equal(s['qt'][k], u.entry_ns)
            np.testing.assert_array_equal(np.where(u.direction.eq(1), s['ask'][k], s['bid'][k]), u.entry_ticks)
            fills = pd.concat([fills, pd.DataFrame(dict(t=u.entry_ns, buy=u.direction.eq(1)))])
        depth = fills.groupby(['t', 'buy']).size().reset_index(name='size')
        for r in depth.itertuples(index=False):
            k = np.searchsorted(s['qt'], r.t)
            assert r.size <= (s['av'][k] if r.buy else s['bv'][k])
    if len(trades):
        assert (trades.entry_ns >= trades.decision_ns+100_000_000).all()
        assert (trades.exit_ns >= trades.trigger_ns+100_000_000).all()
        np.testing.assert_allclose(trades.gross_cny, trades.direction*(trades.exit_ticks-trades.entry_ticks)*TICK_VALUE)
        np.testing.assert_allclose(trades.net_cny, trades.gross_cny-trades.fee_cny-trades.slippage_cny)
        np.testing.assert_allclose(trades.open_fee_cny, 20.)
        np.testing.assert_allclose(trades.close_fee_cny, 0.)
        np.testing.assert_allclose(trades.open_slippage_cny, 50.)
        np.testing.assert_allclose(trades.close_slippage_cny, 50.)


def equity_audit(trades, curve, sessions):
    # Rebuild net liquidation equity from independent cash events plus the
    # signed inventory cost basis, including gross exposure for hedged lots.
    if not len(curve):
        assert not len(trades)
        return 0.
    events = []
    for r in trades.itertuples(index=False):
        events.append((r.entry_ns, -70., int(r.direction == 1), int(r.direction == -1),
                       r.entry_ticks if r.direction == 1 else 0, r.entry_ticks if r.direction == -1 else 0))
        events.append((r.exit_ns, r.gross_cny-50., -int(r.direction == 1), -int(r.direction == -1),
                       -r.entry_ticks if r.direction == 1 else 0, -r.entry_ticks if r.direction == -1 else 0))
    if events:
        ev = pd.DataFrame(events, columns=['t', 'cash', 'longs', 'shorts', 'long_basis', 'short_basis'])
        ev = ev.groupby('t').sum().sort_index().cumsum()
        i = np.searchsorted(ev.index.to_numpy(), curve.ts_ns, side='right')-1
        state = np.zeros((len(curve), 5)); mask = i >= 0
        state[mask] = ev.to_numpy()[i[mask]]
    else:
        state = np.zeros((len(curve), 5))
    quotes = pd.concat([pd.DataFrame(dict(t=s['qt'], bid=s['bid'], ask=s['ask'])) for s in sessions]).set_index('t')
    q = quotes.loc[curve.ts_ns]
    cash, longs, shorts, lb, sb = state.T
    expected = cash+((longs*q.bid.to_numpy()-lb)+(sb-shorts*q.ask.to_numpy()))*TICK_VALUE-50*(longs+shorts)
    np.testing.assert_allclose(expected, curve.equity_cny, atol=1e-8)
    np.testing.assert_allclose(cash, curve.cash_cny, atol=1e-8)
    np.testing.assert_array_equal(longs, curve.long_lots)
    np.testing.assert_array_equal(shorts, curve.short_lots)
    path = np.r_[0., expected]
    return float((np.maximum.accumulate(path)-path).max())


def main():
    frozen = read(OUT / 'plan.json')
    for n, h in frozen['code'].items():
        assert digest(SOURCE / n) == h, n
    for n, h in frozen['inputs'].items():
        assert digest(WORKSPACE / n) == h, n
    books = joblib.load(ROOT / OLD['books_path'])
    frames = [pd.read_csv(OUT / f'strategies_{p}.csv') for p in ['early', 'final']]
    records = pd.concat(frames, ignore_index=True)
    assert len(frames[0]) == len(recipes())*2
    assert len(frames[1]) == len(recipes())+len(models())
    assert records.tag.is_unique
    ntrades = 0; cache = {}; replay_count = 0; unresolved_replays = 0; open_lots = []
    selected = set(read(OUT / 'selection.json')['ids'])
    for r in records.itertuples(index=False):
        key = (r.model, r.phase)
        if key not in cache:
            cache.clear()
            cache[key] = prepare(pd.read_parquet(prediction_path(*key)), books)
        sessions = cache[key]
        checkpoint = read(OUT / 'runs' / f'{r.tag}.json')
        assert checkpoint['plan_hash'] == digest(OUT / 'plan.json')
        assert checkpoint['trades_hash'] == digest(OUT / 'runs' / f'{r.tag}.parquet')
        t = pd.read_parquet(OUT / 'runs' / f'{r.tag}.parquet')
        assert len(t) == r.trades
        unresolved = []
        if r.unresolved_positions:
            independent = replay(sessions, POLICIES[r.policy], r.probability, int(r.cap), allow_unresolved=True)
            pd.testing.assert_frame_equal(independent.reset_index(drop=True), t[independent.columns].reset_index(drop=True),
                                           check_dtype=False, atol=1e-8, rtol=0)
            unresolved = independent.attrs['unresolved']
            assert len(unresolved) == r.unresolved_positions
            for lot in unresolved:
                assert lot['trigger_ns'] is not None
                open_lots.append(dict(tag=r.tag, phase=r.phase, **lot))
            unresolved_replays += 1
            print('INCOMPLETE_CONFIRMED', r.tag, len(unresolved), flush=True)
        ledger(t, sessions, unresolved); ntrades += len(t)
        np.testing.assert_allclose([t.net_cny.sum(), t.gross_cny.sum(), t.fee_cny.sum(), t.slippage_cny.sum()],
                                   [r.net_cny, r.gross_cny, r.fee_cny, r.slippage_cny])
        np.testing.assert_allclose(r.ending_cash_cny, r.net_cny-70*r.unresolved_positions)
        assert r.filled_entries == r.trades+r.unresolved_positions
        assert r.max_gross_lots <= r.cap and r.max_reserved_lots <= r.cap
        assert r.qualified_signals == r.submitted_entries+r.capacity_blocks+r.stale_blocks
        assert r.submitted_entries == r.filled_entries+r.entry_timeout+r.entry_spread_cancel+r.entry_depth_cancel
        if r.phase == 'final' and r.id in selected:
            assert r.unresolved_positions == 0
            independent = replay(sessions, POLICIES[r.policy], r.probability, int(r.cap))
            assert len(independent) == len(t), r.tag
            if len(t):
                pd.testing.assert_frame_equal(independent.reset_index(drop=True), t[independent.columns].reset_index(drop=True),
                                               check_dtype=False, atol=1e-8, rtol=0)
            curve = pd.read_parquet(OUT / 'curves' / f'{r.tag}.parquet')
            dd = equity_audit(t, curve, sessions)
            np.testing.assert_allclose(dd, r.mtm_drawdown)
            assert ((curve.long_lots+curve.short_lots+curve.pending_entries) <= r.cap).all()
            replay_count += 1
            print('AUDITED', replay_count, r.tag, len(t), flush=True)
    from run36 import choose
    before = digest(OUT / 'selection.json'); choose(frames[0])
    assert digest(OUT / 'selection.json') == before
    csv(OUT / 'unresolved_runs.csv', records[records.unresolved_positions.gt(0)])
    csv(OUT / 'unresolved_lots.csv', pd.DataFrame(open_lots))
    value = dict(passed=True, strategy_ledger_files=len(records), trade_records=ntrades,
                 independent_scalar_replays=replay_count, independently_rebuilt_equity_curves=replay_count,
                 incomplete_runs=int(records.unresolved_positions.gt(0).sum()),
                 incomplete_runs_independently_replayed=unresolved_replays,
                 incomplete_open_lots=len(open_lots),
                 all_selected_final_runs_complete=True,
                 shared_depth_checked=True, early_selection_reproduced=True,
                 input_hashes=len(frozen['inputs']), independent_unseen=False)
    dump(OUT / 'audit.json', value)
    print(value, flush=True)


if __name__ == '__main__':
    main()
