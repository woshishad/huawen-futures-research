"""Validate temporal fitting, targets, gate outputs, fills, and account equity."""
from common37 import *
from execution37 import prepare, simulate
from reference37 import replay
from evaluate37 import signals
from train37 import estimates, split
from dataclasses import replace


def terms(stress):
    return (replace(COST, open_cny=40) if stress == 'fee40' else
            replace(COST, slip_ticks=1) if stress == 'slip1' else COST), (.5 if stress == 'latency500' else .1)


def ledger(t, sessions, cost, latency):
    for sid, g in t.groupby('session_id'):
        s = next(z for z in sessions if z['sid'] == sid)
        for tc, pc, buy_side in [('entry_ns', 'entry_ticks', 1), ('exit_ns', 'exit_ticks', -1)]:
            k = np.searchsorted(s['qt'], g[tc].to_numpy(np.int64))
            np.testing.assert_array_equal(s['qt'][k], g[tc])
            np.testing.assert_array_equal(np.where(g.direction.eq(buy_side), s['ask'][k], s['bid'][k]), g[pc])
        fills = pd.concat([pd.DataFrame(dict(t=g.entry_ns, buy=g.direction.eq(1))),
                           pd.DataFrame(dict(t=g.exit_ns, buy=g.direction.eq(-1)))])
        for r in fills.groupby(['t', 'buy']).size().reset_index(name='qty').itertuples(index=False):
            k = np.searchsorted(s['qt'], r.t)
            assert r.qty <= (s['av'][k] if r.buy else s['bv'][k])
    if len(t):
        assert (t.entry_ns >= t.decision_ns+int(latency*NS)).all()
        assert (t.exit_ns >= t.trigger_ns+int(latency*NS)).all()
        np.testing.assert_allclose(t.gross_cny, t.direction*(t.exit_ticks-t.entry_ticks)*TICK_VALUE)
        np.testing.assert_allclose(t.net_cny, t.gross_cny-cost.fee-cost.slippage)
        np.testing.assert_allclose(t.fee_cny, cost.fee)
        np.testing.assert_allclose(t.slippage_cny, cost.slippage)


def equity(t, curve, sessions, cost):
    opening = cost.open_cny+cost.slip_ticks*TICK_VALUE
    closing = cost.close_cny+cost.slip_ticks*TICK_VALUE
    events = []
    for r in t.itertuples(index=False):
        long = int(r.direction == 1); short = 1-long
        events.append((r.entry_ns, -opening, long, short, long*r.entry_ticks, short*r.entry_ticks))
        events.append((r.exit_ns, r.gross_cny-closing, -long, -short, -long*r.entry_ticks, -short*r.entry_ticks))
    if not len(curve):
        assert not len(t)
        return 0.
    state = np.zeros((len(curve), 5))
    if events:
        ev = pd.DataFrame(events, columns=['t', 'cash', 'long', 'short', 'lb', 'sb']).groupby('t').sum().sort_index().cumsum()
        k = np.searchsorted(ev.index, curve.ts_ns, side='right')-1
        mask = k >= 0; state[mask] = ev.to_numpy()[k[mask]]
    quotes = pd.concat([pd.DataFrame(dict(t=s['qt'], bid=s['bid'], ask=s['ask'])) for s in sessions]).set_index('t')
    q = quotes.loc[curve.ts_ns]; cash, longs, shorts, lb, sb = state.T
    expected = cash+((longs*q.bid.to_numpy()-lb)+(sb-shorts*q.ask.to_numpy()))*TICK_VALUE-closing*(longs+shorts)
    np.testing.assert_allclose(expected, curve.equity_cny)
    np.testing.assert_allclose(cash, curve.cash_cny)
    np.testing.assert_array_equal(longs, curve.long_lots)
    np.testing.assert_array_equal(shorts, curve.short_lots)
    path = np.r_[0., expected]
    return float((np.maximum.accumulate(path)-path).max())


def model_checks(meta, x, labels):
    count = 0
    for phase in PHASES:
        fit, cal, test, boundary, cal_start = split(meta, labels, phase)
        for model in CONFIGS:
            stem = f'{model}_{phase}'
            bundle = joblib.load(OUT / 'models' / f'{stem}.joblib')
            np.testing.assert_array_equal(bundle['fit_rows'], fit.row_id)
            np.testing.assert_array_equal(bundle['cal_rows'], cal.row_id)
            assert bundle['fit_label_end']+10*NS < cal_start
            assert bundle['cal_label_end']+10*NS < boundary
            assert bundle['labels_hash'] == digest(OUT / 'labels.parquet')
            assert bundle['plan_hash'] == digest(OUT / 'plan.json')
            pred = pd.read_parquet(OUT / 'predictions' / f'{stem}.parquet')
            expected = estimates(bundle, np.asarray(x[test]))
            np.testing.assert_array_equal(pred.ts_ns, meta.ts_ns.iloc[test])
            for mode, values in expected.items():
                np.testing.assert_allclose(pred[[f'{mode}_{t}' for t in TARGETS]], values, rtol=0, atol=1e-8)
            cp = read(OUT / 'checkpoints' / f'{stem}.json')
            for name, h in cp['files'].items():
                assert digest(OUT / name) == h
            count += 1
            print('MODEL_AUDITED', stem, flush=True)
    return count


def label_checks(meta, labels, books):
    sample = labels[labels.valid].sample(n=120, random_state=SEED)
    checked = 0; cache = {}
    for r in sample.itertuples(index=False):
        row = meta.iloc[r.row_id]
        if row.session_id not in cache:
            cache[row.session_id] = book_arrays(books[row.session_id])
        arrays = cache[row.session_id]; qt = arrays[0]
        for policy, spec in POLICIES.items():
            cut = (qt >= row.ts_ns) & (qt <= row.ts_ns+(spec['horizon']+5)*NS)
            for side, sign in [('long', 1), ('short', -1)]:
                s = dict(sid=row.session_id, day=row.trade_date, close=int(row.close_ns),
                         pt=np.array([row.ts_ns], dtype=np.int64), spread=np.array([row.spread]),
                         probs=np.array([[.1, .1, .8] if sign == 1 else [.8, .1, .1]]), entry_sign=np.array([sign]))
                s.update({k: a[cut] for k, a in zip(['qt', 'bid', 'ask', 'bv', 'av'], arrays)})
                trades, stats, _, _ = simulate([s], spec, cap=1)
                assert stats['unresolved_positions'] == 0
                assert bool(len(trades)) == getattr(r, f'filled_{policy}_{side}')
                expected = getattr(r, f'{policy}_{side}')
                np.testing.assert_allclose(trades.net_cny.sum(), expected)
                if len(trades):
                    assert trades.exit_ns.iloc[0] == getattr(r, f'end_{policy}_{side}')
                checked += 1
    return checked


def main():
    frozen = freeze(); meta, x, labels = load()
    for n, h in read(OUT / 'features_ready.json')['files'].items():
        assert digest(OUT / n) == h
    nmodels = model_checks(meta, x, labels)
    books = joblib.load(ROOT / OLD['books_path'])
    nlabels = label_checks(meta, labels, books)
    print('LABELS_AUDITED', nlabels, flush=True)
    early = pd.read_csv(OUT / 'strategies_early.csv'); final = pd.read_csv(OUT / 'strategies_final.csv')
    records = pd.concat([early, final], ignore_index=True)
    selection = read(OUT / 'selection.json'); selected = set(selection['ids'])
    assert len(early) == len(recipes())*2
    assert len(final) == len(recipes())+len(selected)*4 and records.tag.is_unique
    config_by_id = {r['id']: r for r in recipes()}
    base_cache = {}; pred_cache = {}; ntrades = 0; nreplays = 0; ncurves = 0; unresolved = []
    for r in records.itertuples(index=False):
        if r.phase not in base_cache:
            base_cache[r.phase] = direction(r.phase)
        key = (r.model, r.phase)
        if r.model != 'direction_only' and key not in pred_cache:
            pred_cache[key] = pd.read_parquet(OUT / 'predictions' / f'{r.model}_{r.phase}.parquet')
        recipe = config_by_id[r.id]
        frame = signals(base_cache[r.phase], pred_cache.get(key), recipe)
        sessions = prepare(frame, books); cost, latency = terms(r.stress)
        path = OUT / 'runs' / f'{r.tag}.parquet'; checkpoint = read(OUT / 'runs' / f'{r.tag}.json')
        assert checkpoint['plan_hash'] == digest(OUT / 'plan.json')
        assert checkpoint['trades_hash'] == digest(path)
        t = pd.read_parquet(path); ledger(t, sessions, cost, latency)
        assert len(t) == r.trades and r.filled_entries == r.trades+r.unresolved_positions
        np.testing.assert_allclose([t.net_cny.sum(), t.gross_cny.sum(), t.fee_cny.sum(), t.slippage_cny.sum()],
                                   [r.net_cny, r.gross_cny, r.fee_cny, r.slippage_cny])
        np.testing.assert_allclose(r.ending_cash_cny, r.net_cny-(cost.open_cny+cost.slip_ticks*TICK_VALUE)*r.unresolved_positions)
        assert r.max_gross_lots <= r.cap and r.max_reserved_lots <= r.cap
        assert r.qualified_signals == r.submitted_entries+r.capacity_blocks+r.stale_blocks
        assert r.submitted_entries == r.filled_entries+r.entry_timeout+r.entry_spread_cancel+r.entry_depth_cancel
        ntrades += len(t)
        if (r.phase == 'final' and r.id in selected) or r.unresolved_positions:
            ref = replay(sessions, model_policy(recipe), r.probability, int(r.cap), allow_unresolved=True, cost=cost, latency=latency)
            assert len(ref) == len(t), r.tag
            if len(ref):
                pd.testing.assert_frame_equal(ref.reset_index(drop=True), t[ref.columns].reset_index(drop=True), check_dtype=False, rtol=0, atol=1e-8)
            assert len(ref.attrs['unresolved']) == r.unresolved_positions
            unresolved.extend([dict(tag=r.tag, **z) for z in ref.attrs['unresolved']])
            nreplays += 1
            if r.phase == 'final' and r.id in selected and not r.unresolved_positions:
                curve = pd.read_parquet(OUT / 'curves' / f'{r.tag}.parquet')
                dd = equity(t, curve, sessions, cost)
                np.testing.assert_allclose(dd, r.mtm_drawdown)
                assert (curve.long_lots+curve.short_lots+curve.pending_entries <= r.cap).all()
                ncurves += 1
            print('ACCOUNT_AUDITED', r.tag, len(t), flush=True)
    from evaluate37 import choose
    before = digest(OUT / 'selection.json'); choose(early); assert digest(OUT / 'selection.json') == before
    csv(OUT / 'unresolved_runs.csv', records[records.unresolved_positions.gt(0)])
    if unresolved:
        csv(OUT / 'unresolved_lots.csv', pd.DataFrame(unresolved))
    summary = dict(passed=True, reproduced_model_bundles=nmodels, independent_label_sides=nlabels,
        ledger_files=len(records), trade_records=ntrades, independent_account_replays=nreplays,
        rebuilt_equity_curves=ncurves, incomplete_runs=int(records.unresolved_positions.gt(0).sum()),
        input_hashes=len(frozen['inputs']), early_selection_reproduced=True, independent_unseen=False)
    dump(OUT / 'audit.json', summary); print(summary, flush=True)


if __name__ == '__main__':
    main()
