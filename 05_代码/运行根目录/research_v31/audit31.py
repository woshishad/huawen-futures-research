"""Verify labels, temporal boundaries, selected replays and preserved artifacts."""
from common31 import *
from audit29 import replay, independent_one
from evaluate31 import recipes, signals
from types import SimpleNamespace
import subprocess


def independent_factor(row, quotes, obs, side, pol, ex, cost):
    q = independent_one(row, quotes, None, side, pol, ex, cost)
    if not q['filled'] or q.get('exit_ns') is None:
        return q
    qt = quotes.ts_ns.to_numpy(np.int64)
    bid = np.rint(quotes.bid_price1.to_numpy()/TICK).astype(int)
    ask = np.rint(quotes.ask_price1.to_numpy()/TICK).astype(int)
    f = obs[(obs.ts_ns > q['entry_ns']) & (obs.ts_ns < q['trigger_ns'])]
    if not len(f):
        return q
    times = f.ts_ns.to_numpy(np.int64)
    indexes = np.searchsorted(qt, times, side='right')-1
    eligible_time = times-qt[indexes] <= 1_000_000_000
    sign = 1 if side == 'long' else -1
    own = f.p_up.to_numpy() if sign == 1 else f.p_down.to_numpy()
    other = f.p_down.to_numpy() if sign == 1 else f.p_up.to_numpy()
    pressure = (sign*f.ofi1_3s.to_numpy() < 0) & (sign*f.weighted_imbalance.to_numpy() < -.1) & (sign*f.micro_offset.to_numpy() < 0)
    conditions = [(own < .33) | (other-own >= .1), pressure,
                  (times-q['entry_ns'] >= 15_000_000_000) & (sign*f.momentum_3s.to_numpy() <= 0) & (own < .4)]
    candidates = []
    names = ['direction_decay', 'book_reversal', 'momentum_stall']
    gaps = np.r_[True, np.diff(times) > 1_000_000_000]
    for priority, (name, condition) in enumerate(zip(names, conditions)):
        hit = condition & eligible_time
        starts = hit & (gaps | np.r_[True, ~hit[:-1]])
        start_times = np.maximum.accumulate(np.where(starts, times, 0))
        confirmed = np.flatnonzero(hit & (times-start_times >= 2_000_000_000))
        if len(confirmed):
            candidates.append((int(times[confirmed[0]]), priority, name))
    entry = int(np.searchsorted(qt, q['entry_ns']))
    opening = int(round(q['entry_price']/TICK))
    marks = bid if sign == 1 else ask
    liquidation = sign*(marks[entry:]-opening)*TICK_VALUE-cost.open_cny-cost.close_cny-2*cost.slip_ticks*TICK_VALUE
    peak = np.maximum.accumulate(liquidation)
    positions = indexes-entry
    pullback = eligible_time & (peak[positions] >= .2*TICK_VALUE) & (peak[positions]-liquidation[positions] >= TICK_VALUE) & ((other>own) | pressure)
    where = np.flatnonzero(pullback)
    if len(where):
        candidates.append((int(times[where[0]]), 3, 'profit_pullback'))
    if not candidates:
        return q
    trigger, _, reason = min(candidates)
    delay = int(ex.latency*1e9)
    exits = np.flatnonzero(qt >= trigger+delay) if delay else np.flatnonzero(qt > trigger)
    q.update(trigger_ns=trigger, prediction_ns=trigger, reason=reason)
    if not len(exits):
        q['exit_ns'] = None
        return q
    end = int(exits[0])
    path = [0.] + [float(sign*(int(marks[k])-opening)*TICK_VALUE-cost.open_cny-cost.close_cny-2*cost.slip_ticks*TICK_VALUE)
                  for k in range(entry, end+1)]
    high, dd = 0., 0.
    for amount in path:
        high = max(high, amount)
        dd = max(dd, high-amount)
    q.update(exit_ns=int(qt[end]), exit_price=int(marks[end])*TICK,
        gross_cny=sign*(int(marks[end])-opening)*TICK_VALUE, net_cny=path[-1],
        path_min=min(path), path_max=max(path), path_drawdown=dd,
        max_quote_gap=float(np.diff(qt[entry:end+1]).max()/1e9) if end>entry else 0.)
    return q


def prediction_reproduction(meta, factors):
    from neural31 import predict as neural_predict
    from sequence15 import FactorWindows
    from sequence14 import MatrixBuilder
    from model11 import value
    full = pd.read_parquet(ROOT/'output_v15/metadata.parquet')
    full_factors, _ = cost_factors(np.load(ROOT/'output_v15/factors.npy', mmap_mode='r'))
    fb = FactorWindows(full, full_factors)
    raw_data = pd.concat([meta.reset_index(drop=True), pd.DataFrame(np.asarray(factors), columns=FEATURES)
                         .drop(columns=[c for c in FEATURES if c in meta])], axis=1)
    rb = MatrixBuilder(pd.read_parquet(ROOT/'output_v14/stream.parquet'), raw_data)
    index = pd.Index(meta.ts_ns)
    records = []
    cache_path = OUT/'prediction_reproduction.csv'
    old_records = pd.read_csv(cache_path).to_dict('records') if cache_path.exists() else []
    cache = {(r['model'], r['phase']): r for r in old_records}
    for cp in sorted((OUT/'checkpoints').glob('*.json')):
        record = read(cp)
        stem = cp.stem
        model_hash = digest(OUT/'models'/f'{stem}.joblib')
        prediction_hash = digest(OUT/'predictions'/f'{stem}.parquet')
        prior = cache.get((record['model'], record['phase']))
        if prior and prior.get('model_hash') == model_hash and prior.get('prediction_hash') == prediction_hash:
            records.append(prior)
            continue
        bundle = joblib.load(OUT/'models'/f'{stem}.joblib')
        saved = pd.read_parquet(OUT/'predictions'/f'{stem}.parquet')
        sample = saved.iloc[np.unique(np.linspace(0, len(saved)-1, 5).astype(int))]
        rows = index.get_indexer(sample.ts_ns)
        config = bundle['config']
        if 'state' in bundle:
            predicted = neural_predict(bundle, full, full_factors, meta, rows)
            columns = ['p_down','p_flat','p_up']+[f'ev_h{h}_{s}' for h in [8,30,60,120] for s in SIDES]+[f'profit_h{h}_{s}' for h in [8,30,60,120] for s in SIDES]
            actual_fits = 2
        elif 'width' in bundle:
            xv = rb.matrix(rows, config['seconds']) if config['representation'] == 'raw' else fb.matrix(meta.factor_row.iloc[rows].to_numpy(), config['seconds'])
            models = bundle['models']
            pf = value(models['fill'], xv, True)
            columns, pieces = [], []
            for s in SIDES:
                p = value(models[f'profit_{s}'], xv, True)
                columns += [f'ev_h8_{s}', f'profit_h8_{s}']
                pieces += [pf*(p*models[f'gain_{s}']-(1-p)*models[f'loss_{s}']), pf*p]
            predicted = np.column_stack(pieces)
            actual_fits = sum(not isinstance(models[k], dict) for k in ['fill','profit_long','profit_short'])
        else:
            models = bundle['models']
            xv = np.asarray(factors[np.ix_(rows, bundle['columns'])])
            if bundle['scaler'] is not None:
                xv = bundle['scaler'].transform(xv)
            columns, pieces = [], []
            if 'direction' in models:
                columns = ['p_down','p_flat','p_up']
                predicted = models['direction'].predict_proba(xv)
            elif config['kind'] == 'decomposed':
                for n in bundle['targets']:
                    m = models[n]
                    p = m['model'].predict_proba(xv)[:,1]
                    columns += [f'ev_{n}', f'profit_{n}']
                    pieces += [p*m['gain']-(1-p)*m['loss'],p]
                predicted = np.column_stack(pieces)
            elif 'joint' in models:
                columns = [f'ev_{n}' for n in bundle['targets']]
                predicted = np.asarray(models['joint'].predict(xv)).reshape(len(rows),len(columns))
            else:
                for n in bundle['targets']:
                    columns.append(f'ev_{n}')
                    pieces.append(models[n].predict(xv))
                    for q in [.1,.5,.9,.8]:
                        key=f'q{q}_{n}'
                        if key in models:
                            columns.append(f'q{int(q*100)}_{n}')
                            pieces.append(models[key].predict(xv))
                predicted=np.column_stack(pieces)
            actual_fits=len(models)
        expected = sample[columns].to_numpy(float)
        error = float(np.max(abs(predicted-expected)))
        np.testing.assert_allclose(predicted, expected, atol=1e-4, rtol=1e-5)
        records.append(dict(model=record['model'], phase=record['phase'], checked_rows=len(rows),
                            outputs=len(columns), max_abs_error=error, estimator_fit_calls=actual_fits,
                            model_hash=model_hash, prediction_hash=prediction_hash))
        csv(cache_path, pd.DataFrame(records))
    csv(cache_path, pd.DataFrame(records))
    return records


def check_ledger(t):
    if not len(t):
        return
    np.testing.assert_allclose(t.gross_cny-t.fee_cny-t.slippage_cny, t.net_cny, atol=1e-6)
    np.testing.assert_allclose(t.open_fee_cny+t.close_fee_cny, t.fee_cny, atol=1e-6)
    np.testing.assert_allclose(t.open_slippage_cny+t.close_slippage_cny, t.slippage_cny, atol=1e-6)
    assert (t.entry_ns > t.decision_ns).all() and (t.exit_ns >= t.entry_ns).all()
    assert (t.exit_ns >= t.trigger_ns).all()
    for c in ['entry_price', 'exit_price']:
        np.testing.assert_allclose(t[c]/TICK, np.rint(t[c]/TICK), atol=1e-7)


def main():
    assert read(OUT/'pipeline_complete.json')['completed']
    result = subprocess.run([sys.executable, str(Path(__file__).with_name('test31.py'))],
                            cwd=ROOT, capture_output=True, text=True)
    dump(OUT/'test_results.json', dict(returncode=result.returncode, output=result.stdout+result.stderr))
    assert result.returncode == 0
    meta, factors, labels = load()
    books = joblib.load(ROOT/OLD['books_path'])
    label_checks = 0
    for i in np.unique(np.linspace(0, len(meta)-1, 101).astype(int)):
        r = meta.iloc[i]
        for h in [5, 8, 10, 30, 60, 120]:
            for kind in ['fixed', 'protected']:
                if kind == 'protected' and h not in [8, 30, 60, 120]:
                    continue
                for side in SIDES:
                    q = independent_one(r, books[r.session_id], None, side, policy(h, kind), EX, COST)
                    truth = q['net_cny']/TICK_VALUE if q['filled'] and q.get('exit_ns') is not None else 0. if not q['filled'] else np.nan
                    name = f"{'fixed' if kind == 'fixed' else 'h'}{h}_{side}"
                    np.testing.assert_allclose(truth, labels.loc[i, name], equal_nan=True, atol=1e-7)
                    label_checks += 1
    checkpoints = [read(p) for p in (OUT/'checkpoints').glob('*.json')]
    for cp in checkpoints:
        assert cp['labels_last_ns'] < cp['boundary']
        assert cp['training_last_ns'] + 10_000_000_000 < cp['boundary']
        for name, expected in cp['files'].items():
            assert digest(OUT/name) == expected, name
    saved_selection = read(OUT/'selection_hash.json')['sha256']
    assert digest(OUT/'frozen_selection.json') == saved_selection
    frozen_code = read(OUT/'evaluation_plan.json')['code']
    correction = read(OUT/'implementation_correction.json')
    for name in ['common31.py','train31.py','neural31.py','history31.py','evaluate31.py','rules31.py','execution31.py']:
        expected = frozen_code[name]
        if name == correction['source']:
            assert correction['before_sha256'] == expected
            assert digest(WORKSPACE/correction['backup']/name) == expected
            assert correction['selection_unchanged'] and correction['affected_replays'] == 24
            expected = correction['after_sha256']
        assert digest(Path(__file__).with_name(name)) == expected, name
    plan = read(OUT/'plan.json')
    for name, expected in plan['protected_manifests'].items():
        assert digest(WORKSPACE/name) == expected, name
    selection = read(OUT/'frozen_selection.json')
    cache, strategy_replays, checked_trades, factor_replays = {}, 0, 0, 0
    record_table = pd.read_csv(OUT/'strategy_final.csv')
    for recipe in recipes():
        selected_recipe = recipe['id'] in selection['chosen_ids']
        if not selected_recipe and recipe['kind'] != 'factor':
            continue
        s, obs = signals(recipe, 'final', cache)
        for stress in ['base', 'latency500', 'extra_half_tick', 'extra_fee20'] if selected_recipe else ['base']:
            ex, cost = scenarios(stress)
            tag = f"{recipe['id']}_final_{stress}"
            saved = pd.read_csv(OUT/'trades'/f'{tag}.csv', dtype={'prediction_ns': 'Int64', 'confirmation_start_ns': 'Int64'})
            check_ledger(saved)
            np.testing.assert_allclose(saved.net_cny.sum(), record_table.loc[record_table.tag.eq(tag), 'net_cny'].iloc[0])
            import audit29
            original = audit29.independent_one
            if recipe['kind'] == 'factor':
                audit29.independent_one = independent_factor
            try:
                actual, audit = replay(s, books, obs, policy(recipe['horizon'], recipe['kind']), ex, cost)
            finally:
                audit29.independent_one = original
            assert len(actual) == len(saved), (tag, recipe, len(actual), len(saved), audit,
                                               read(OUT/'trades'/f'{tag}.json')['audit'])
            if len(actual):
                pd.testing.assert_frame_equal(actual, saved[actual.columns], check_dtype=False, atol=1e-7, rtol=1e-12)
            assert audit == read(OUT/'trades'/f'{tag}.json')['audit']
            strategy_replays += 1
            factor_replays += int(recipe['kind'] == 'factor')
            checked_trades += len(saved)
    ledger_files = 0
    for directory in ['trades', 'archive', 'controls_v29/trades', 'controls_v30/trades', 'holding/trades']:
        for p in (OUT/directory).glob('*.csv'):
            t = pd.read_csv(p)
            if {'gross_cny', 'fee_cny', 'slippage_cny', 'net_cny', 'entry_ns', 'trigger_ns'} <= set(t):
                check_ledger(t)
                ledger_files += 1
    # The exact-control reruns must reproduce the original current-cost results.
    pairs = [('controls_v29/strategy_results_final.csv',
              WORKSPACE/'04_实验结果/v29_半跳滑点开20平0/strategy_results_final.csv', ['id', 'stress']),
             ('controls_v30/strategy_final.csv', V30/'strategy_final.csv', ['id', 'stress'])]
    control_rows = 0
    for current, old, keys in pairs:
        a, b = pd.read_csv(OUT/current), pd.read_csv(old)
        columns = ['trades', 'net_cny', 'mtm_drawdown', 'unresolved_positions']
        pd.testing.assert_frame_equal(a.set_index(keys)[columns].sort_index(), b.set_index(keys)[columns].sort_index(), check_dtype=False)
        control_rows += len(a)
    holding = pd.read_csv(OUT/'holding/holding_strategy_final.csv')
    original_holding = pd.read_csv(V30/'holding_strategy_final.csv')
    pd.testing.assert_frame_equal(holding[['tag', 'trades', 'net_cny', 'model_exits']],
                                  original_holding[['tag', 'trades', 'net_cny', 'model_exits']], check_dtype=False)
    report = dict(passed=True, behavioral_tests=12, independent_label_side_checks=label_checks,
                  model_packages=len(checkpoints), checked_model_files=sum(len(c['files']) for c in checkpoints),
                  independent_strategy_replays=strategy_replays, factor_exit_independent_replays=factor_replays,
                  independent_trade_records=checked_trades,
                  cash_ledger_files=ledger_files, exact_control_rows=control_rows,
                  holding_fit_reproduction=True, selection_hash_unchanged=True,
                  model_and_selection_code_unchanged_after_selection=True,
                  factor_exit_cash_comparison_corrected=True,
                  correction_replays=correction['affected_replays'],
                  protected_manifest_files=len(plan['protected_manifests']), independent_unseen=False,
                  limitation='Independent full event replay covers early-selected final strategies with three stresses, plus all factor-exit base recipes. Other comparisons receive cash-ledger checks.')
    reproduced = prediction_reproduction(meta, factors)
    meta_fits = len(list((OUT/'models').glob('stack_ridge_*.joblib')))
    report.update(prediction_reproduced_packages=len(reproduced), meta_fit_packages=meta_fits,
                  completed_estimator_fit_calls=sum(r['estimator_fit_calls'] for r in reproduced)+3+meta_fits,
                  max_prediction_reproduction_error=max(r['max_abs_error'] for r in reproduced))
    dump(OUT/'audit.json', report)
    print(report, flush=True)


if __name__ == '__main__':
    main()
