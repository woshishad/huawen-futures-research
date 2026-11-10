"""Independent prediction, temporal-split and quote-replay verification."""
from common26 import *
from evaluate26 import forecast, stress_settings
from audit20 import independent_replay
from audit21 import independently_measure
from market import book_arrays


def main():
    plan = freeze()
    b, lab, ready = load_context()
    selection = read(OUT/'model_selection.json')
    early = pd.read_csv(OUT/'early_scores.csv')
    found = winners(ranking(early))
    assert all(found[k] == selection['roles'][k] for k in found)
    assert selection['early_scores_hash'] == digest(OUT/'early_scores.csv')
    counts = dict(models=0, prediction_points=0, scalar_labels=0, signal_values=0,
                  strategy_replays=0, trade_records=0)
    independent_metrics = []
    data_quality = dict(rows=len(b.data), features=len(FEATURES)+2, unique=bool(b.data.ts_ns.is_unique),
        increasing=bool(b.data.ts_ns.is_monotonic_increasing), complete_history=int(ready.sum()),
        resolved_labels=int(lab.resolved.sum()), source_quality=str(WORKSPACE/'04_实验结果/v12/基础质量复核.json'))
    assert data_quality['unique'] and data_quality['increasing']
    assert np.isfinite(b.values).all()
    for p in sorted((OUT/'checkpoints').glob('*.json')):
        record = read(p)
        assert record['plan_hash'] == digest(OUT/'plan.json')
        for name, h in record['files'].items():
            assert digest(OUT/name) == h, name
        bundle = joblib.load(OUT/'models'/f"{record['config']}_{record['phase']}.joblib")
        rows, test, boundary = split_rows(b, lab, ready, record['phase'])
        np.testing.assert_array_equal(bundle['training_rows'], rows)
        assert bundle['last_label_ns'] < boundary and bundle['last_decision_ns']+10_000_000_000 < boundary
        assert b.data.trade_date.iloc[rows].isin(FOLDS[record['phase']][0]).all()
        assert bundle['features'] == FEATURES+['past_range8', 'past_rv8']
        assert not set(bundle['features']) & {'direction','range8','resolved','delta8','last_label_ns'}
        for n in record['counts']:
            mid = model_id(record['config'], n)
            scores = pd.read_parquet(OUT/'predictions'/f"{mid}_{record['phase']}.parquet")
            np.testing.assert_array_equal(scores.ts_ns, b.times[test])
            ix = np.unique(np.linspace(0, len(test)-1, 73).astype(int))
            probabilities = bundle['model'].predict_proba(feature_matrix(b, lab, test[ix]), ntree_end=n, thread_count=4)
            np.testing.assert_allclose(probabilities, scores[PROB].iloc[ix], atol=1e-12)
            np.testing.assert_allclose(scores[PROB].sum(axis=1), 1., atol=1e-12)
            assert scores[PROB].ge(0).all().all()
            counts['prediction_points'] += len(ix)
            aligned = lab.iloc[test]
            keep = eligible(scores).to_numpy() & aligned.resolved.to_numpy(bool)
            y = aligned.direction.to_numpy(int)[keep]
            pp = scores[PROB].to_numpy()[keep]
            acc = float((pp.argmax(1)==y).mean())
            loss = float(-np.log(np.clip(pp[np.arange(len(y)),y],1e-15,1)).mean())
            if record['phase'] in EARLY:
                target = early[(early.config==record['config']) & (early.phase==record['phase']) & (early.rounds==n)].iloc[0]
            else:
                saved = pd.read_csv(OUT/'direction_scores.csv')
                target = saved[saved.model.eq(mid)&saved.scope.eq('final')].iloc[0]
            np.testing.assert_allclose([target.accuracy,target.logloss],[acc,loss],atol=1e-12)
            independent_metrics.append(dict(model=mid,phase=record['phase'],accuracy=acc,logloss=loss))
            if record['config']=='base' and n==250:
                old = pd.read_parquet(PRIOR/'predictions'/f"direction_{record['phase']}.parquet")
                np.testing.assert_array_equal(scores.ts_ns,old.ts_ns)
                np.testing.assert_allclose(scores[PROB],old[PROB],atol=1e-8)
        counts['models'] += 1
    books = joblib.load(ROOT/OLD['books_path'])
    for sid, group in b.data.groupby('session_id',sort=False):
        times,bid,ask,_,_ = book_arrays(books[sid])
        ix = group.index[np.unique(np.linspace(0,len(group)-1,13).astype(int))]
        for row in ix:
            measured = independently_measure(times,bid,ask,int(b.times[row]))
            for key,value in measured.items():
                np.testing.assert_allclose(lab[key].iloc[row],value,atol=1e-10)
            counts['scalar_labels'] += 1
    for path in sorted((OUT/'signals').glob('*.parquet')):
        saved = pd.read_parquet(path)
        phase = 'final' if path.stem.endswith('_final') else EARLY[-1]
        mid = next(r['id'] for r in selection['roles'].values() if path.stem.startswith(r['id']+'_'))
        variant = path.stem[len(mid)+1:-len(phase)-1]
        source = pd.read_parquet(SIGNALS/'signals'/f'stack_rules_positive_{phase}.parquet')
        f = forecast(mid,phase).set_index('ts_ns').loc[source.ts_ns]
        long = source.pred_long.to_numpy() >= source.pred_short.to_numpy()
        for side,col,preferred in [('long','p_up',long),('short','p_down',~long)]:
            allow = preferred & (f[col].to_numpy()>.5)
            if variant != 'direction':
                field = 'past_range8' if variant=='past_amplitude' else 'predicted_range8'
                cost = np.array([sum(FEES.round_trip(d,d))/TICK_VALUE for d in source.trade_date])+2*EX.slip_ticks+source.spread.to_numpy()+1
                allow &= f[field].to_numpy() >= cost
            expected = np.where(allow, source[f'pred_{side}'], -1.)
            np.testing.assert_array_equal(saved[f'pred_{side}'],expected)
            counts['signal_values'] += len(saved)
    records = pd.concat([pd.read_csv(OUT/f'{name}.csv') for name in ('early_strategy','strategy_results','stress_results')],ignore_index=True)
    for r in records.itertuples(index=False):
        scores = pd.read_parquet(OUT/'signals'/f'{r.model}_{r.variant}_{r.phase}.parquet')
        ex,fee = stress_settings(r.stress)
        actual,audit = independent_replay(scores,books,POLICIES['hold60'],ex=ex,extra_fee=fee)
        expected = pd.read_csv(OUT/'trades'/f'{r.tag}.csv')
        assert len(actual)==len(expected)==r.trades
        if len(actual):
            pd.testing.assert_frame_equal(actual,expected[actual.columns],check_dtype=False,atol=1e-7,rtol=1e-12)
            np.testing.assert_allclose(expected.gross_cny-expected.fee_cny,expected.net_cny)
            for price in ('entry_price','exit_price'):
                np.testing.assert_allclose(expected[price]/TICK,np.rint(expected[price]/TICK),atol=1e-8)
        assert audit==read(OUT/'trades'/f'{r.tag}.json')
        np.testing.assert_allclose(expected.net_cny.sum(),r.net_cny,atol=1e-8)
        counts['strategy_replays'] += 1
        counts['trade_records'] += len(expected)
    for name,h in {**plan['inputs'],**plan['protected']}.items():
        assert digest(WORKSPACE/name)==h,name
    csv(OUT/'audit_metrics.csv',pd.DataFrame(independent_metrics))
    dump(OUT/'data_quality.json',data_quality)
    dump(OUT/'audit.json',dict(passed=True,**counts,protected_files=len(plan['protected']),independent_unseen=False))
    print(read(OUT/'audit.json'),flush=True)


if __name__=='__main__':
    main()
