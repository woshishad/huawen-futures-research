"""Recompute every search score and replay final trading independently."""
from common27 import *
from evaluate26 import stress_settings
from audit20 import independent_replay
from audit21 import independently_measure
from market import book_arrays


def main():
    plan=freeze();b,lab,ready=load_context()
    selected=read(OUT/'model_selection.json')
    early=pd.read_csv(OUT/'early_scores.csv')
    assert winners(rank_early(early))==selected['roles']
    assert digest(OUT/'early_scores.csv')==selected['early_scores_hash']
    assert b.data.ts_ns.is_unique and b.data.ts_ns.is_monotonic_increasing and np.isfinite(b.values).all()
    splits={phase:split_rows(b,lab,ready,phase) for phase in [*EARLY,'final']}
    matrix={phase:feature_matrix(b,lab,splits[phase][1]) for phase in splits}
    model_count,metric_count,prediction_count=0,0,0
    for path in sorted((OUT/'checkpoints').glob('*.json')):
        r=read(path);stem=f"{r['config']}_{r['phase']}"
        for name,h in r['files'].items():assert digest(OUT/name)==h,name
        assert r['plan_hash']==digest(OUT/'plan.json')
        bundle=joblib.load(OUT/'models'/f'{stem}.joblib')
        train,test,boundary=splits[r['phase']]
        np.testing.assert_array_equal(train,bundle['training_rows'])
        assert bundle['last_label_ns']<boundary and bundle['last_decision_ns']+10_000_000_000<boundary
        assert b.data.trade_date.iloc[train].isin(FOLDS[r['phase']][0]).all()
        assert bundle['features']==FEATURES+['past_range8','past_rv8']
        assert 500<=bundle['model'].tree_count_<=1000
        template=b.data.iloc[test][META]
        valid=eligible(template).to_numpy()&lab.resolved.iloc[test].to_numpy(bool)
        truth=lab.direction.iloc[test].to_numpy(int)[valid]
        for n in r['counts']:
            p=bundle['model'].predict_proba(matrix[r['phase']],ntree_end=n,thread_count=6)
            assert np.isfinite(p).all() and (p>=0).all()
            np.testing.assert_allclose(p.sum(axis=1),1.,atol=1e-12)
            acc=float((p[valid].argmax(1)==truth).mean())
            loss=float(-np.log(p[valid][np.arange(len(truth)),truth]).mean())
            if r['phase'] in EARLY:
                target=early[early.config.eq(r['config'])&early.phase.eq(r['phase'])&early.rounds.eq(n)].iloc[0]
                np.testing.assert_allclose([acc,loss],[target.accuracy,target.logloss],atol=1e-12)
                metric_count+=1
            else:
                saved=pd.read_parquet(OUT/'predictions'/f"{model_id(r['config'],n)}_final.parquet")
                np.testing.assert_array_equal(saved.ts_ns,b.times[test])
                np.testing.assert_allclose(saved[PROB],p,atol=1e-12)
                prediction_count+=len(saved)
            if r['config']=='d6_lr020' and n in [500,1000] and r['phase'] in EARLY:
                old=pd.read_parquet(V26/'predictions'/f'depth6_n{n}_{r["phase"]}.parquet')
                np.testing.assert_allclose(old[PROB],p,atol=1e-10)
        model_count+=1
        print('MODEL_VERIFIED',stem,flush=True)
    books=joblib.load(ROOT/OLD['books_path']);target_count=0
    for sid,g in b.data.groupby('session_id',sort=False):
        times,bid,ask,_,_=book_arrays(books[sid])
        for row in g.index[np.unique(np.linspace(0,len(g)-1,9).astype(int))]:
            actual=independently_measure(times,bid,ask,int(b.times[row]))
            for key,value in actual.items():np.testing.assert_allclose(lab[key].iloc[row],value,atol=1e-10)
            target_count+=1
    ids=sorted(set(CONTROLS)|{r['id'] for r in selected['roles'].values()})
    gate_count=0
    for phase in [EARLY[-1],'final']:
        source=pd.read_parquet(V20/'signals'/f'stack_rules_positive_{phase}.parquet')
        pref=source.pred_long.to_numpy()>=source.pred_short.to_numpy()
        for mid in ids:
            f=forecast(mid,phase).set_index('ts_ns').loc[source.ts_ns]
            for variant in VARIANTS:
                saved=pd.read_parquet(OUT/'signals'/f'{mid}_{variant}_{phase}.parquet')
                for side,prob,preferred in [('long','p_up',pref),('short','p_down',~pref)]:
                    allow=preferred&(f[prob].to_numpy()>.5)
                    if variant!='direction':
                        field='past_range8' if variant=='past_amplitude' else 'predicted_range8'
                        required=source.spread.to_numpy()+2*EX.slip_ticks+np.array([sum(FEES.round_trip(d,d))/TICK_VALUE for d in source.trade_date])+1
                        allow&=f[field].to_numpy()>=required
                    np.testing.assert_array_equal(saved[f'pred_{side}'],np.where(allow,source[f'pred_{side}'],-1.))
                    gate_count+=len(saved)
    records=pd.concat([pd.read_csv(OUT/f'strategy_results_{p}.csv') for p in [EARLY[-1],'final']],ignore_index=True)
    trade_count=0
    for r in records.itertuples(index=False):
        scores=pd.read_parquet(OUT/'signals'/f'{r.model}_{r.variant}_{r.phase}.parquet')
        ex,fee=stress_settings(r.stress)
        actual,audit=independent_replay(scores,books,POLICIES['hold60'],ex=ex,extra_fee=fee)
        saved=pd.read_csv(OUT/'trades'/f'{r.tag}.csv')
        assert len(actual)==len(saved)==r.trades
        if len(actual):
            pd.testing.assert_frame_equal(actual,saved[actual.columns],check_dtype=False,atol=1e-7,rtol=1e-12)
            np.testing.assert_allclose(saved.gross_cny-saved.fee_cny,saved.net_cny)
            for col in ['entry_price','exit_price']:
                np.testing.assert_allclose(saved[col]/TICK,np.rint(saved[col]/TICK),atol=1e-8)
        assert audit==read(OUT/'trades'/f'{r.tag}.json')
        np.testing.assert_allclose(saved.net_cny.sum(),r.net_cny,atol=1e-8)
        trade_count+=len(saved)
    for name,h in {**plan['inputs'],**plan['protected']}.items():assert digest(WORKSPACE/name)==h,name
    dump(OUT/'audit.json',dict(passed=True,models=model_count,search_metrics_recomputed=metric_count,
        final_probability_rows=prediction_count,scalar_labels=target_count,signal_values=gate_count,
        strategy_replays=len(records),trade_records=trade_count,protected_files=len(plan['protected']),independent_unseen=False))
    print(read(OUT/'audit.json'),flush=True)


if __name__=='__main__':main()
