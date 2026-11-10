"""Independent labels, temporal masks, saved forecasts, fills and equity checks."""
from common38 import *
from execution38 import prepare,simulate
from reference38 import replay
from evaluate38 import signals,policy,terms,prediction,choose,recipes
from audit37 import ledger,equity


def random_execution():
    from test38 import session,policy as test_policy
    rng=np.random.default_rng(SEED)
    for i in range(100):
        s=session(depth=3);s['bid']=100+np.cumsum(rng.integers(-1,2,len(s['qt'])))
        s['ask']=s['bid']+rng.integers(1,4,len(s['qt']))
        s['bv']=rng.integers(0,4,len(s['qt']));s['av']=rng.integers(0,4,len(s['qt']))
        s['entry_sign']=rng.choice([-1,0,1],len(s['pt']));s['probs']=rng.dirichlet([1.,1.,1.],len(s['pt']))
        s['carry']=rng.normal(0,1,(len(s['pt']),2))
        p=test_policy(horizon=10,take=400,stop=500,manage=['price','reverse','value'][i%3],daily_limit=5+i%8,spacing=i%4)
        t,stats,_,_=simulate([s],p,cap=1+i%5);ref=replay([s],p,cap=1+i%5)
        assert stats['unresolved_positions']==ref.attrs['unresolved']==0
        assert len(t)==len(ref)
        if len(t):pd.testing.assert_frame_equal(t[ref.columns].reset_index(drop=True),ref,check_dtype=False,atol=0,rtol=0)
    return 100


def labels_audit(meta,labels,books):
    rng=np.random.default_rng(SEED);rows=rng.choice(len(meta),300,replace=False);checked=0
    cache={}
    old=pd.read_parquet(v33.OUT/'labels.parquet')
    np.testing.assert_array_equal(labels.direction,old.direction_8)
    for side in ['long','short']:np.testing.assert_allclose(labels[f'net8_{side}_bps'],old[f'return_{side}_bps'],equal_nan=True)
    for i in rows:
        r=meta.iloc[i];y=labels.iloc[i]
        if r.session_id not in cache:cache[r.session_id]=book_arrays(books[r.session_id])
        qt,bid,ask,bv,av=cache[r.session_id];t=int(r.ts_ns);mid=(bid+ask)/2
        if np.isfinite(y.range60_bps):
            path=mid[(qt>=t)&(qt<=t+60*NS)]
            np.testing.assert_allclose(y.range60_bps,(path.max()-path.min())*100/r.notional_cny*10000)
            np.testing.assert_allclose(y.rv60_bps,np.sqrt(np.square(np.diff(path)).sum())*100/r.notional_cny*10000,atol=1e-7)
            checked+=2
        a=np.flatnonzero(qt>=t+int(.1*NS));b=np.flatnonzero(qt>=t+int(8.1*NS))
        for name,quotes,sign in [('carry8_long_bps',bid,1),('carry8_short_bps',ask,-1)]:
            if np.isfinite(y[name]):
                expected=sign*(quotes[b[0]]-quotes[a[0]])*100/r.notional_cny*10000
                np.testing.assert_allclose(y[name],expected);checked+=1
    return checked


def models_audit(meta,labels,full,x):
    from trees38 import predict as tree_predict
    from neural38 import predict as neural_predict
    import torch
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True
    count=0;prediction_rows=0
    for phase in PHASES:
        fit,cal,test,boundary=split(meta,labels,phase)
        for model,config in CONFIGS.items():
            print('CHECK_MODEL',model,phase,flush=True)
            b=joblib.load(OUT/'models'/f'{model}_{phase}.joblib')
            np.testing.assert_array_equal(b['fit'],fit);np.testing.assert_array_equal(b['cal'],cal)
            assert labels.last_ns.iloc[fit].max()+10*NS<meta.ts_ns.iloc[cal[0]]
            assert labels.last_ns.iloc[cal].max()+10*NS<boundary
            assert b['plan_hash']==digest(OUT/'plan.json') and b['labels_hash']==digest(OUT/'labels.parquet')
            assert cached(model,phase)
            positions=(np.unique(np.linspace(0,len(test)-1,64).astype(int))
                       if config['kind'] in ['cat','lgb'] else np.arange(len(test)))
            r=test[positions]
            # Match the original CUDA batch shapes and TF32 mode before comparing.
            raw=tree_predict(b,np.asarray(x[meta.factor_row.iloc[r]])) if config['kind'] in ['cat','lgb'] else neural_predict(b,full,x,meta,r)
            expected=calibrated(raw,b['calibration']);pred=prediction(model,phase)
            np.testing.assert_array_equal(pred.ts_ns,meta.ts_ns.iloc[test])
            np.testing.assert_allclose(expected,pred[PROBS+TARGETS].iloc[positions],rtol=2e-5,atol=2e-5)
            assert np.isfinite(pred[PROBS+TARGETS]).all().all()
            np.testing.assert_allclose(pred[PROBS].sum(1),1.,atol=1e-6)
            count+=1;prediction_rows+=len(r)
    return count,prediction_rows


def main():
    freeze();randoms=random_execution();meta,labels,full,x=load();books=joblib.load(ROOT/OLD['books_path'])
    nlabels=labels_audit(meta,labels,books);nmodels,nrows=models_audit(meta,labels,full,x)
    early=pd.read_csv(OUT/'strategies_early.csv');final=pd.read_csv(OUT/'strategies_final.csv')
    supplemental=[pd.read_csv(OUT/f'ablations_{p}.csv') for p in ['early','final']]
    records=pd.concat([early,final,*supplemental],ignore_index=True);selection=read(OUT/'selection.json')
    chosen={r['id']:r for r in selection['recipes']+read(OUT/'ablation_plan.json')['recipes']};checked=0;curves=0;trades=0
    for r in records.itertuples(index=False):
        t=pd.read_parquet(OUT/'runs'/f'{r.tag}.parquet');cp=read(OUT/'runs'/f'{r.tag}.json')
        assert cp['trades_hash']==digest(OUT/'runs'/f'{r.tag}.parquet')
        assert cp['prediction_hash']==digest(OUT/'predictions'/f'{r.model}_{r.phase}.parquet')
        assert len(t)==r.trades and r.filled_entries==r.trades+r.unresolved_positions
        np.testing.assert_allclose(t.net_cny.sum(),r.net_cny)
        assert r.max_reserved_lots<=r.cap and r.max_daily_entries<=20
        assert r.qualified_signals==sum(getattr(r,n) for n in ['submitted_entries','capacity_blocks','stale_blocks','budget_blocks','spacing_blocks'])
        assert r.submitted_entries==sum(getattr(r,n) for n in ['filled_entries','entry_timeout','entry_spread_cancel','entry_depth_cancel'])
        cost,latency,cap=terms(r.stress);trades+=len(t)
        if r.phase=='final':
            recipe=chosen[r.id];sessions=prepare(signals(prediction(r.model,r.phase),recipe),books)
            ledger(t,sessions,cost,latency);ref=replay(sessions,policy(recipe),cap,cost,latency)
            assert len(ref)==len(t) and ref.attrs['unresolved']==r.unresolved_positions
            if len(t):pd.testing.assert_frame_equal(ref,t[ref.columns].reset_index(drop=True),check_dtype=False,rtol=0,atol=1e-8)
            curve=pd.read_parquet(OUT/'curves'/f'{r.tag}.parquet');dd=equity(t,curve,sessions,cost)
            np.testing.assert_allclose(dd,r.mtm_drawdown)
            assert (curve.long_lots+curve.short_lots+curve.pending_entries<=cap).all()
            checked+=1;curves+=1
    before=digest(OUT/'selection.json');choose(early,recipes(read(OUT/'model_selection.json')['strategy_models']))
    assert digest(OUT/'selection.json')==before
    result=dict(passed=True,random_double_engine_cases=randoms,label_comparisons=nlabels,models=nmodels,
                prediction_rows_recomputed=nrows,ledger_runs=len(records),closed_lots=trades,
                independent_final_replays=checked,independent_equity_curves=curves,
                unresolved_runs=int(records.unresolved_positions.gt(0).sum()),final_selection_unchanged=True)
    dump(OUT/'audit.json',result);print('AUDIT',result,flush=True)


if __name__=='__main__':main()
