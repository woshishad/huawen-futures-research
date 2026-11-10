"""Verify5/2 boundary, OOF provenance, serialized predictions and full ledgers."""
from common45 import *
import models43 as m43,models44 as m44
from audit44 import ledger_equity
from experiment45 import candidates,historical

def main():
    meta,y,z=load();x=np.load(V44/'features_5s.npy',mmap_mode='r');fit,test=indices(meta,y,z);checks={};models=0;rows=0
    # Future target changes cannot affect the training anchor set.
    changed_y=y.copy();changed_z=z.copy();changed_y.loc[test,['direction','opportunity_long','opportunity_short']]=0
    for c in changed_z:
        if c.startswith(('win_','path_','net_')):changed_z.loc[test,c]=0
    other,_=indices(meta,changed_y,changed_z);np.testing.assert_array_equal(fit,other)
    frozen=read(OUT/'before_validation_freeze.json')
    for p,h in frozen['files'].items():assert digest(OUT/p)==h
    all_end=np.maximum(y.last_ns,z.last_ns)
    for mp in sorted((OUT/'models').glob('*.joblib')):
        b=joblib.load(mp);assert set(meta.trade_date.iloc[b['fit']])==set(TRAIN_DATES)
        assert set(meta.trade_date.iloc[b['test']])==set(TEST_DATES)
        assert set(meta.trade_date.iloc[b['oof_rows']])==set(OOF_DATES)
        assert (meta.ts_ns.iloc[b['fit']]+180*NS<meta.ts_ns.iloc[b['test']].min()).all()
        assert (all_end.iloc[b['fit']]+10*NS<meta.ts_ns.iloc[b['test']].min()).all()
        assert mp.stat().st_mtime_ns>frozen['time_ns']
        f=pd.read_parquet(OUT/'predictions'/f'{mp.stem}_final.parquet');np.testing.assert_array_equal(f.label_row,test);np.testing.assert_array_equal(f.ts_ns,meta.ts_ns.iloc[test]);ix=np.linspace(0,len(test)-1,80,dtype=int)
        if mp.stem.startswith('base_'):
            p=m43.apply_cal(m43.raw_predict(b,x[test[ix]]),b['calibration']);np.testing.assert_allclose(p,f[PRED_COLS].to_numpy()[ix],atol=1e-6,rtol=1e-6)
        else:
            pred=m44.calibrated_heads(m44.raw_heads(b,x,test[ix]),b)
            for k,v in pred.items():np.testing.assert_allclose(v,f[k].to_numpy()[ix],atol=1e-6,rtol=1e-6)
            if b['config']['family']=='sparse':assert b['clf'].converged_ and b['clf'].history_[-1]['projected_gradient']<=1e-5
        models+=1;rows+=len(ix)
    provenance=0
    for cfg in candidates():
        f=historical(cfg);assert set(f.trade_date)==set(OOF_DATES)
        for phase,day in [('2026-06-17','2026-06-17'),('2026-06-18','2026-06-18'),('final','2026-06-22')]:
            name=cfg['family'] if cfg['stage']=='S1' else cfg['id'];source=V43 if cfg['stage']=='S1' else V44
            if cfg['stage']=='M1':names=['L1_catboost_515','L1_xgboost_515']
            else:names=[name]
            for model in names:
                b=joblib.load(source/'models'/f'{model}_{phase}.joblib');assert (meta.trade_date.iloc[b['fit']]<day).all();provenance+=1
    books=joblib.load(ROOT/OLD['books_path']);replays=0;trades=0
    for cp in sorted((OUT/'runs').glob('*.json')):
        rec=read(cp);r=rec['result'];t=pd.read_parquet(cp.with_suffix('.parquet'));d=pd.read_csv(cp.with_name(cp.stem+'_daily.csv'))
        for p,h in rec['files'].items():assert digest(OUT/p)==h
        dates=OOF_DATES if r['phase']=='internal_train' else TEST_DATES
        assert set(d.day)==set(dates)
        actual,n=ledger_equity(t,r,books,dates);np.testing.assert_allclose(actual.net,d.net_cny);np.testing.assert_allclose(actual.dd,d.mtm_drawdown);np.testing.assert_array_equal(actual.entries,d.entries)
        replays+=1;trades+=n
    checks=dict(passed=True,train_dates=TRAIN_DATES,validation_dates=TEST_DATES,all_final_models_include_all_five_dates=True,
        holdout_labels_not_used_for_selection=True,holdout_target_mutation_does_not_change_fit=True,
        serialized_models=models,prediction_rows_replayed=rows,prior_model_date_provenance_checks=provenance,
        independent_ledger_mtm_replays=replays,trade_rows_checked=trades,sparse_converged=True,
        identical_model_for_both_validation_dates=True)
    dump(OUT/'audit.json',checks);print(json.dumps(checks,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
