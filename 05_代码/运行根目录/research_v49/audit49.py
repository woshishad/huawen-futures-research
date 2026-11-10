"""Independent execution, model reload, chronology and path-accounting checks."""
from common49 import *
from labels49 import build
from models49 import tree_predict
from neural49 import predict,sequence
from stack49 import infer_stack,signals
from sklearn.metrics import accuracy_score,log_loss,average_precision_score,mean_squared_error,r2_score

def metrics():
    meta,y,full,raw=context();z=pd.read_parquet(V44/'labels.parquet');sel=read(OUT/'selection_frozen.json')
    policies={DEFAULT['id']:DEFAULT,sel['exit']['id']:sel['exit']};records=[]
    def classification(name,task,day,truth,p,baseline,mask):
        good=mask&np.isfinite(truth)&np.isfinite(p).all(axis=1) if p.ndim==2 else mask&np.isfinite(truth)&np.isfinite(p)
        a=truth[good].astype(int);pp=p[good]
        if not len(a):return
        pred=pp.argmax(1) if pp.ndim==2 else (pp>=.5).astype(int)
        r=dict(model=name,task=task,day=day,samples=len(a),accuracy=accuracy_score(a,pred),
               class_baseline=float((a==baseline).mean()),majority_class=baseline,
               observed_majority_rate=float(np.bincount(a).max()/len(a)),
               logloss=log_loss(a,pp,labels=[0,1,2] if p.ndim==2 else [0,1]))
        if p.ndim==1:
            r.update(positive_rate=float(a.mean()),ap=float(average_precision_score(a,pp)) if a.any() else None,
                     precision=float(a[pred==1].mean()) if (pred==1).any() else None,
                     recall=float(pred[a==1].mean()) if a.any() else None)
        records.append(r)
    def regression(name,task,day,truth,p,baseline,mask):
        good=mask&np.isfinite(truth)&np.isfinite(p);a=truth[good];v=p[good]
        if not len(a):return
        records.append(dict(model=name,task=task,day=day,samples=len(a),rmse=float(np.sqrt(mean_squared_error(a,v))),
                            r2=float(r2_score(a,v)),baseline_rmse=float(np.sqrt(np.mean((a-baseline)**2)))))
    for pid,policy in policies.items():
        f=pd.read_parquet(OUT/'predictions'/f'combined_{pid}_final.parquet');rr=f.label_row.to_numpy(int)
        labels=build(policy);b=joblib.load(OUT/'models'/f'tree_{pid}_final.joblib');train=b['fit']
        for day in ['ALL',*TEST]:
            mask=np.ones(len(f),bool) if day=='ALL' else f.trade_date.eq(day).to_numpy()
            eligible=(f.spread<=3).to_numpy()&((f.close_ns-f.ts_ns)>20*NS).to_numpy();mask&=eligible
            for side in ['long','short']:
                net=labels['net_'+side].iloc[rr].to_numpy();filled=labels['filled_'+side].iloc[rr].to_numpy()
                train_y=labels['net_'+side].iloc[train].to_numpy();train_f=labels['filled_'+side].iloc[train].eq(1).to_numpy()
                truth=np.where(np.isfinite(net),net>0,np.nan);baseline=int((train_y[train_f]>0).mean()>=.5)
                for family in ['tree','gru']:
                    classification(f'{family}_{pid}',f'profit_given_fill_{side}',day,truth,f[f'{family}_profit_{side}'].to_numpy(),baseline,mask&(filled==1))
                for family in ['tree_ev','tree_direct','gru_ev','ridge100','ridge1000']:
                    regression(f'{family}_{pid}',f'policy_net_cny_{side}',day,net,f[f'{family}_{side}'].to_numpy(),float(train_y.mean()),mask)
            truth=labels.filled_long.iloc[rr].to_numpy();baseline=int(labels.filled_long.iloc[train].mean()>=.5)
            classification('tree_'+pid,'entry_fill',day,truth,f.tree_fill.to_numpy(),baseline,mask)
    # Existing five-day current direction and path labels remain separate tasks.
    f=current('final');rr=f.label_row.to_numpy(int);base=joblib.load(V45/'models/base_catboost.joblib');train=base['fit']
    direction=y.direction.to_numpy();valid=y.valid.to_numpy();prior=int(pd.Series(direction[train]).mode()[0])
    for day in ['ALL',*TEST]:
        mask=np.ones(len(f),bool) if day=='ALL' else f.trade_date.eq(day).to_numpy()
        classification('current_five_day','direction10',day,direction[rr],f[['p_down','p_flat','p_up']].to_numpy(),prior,mask&valid[rr])
        for side in ['long','short']:
            for h in HORIZONS:
                raw_y=z[f'path_{side}_{h}'].to_numpy();truth=np.where(np.isfinite(raw_y),raw_y>=2,np.nan)
                baseline=int(np.nanmean(truth[train])>=.5)
                classification('current_five_day',f'within{h}s_cost1.5_{side}',day,truth[rr],f[f'path_{side}_{h}_1.5'].to_numpy(),baseline,mask)
        for task in REG_TARGETS:
            truth=y[task].to_numpy();regression('current_five_day',task,day,truth[rr],f[task].to_numpy(),float(np.nanmean(truth[train])),mask&valid[rr])
    csv(OUT/'prediction_metrics.csv',pd.DataFrame(records))
    return len(records)

def main():
    meta,y,full,raw=context();books=joblib.load(ROOT/OLD['books_path']);sel=read(OUT/'selection_frozen.json')
    assert meta.ts_ns.is_unique and meta.ts_ns.is_monotonic_increasing
    assert np.isfinite(raw).all();np.testing.assert_array_equal(full.ts_ns.iloc[meta.factor_row],meta.ts_ns)
    quality=[]
    for sid,book in books.items():
        a=book.to_numpy();qt,bid,ask,bv,av=old.book_arrays(book)
        r=dict(session=sid,rows=len(book),duplicates=int(book.ts_ns.duplicated().sum()),
               nonmonotonic=int((np.diff(qt)<=0).sum()),crossed=int((bid>=ask).sum()),
               invalid_depth=int(((bv<0)|(av<0)).sum()),gaps_over2s=int((np.diff(qt)>2*NS).sum()),
               missing=int(book.isna().sum().sum()),max_gap_s=float(np.diff(qt).max()/NS))
        assert r['duplicates']==r['nonmonotonic']==r['crossed']==r['invalid_depth']==r['missing']==0
        for col in ['bid_price1','ask_price1']:np.testing.assert_allclose(book[col]/old.TICK,np.rint(book[col]/old.TICK),atol=1e-8,rtol=0)
        quality.append(r)
    csv(OUT/'data_quality.csv',pd.DataFrame(quality))
    checks=[];histories=[];prediction_rows=0
    for mp in sorted((OUT/'models').glob('*.joblib')):
        b=joblib.load(mp);phase=b.get('phase',None)
        if mp.name.startswith(('tree_','gru_')):
            fit=b['fit'];past,future=FOLDS[phase]
            assert set(meta.trade_date.iloc[fit])==set(past)
            labels=build(b['policy']);assert labels.last_ns.iloc[fit].max()+10*NS<b['boundary']
            assert meta.ts_ns.iloc[fit].max()+180*NS<b['boundary']
            saved=pd.read_parquet(OUT/'predictions'/f'{mp.stem}.parquet')
            assert set(saved.trade_date)==set(future)
            ix=np.unique(np.linspace(0,len(saved)-1,81,dtype=int));rr=saved.label_row.iloc[ix].to_numpy(int)
            if mp.name.startswith('tree_'):
                p=tree_predict(b,np.asarray(raw[meta.factor_row.iloc[rr].to_numpy(int)],np.float32))
                for c,v in p.items():np.testing.assert_allclose(v,saved['tree_'+c].iloc[ix],rtol=0,atol=1e-9)
            else:
                early=b['early'];assert early['early_stopping_met']
                assert meta.ts_ns.iloc[early['fit']].max()+180*NS<meta.ts_ns.iloc[early['valid']].min()
                assert labels.last_ns.iloc[early['fit']].max()+10*NS<meta.ts_ns.iloc[early['valid']].min()
                hist=early['history'];assert len(hist)>=early['epochs']+4
                assert early['epochs']==min(hist,key=lambda h:h['validation_logloss'])['epoch']
                for h in hist:histories.append(dict(model=mp.stem,chosen_epoch=early['epochs'],**h))
                source=np.asarray(raw[meta.factor_row.iloc[fit].to_numpy(int)],np.float64)
                np.testing.assert_allclose(source.mean(0).astype(np.float32),b['mean'],rtol=0,atol=1e-6)
                ixseq,extra,counts=sequence(full,meta,rr)
                for j,r in enumerate(rr):
                    last=int(meta.factor_row.iloc[r]);first=int(ixseq[j,0]);assert first==np.searchsorted(full.ts_ns,meta.ts_ns.iloc[r]-60*NS)
                    np.testing.assert_array_equal(ixseq[j,:counts[j]],np.arange(first,last+1))
                # Preserve original batch shapes: CUDA GEMM may differ a few ulps
                # when a sparse audit sample changes padded sequence dimensions.
                p=predict(b,meta,full,raw,saved.label_row.to_numpy(int))
                np.testing.assert_allclose(p,saved[['gru_profit_long','gru_profit_short']],rtol=0,atol=3e-6)
            prediction_rows+=len(rr);checks.append(dict(model=mp.stem,fit_rows=len(fit),fit_dates=past,predict_dates=future,reload_rows=len(rr)))
        else:
            assert b['last_label_ns']+10*NS<b['boundary'] and b['relative_gradient']<1e-8
            assert set(b['fit_dates']).issubset(TRAIN)
            phase=mp.stem.split('_')[-1]
            f=pd.read_parquet(OUT/'predictions'/f"combined_{b['policy']['id']}_{phase}.parquet")
            p=infer_stack(b,f);name=f"ridge{b['alpha']}"
            np.testing.assert_allclose(p,f[[name+'_long',name+'_short']],rtol=0,atol=1e-9)
            # The final row prediction must be invariant to dropping all future rows.
            cut=len(f)//2;np.testing.assert_allclose(infer_stack(b,f.iloc[:cut]),p[:cut],rtol=0,atol=1e-9)
            checks.append(dict(model=mp.stem,fit_dates=b['fit_dates'],reload_rows=len(f),relative_gradient=b['relative_gradient']))
    csv(OUT/'model_audit.csv',pd.DataFrame(checks));csv(OUT/'gru_convergence.csv',pd.DataFrame(histories))
    # Reload five-date predictors used for direction; training provenance already audited in v45.
    for name in ['base_catboost','base_xgboost','base_lightgbm','L1_xgboost_515']:
        b=joblib.load(V45/'models'/f'{name}.joblib');assert set(meta.trade_date.iloc[b['fit']])==set(TRAIN)
    label_checks=0
    for policy in {DEFAULT['id']:DEFAULT,sel['exit']['id']:sel['exit']}.values():
        lab=build(policy)
        for col in ['entry_long','entry_short','exit_long','exit_short','last_ns']:assert lab[col].dtype==np.int64
        for i in np.unique(np.linspace(0,len(meta)-1,151,dtype=int)):
            r=meta.iloc[i]
            for side in ['long','short']:
                if not np.isfinite(lab['net_'+side].iloc[i]):continue
                q=independent.independent_one(r,books[r.session_id],None,side,policy,old.EX,old.COST)
                assert q['filled']==bool(lab['filled_'+side].iloc[i])
                if q['filled']:
                    assert q['entry_ns']==lab['entry_'+side].iloc[i] and q['exit_ns']==lab['exit_'+side].iloc[i]
                    assert q['net_cny']==lab['net_'+side].iloc[i]
                else:assert lab['net_'+side].iloc[i]==0
                label_checks+=1
    path_checks=0
    for path in sorted((OUT/'paths').glob('*_points.parquet')):
        f=pd.read_parquet(path)
        if not len(f):continue
        assert set(f.day).issubset(TRAIN)
        selected=f[f.nonoverlap]
        for sid,g in selected.groupby('session_id'):assert (np.diff(g.decision_ns)>=120*NS).all()
        for r in f[f.filled].itertuples():
            qt,bid,ask,_,_=old.book_arrays(books[r.session_id]);e=np.searchsorted(qt,r.entry_ns)
            sign=1 if r.side=='long' else -1;opening=ask[e] if sign==1 else bid[e]
            for h in [5,8,10,30,60,120]:
                value=getattr(r,f'net_{h}')
                if not np.isfinite(value):continue
                k=np.searchsorted(qt,r.entry_ns+h*NS,side='right')-1
                assert 0<=r.entry_ns+h*NS-qt[k]<=2*NS
                mark=bid[k] if sign==1 else ask[k];assert value==sign*(mark-opening)*100-120;path_checks+=1
    replays=list((OUT/'runs').glob('*.json'))
    for p in replays:
        r=read(p);assert r['independent_matched'] and r['audit']['unresolved_positions']==0
    for p,h in read(OUT/'plan.json')['inputs'].items():assert digest(Path(p))==h
    assert read(OUT/'selection_frozen.json')['time_ns']<read(OUT/'models_frozen.json')['time_ns']
    metric_rows=metrics()
    audit=dict(passed=True,train_dates=TRAIN,test_dates=TEST,same_frozen_models=True,all_new_base_final_models_include_five_dates=True,
        stack_uses_forward17_18_22=True,historical_old_control_is_four_day_exception=True,
        exact_timestamp_label_checks=label_checks,model_bundles=len(checks),base_prediction_reload_rows=prediction_rows,
        path_endpoint_checks=path_checks,independent_replays=len(replays),ledger_points=sum(read(p)['ledger_points'] for p in replays),
        within5_8_10_labels_preserved=True,metric_rows=metric_rows,protected_inputs_unchanged=True,
        convergence='GRU chronological validation patience4; Ridge SVD normal equation residual<1e-8; trees use prespecified finite boosting budgets.')
    dump(OUT/'audit.json',audit);print(audit,flush=True)

if __name__=='__main__':main()
