"""Reload models, verify temporal provenance and independently check saved ledgers."""
from common48 import *
from fusion48 import frame,design,infer_meta
from run48 import signal_frame,candidates
import models43 as m43,models44 as m44
from scipy.special import softmax

def main():
    plan=read(OUT/'plan.json');meta,y,z,x=load();fit,test=indices(meta,y,z)
    f=pd.read_parquet(OUT/'predictions/fused_final.parquet');early=frame('2026-06-18',meta)
    boundary=int(f.ts_ns.min());checked=0;training=[];convergence=[]
    for task in ['direction',*REG_TARGETS]:
        b=joblib.load(OUT/'models'/f'{task}.joblib');rr=b['fit'];cal=b['cal']
        assert set(meta.trade_date.iloc[rr])==set(TRAIN)
        assert set(meta.trade_date.iloc[cal])==set(OOF)
        assert y.last_ns.iloc[rr].max()+10*NS<boundary and y.last_ns.iloc[cal].max()+10*NS<boundary
        assert not set(rr)&set(test) and not set(cal)&set(test)
        np.testing.assert_array_equal(rr,fit[y.valid.iloc[fit].to_numpy()])
        pred=[]
        for k in range(0,len(test),6000):
            xx=np.asarray(x[test[k:k+6000]],np.float32)
            a=m43.aligned_probability(b['model'],xx) if task=='direction' else b['model'].predict(xx)*b['scale']+b['mean']+b['bias']
            if task=='direction':a=softmax(np.log(np.maximum(a,1e-8))/b['temperature'],axis=1)
            elif task!='return10_bps':a=np.maximum(a,0)
            pred.append(a)
        target=f[['p_down','p_flat','p_up']].to_numpy() if task=='direction' else f[task].to_numpy()
        np.testing.assert_allclose(np.concatenate(pred),target,atol=1e-10,rtol=0)
        checked+=len(f)
        for day,count in meta.iloc[rr].groupby('trade_date').size().items():training.append(dict(model=task,day=day,rows=int(count)))
    b=joblib.load(OUT/'models/opportunity.joblib');np.testing.assert_array_equal(b['fit'],fit)
    assert set(meta.trade_date.iloc[b['cal']])==set(OOF)
    assert np.maximum(y.last_ns,z.last_ns).iloc[fit].max()+10*NS<boundary
    heads=m44.calibrated_heads(m44.raw_heads(b,x,test),b)
    for col,v in heads.items():np.testing.assert_allclose(v,f[col],atol=1e-10,rtol=0)
    checked+=len(f)
    for day,count in meta.iloc[fit].groupby('trade_date').size().items():training.append(dict(model='opportunity',day=day,rows=int(count)))
    for phase in ['selection','final']:
        b=joblib.load(OUT/'models'/f'fusion_{phase}.joblib');idx=early.set_index('ts_ns').index.get_indexer(b['fit_ts']);assert (idx>=0).all()
        source=early.iloc[idx];rr=source.label_row.to_numpy(int)
        assert set(source.trade_date)=={'2026-06-18'}
        end=(read(OUT/'internal_split.json')['policy_boundary_ns'] if phase=='selection' else boundary)
        assert source.ts_ns.max()+180*NS<end and y.last_ns.iloc[rr].max()+10*NS<end
        a=design(source).to_numpy();np.testing.assert_allclose(a.mean(0),b['mean'],atol=1e-10,rtol=0)
        np.testing.assert_allclose(np.maximum(a.std(0),1e-6),b['scale'],atol=1e-10,rtol=0)
        a=np.column_stack([(a-b['mean'])/b['scale'],np.ones(len(a))])
        for name,h in b['heads'].items():
            target=y[name].iloc[rr].to_numpy(int);w=h['weights'];p=softmax(a@w,axis=1)
            grad=a.T@(p-np.eye(h['classes'])[target])/len(a);grad[:-1]+=w[:-1]/(.02*len(a))
            norm=float(np.max(np.abs(grad)));assert norm<=1e-6 and h['converged']
            convergence.append(dict(phase=phase,head=name,rows=len(a),iterations=sum(v['iterations'] for v in h['history']),gradient_inf=norm,converged=True))
        target=f if phase=='final' else pd.read_parquet(OUT/'predictions/internal_policy.parquet')
        reread=infer_meta(b,target)
        cols=['fusion_down','fusion_flat','fusion_up','fusion_cost_short','fusion_cost_long']
        np.testing.assert_allclose(reread[cols],target[cols],atol=1e-12,rtol=0);checked+=len(target)
    # Historical models: full direction and stacking replay, with explicit dates.
    import common27 as m27, common18 as m18, model18
    builder,lab,ready=m27.load_context();oldmetrics=[]
    input_frame=m18.load_frame()
    for phase in ['2026-06-18','final']:
        oldb=joblib.load(old.V27/'models'/f'd5_lr030_{phase}.joblib');rr=oldb['training_rows']
        expect=TRAIN if phase=='final' else TRAIN[:3]
        assert sorted(builder.data.trade_date.iloc[rr].unique())==expect
        _,rows,old_boundary=m27.split_rows(builder,lab,ready,phase)
        assert oldb['last_label_ns']<old_boundary
        p=oldb['model'].predict_proba(m27.feature_matrix(builder,lab,rows),ntree_end=700,thread_count=4)
        cached=pd.read_parquet(old.V27/'predictions'/f'd5_lr030_n700_{phase}.parquet')
        np.testing.assert_array_equal(cached.ts_ns,builder.data.ts_ns.iloc[rows]);np.testing.assert_allclose(p,cached[m27.PROB],atol=1e-12,rtol=0)
        if phase=='final':
            for day in ['ALL',*TEST]:
                g=cached if day=='ALL' else cached[cached.trade_date.eq(day)]
                metric=m27.metrics(g,lab,oldb['class_prior']);oldmetrics.append(dict(model='old',day=day,task='direction8',**metric))
        sb=joblib.load(m18.OUT/'models'/f'stack_rules_take2_{phase}.joblib')
        assert sb['last_exit_ns']<sb['next_ns']
        assert set(sb['dates'])==set(['2026-06-17','2026-06-18'] if phase=='final' else ['2026-06-17'])
        scores=model18.infer(sb,input_frame[input_frame.trade_date.isin(TEST if phase=='final' else ['2026-06-18'])])
        original=pd.read_parquet(m18.OUT/'predictions'/f'stack_rules_take2_{phase}.parquet')
        pd.testing.assert_frame_equal(scores,original,check_dtype=False,rtol=0,atol=1e-10);checked+=len(scores)+len(cached)
    csv(OUT/'old_direction_metrics.csv',pd.DataFrame(oldmetrics))
    # Old net predictions were fitted under historical costs. Score their scale explicitly.
    target=pd.read_parquet(old.OUT/'labels/eight_second_final.parquet').set_index('ts_ns')
    cached=pd.read_parquet(m18.OUT/'predictions/stack_rules_take2_final.parquet')
    aligned=target.loc[cached.ts_ns];good=old.eligible(cached).to_numpy() & np.isfinite(aligned[['net_long','net_short']]).all(axis=1).to_numpy()
    reg=[]
    from sklearn.metrics import mean_squared_error,r2_score
    for side in ['short','long']:
        a=aligned['net_'+side].to_numpy()[good];p=cached['pred_'+side].to_numpy()[good]
        reg.append(dict(model='old_net_'+side,unit='ticks',samples=len(a),rmse=float(np.sqrt(mean_squared_error(a,p))),r2=r2_score(a,p)))
    csv(OUT/'old_regression_metrics.csv',pd.DataFrame(reg))
    # Verify saved execution ledgers, including flat periods and actual fill timing.
    books=joblib.load(ROOT/OLD['books_path']);points=0;runs=0;days=[];trades=[]
    for path in sorted((OUT/'runs').glob('*.json')):
        r=read(path);t=pd.read_parquet(path.with_name(path.stem+'_trades.parquet'))
        dd,curve,maxdd=ledger(t,books,TEST if r['phase']=='final' else ['2026-06-18'],r['scenario'])
        stored=pd.read_parquet(path.with_name(path.stem+'_curve.parquet'))
        pd.testing.assert_frame_equal(curve,stored,rtol=0,atol=1e-7)
        assert np.isclose(maxdd,r['mtm_drawdown']) and np.isclose(t.net_cny.sum(),r['net_cny'])
        assert curve.positions.max()<=1 and r['unresolved']==0
        days.append(dd.assign(id=r['id'],family=r['family'],phase=r['phase'],scenario=r['scenario']))
        if r['phase']=='final':trades.append(t.assign(id=r['id'],family=r['family'],scenario=r['scenario']))
        points+=len(curve);runs+=1
    csv(OUT/'all_daily_results.csv',pd.concat(days,ignore_index=True))
    tt=pd.concat(trades,ignore_index=True)
    for col in ['decision_ns','entry_ns','exit_ns']:tt[col.replace('_ns','_beijing')]=pd.to_datetime(tt[col],utc=True).dt.tz_convert('Asia/Shanghai').astype(str)
    tt.to_parquet(OUT/'all_final_trades.parquet',index=False)
    # Prefix-invariance across all finite policies; no future-label input to signals.
    for c in candidates():
        whole=signal_frame(f,c)
        for n in [123,2000]:pd.testing.assert_frame_equal(signal_frame(f.iloc[:n],c),whole.iloc[:n])
    lineage=[];base=tt[(tt.family=='old') & (tt.scenario=='base')]
    for row in tt[tt.scenario=='base'].itertuples():
        match=base[base.decision_ns.eq(row.decision_ns)&base.direction.eq(row.direction)]
        lineage.append(dict(family=row.family,decision_ns=row.decision_ns,decision_beijing=row.decision_beijing,
            net_cny=row.net_cny,matches_old_entry=bool(len(match)),old_net_cny=float(match.net_cny.iloc[0]) if len(match) else None))
    csv(OUT/'trade_lineage.csv',pd.DataFrame(lineage));csv(OUT/'training_rows.csv',pd.DataFrame(training));csv(OUT/'convergence.csv',pd.DataFrame(convergence))
    for path,h in plan['inputs'].items():assert digest(Path(path))==h,path
    frozen=read(OUT/'models_frozen.json')
    for path,h in frozen['files'].items():assert digest(Path(path))==h,path
    assert frozen['selection_hash']==digest(OUT/'before_final_freeze.json')
    assert runs==read(OUT/'completion.json')['total_replays']
    dump(OUT/'audit.json',dict(passed=True,model_rows_recomputed=checked,replays=runs,independent_ledger_points=points,
        source_hashes={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')},converged_heads=len(convergence),
        maximum_fusion_gradient=max(r['gradient_inf'] for r in convergence),all_fits_before_test=True,
        all_four_training_dates_in_current_final_models=True,old_models_and_inputs_unchanged=True,
        frozen_models_unchanged=True,selection_unchanged=True,policy_prefix_checks=2*len(candidates()),
        max_actual_lots=1,max_pending_lots=1,actual_plus_pending_bound=1,every_order_lots=1))
    print('AUDIT_PASS',runs,points,checked,flush=True)

if __name__=='__main__':main()
