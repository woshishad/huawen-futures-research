"""Refit only the routed current-model heads, with no June22 fitting/calibration."""
from common48 import *
import models43 as m43, models44 as m44
from scipy.special import softmax
from sklearn.metrics import log_loss

def anchors(meta,phase):
    a=meta[meta.trade_date.eq(phase)].copy();a['bucket']=a.ts_ns//(2*NS)
    return a.drop_duplicates(['session_id','bucket']).index.to_numpy()

def core(task,family,j,meta,y,z,x,fit,test):
    path=OUT/'models'/f'{task}.joblib';pp=OUT/'predictions'/f'{task}.parquet'
    if path.exists() and pp.exists():return
    start=time.monotonic();good=fit[y.valid.iloc[fit].to_numpy()]
    assert set(meta.trade_date.iloc[good])==set(TRAIN)
    cls,reg=m43.estimators(family);target=y.iloc[good]
    if task=='direction':model=cls;mean=0.;scale=1.;yy=target.direction.to_numpy(int)
    else:
        model=reg;mean=float(target[task].mean());scale=max(float(target[task].std(ddof=0)),.05);yy=(target[task].to_numpy()-mean)/scale
    model.fit(np.asarray(x[good],np.float32),yy)
    raws=[];truths=[];calrows=[];sources=[]
    for phase in OOF:
        b=joblib.load(V43/'models'/f'{family}_{phase}.joblib');rr=anchors(meta,phase);rr=rr[y.valid.iloc[rr].to_numpy()]
        past=np.r_[b['fit'],b['cal']]
        assert meta.ts_ns.iloc[past].max()<meta.ts_ns.iloc[rr].min()
        assert set(meta.trade_date.iloc[past]).issubset(set(TRAIN))
        xx=m43.transform(b,x[rr]);raw=m43.aligned_probability(b['classifiers'][0],xx) if task=='direction' else b['regressors'][j].predict(xx)*b['yscale'][j]+b['ymean'][j]
        raws.append(raw);truths.append(y[task].iloc[rr].to_numpy());calrows.extend(rr.tolist())
        sources.append(dict(phase=phase,source_fit_dates=sorted(meta.trade_date.iloc[b['fit']].unique()),source_cal_dates=sorted(meta.trade_date.iloc[b['cal']].unique())))
    raw=np.concatenate(raws);truth=np.concatenate(truths)
    temperature=1.;bias=0.
    if task=='direction':
        temperature=min((log_loss(truth,softmax(np.log(np.maximum(raw,1e-8))/t,axis=1),labels=[0,1,2]),t) for t in [.5,.75,1,1.5,2,3,5])[1]
    else:bias=float(np.mean(truth-raw))
    bundle=dict(task=task,family=family,model=model,mean=mean,scale=scale,temperature=temperature,bias=bias,fit=good,
                cal=np.array(calrows,int),fit_dates=sorted(meta.trade_date.iloc[good].unique()),cal_dates=OOF,source_dates=sources)
    joblib.dump(bundle,path,compress=1)
    # Predictions only. Test labels are not scored or used in this module.
    pieces=[]
    for k in range(0,len(test),6000):
        xx=np.asarray(x[test[k:k+6000]],np.float32)
        a=m43.aligned_probability(model,xx) if task=='direction' else model.predict(xx)*scale+mean+bias
        if task=='direction':a=softmax(np.log(np.maximum(a,1e-8))/temperature,axis=1)
        elif task!='return10_bps':a=np.maximum(a,0)
        pieces.append(a)
    f=meta.iloc[test].copy();f['label_row']=test
    f[['p_down','p_flat','p_up'] if task=='direction' else task]=np.concatenate(pieces)
    f.to_parquet(pp,index=False)
    dump(OUT/'checkpoints'/f'{task}.json',dict(fit_rows=len(good),fit_dates=bundle['fit_dates'],cal_dates=OOF,seconds=time.monotonic()-start,
        temperature=temperature,bias=bias,files={str(p):digest(p) for p in [path,pp]}))
    print('FIT',task,'rows',len(good),'seconds',round(time.monotonic()-start,1),flush=True)

def opportunity(meta,y,z,x,fit,test):
    path=OUT/'models/opportunity.joblib';pp=OUT/'predictions/opportunity.parquet'
    if path.exists() and pp.exists():return
    start=time.monotonic();cfg=m44.config('L1','xgboost');xx=[];targets=[];a=np.asarray(x[fit],np.float32)
    for side,sign in [('short',-1),('long',1)]:
        for h in HORIZONS:
            yy=z[f'path_{side}_{h}'].iloc[fit].to_numpy();good=np.isfinite(yy)
            xx.append(m44.augmented(a[good],h,sign));targets.append(yy[good].astype(int))
    model=m44.estimator('xgboost');model.fit(np.vstack(xx),np.concatenate(targets));del xx,targets
    b=dict(config=cfg,clf=model,reg=None,scaler=None,columns=np.arange(2060),selected=np.arange(515),fit=fit,test=test,temperature=1.,bias=0.,fit_dates=TRAIN,cal_dates=OOF)
    raws={};calrows=[];sources=[]
    for phase in OOF:
        oldb=joblib.load(V44/'models'/f'L1_xgboost_515_{phase}.joblib');rr=anchors(meta,phase)
        # Both fitting and the saved temperature calibration precede the OOF date.
        prior=np.concatenate([np.asarray(oldb[k],int) for k in ['fit','prob','policy'] if k in oldb])
        assert meta.ts_ns.iloc[prior].max()<meta.ts_ns.iloc[rr].min()
        assert set(meta.trade_date.iloc[prior]).issubset(set(TRAIN))
        r=m44.raw_heads(oldb,x,rr);calrows.extend(rr.tolist())
        sources.append(dict(phase=phase,prior_dates=sorted(meta.trade_date.iloc[prior].unique())))
        for key,val in r.items():raws.setdefault(key,[]).append(val)
    raw={k:np.concatenate(v) for k,v in raws.items()};rr=np.array(calrows,int);choices=[]
    for temp in [.75,1.,1.5,2.]:
        losses=[]
        for side in ['short','long']:
            for h in HORIZONS:
                yy=z[f'path_{side}_{h}'].iloc[rr].to_numpy();g=np.isfinite(yy)
                p=softmax(np.log(np.maximum(raw[f'class_{side}_{h}'][g],1e-8))/temp,axis=1)
                losses.append(log_loss(yy[g].astype(int),p,labels=[0,1,2,3]))
        choices.append((float(np.mean(losses)),temp))
    b['temperature']=min(choices)[1];b['cal']=rr;b['source_dates']=sources;joblib.dump(b,path,compress=1)
    heads=m44.calibrated_heads(m44.raw_heads(b,x,test),b);f=meta.iloc[test].copy();f['label_row']=test
    for k,v in heads.items():f[k]=v
    for side in ['short','long']:f['p_cost_'+side]=f[[f'path_{side}_{h}_1.5' for h in HORIZONS]].mean(axis=1)
    f.to_parquet(pp,index=False)
    dump(OUT/'checkpoints/opportunity.json',dict(fit_rows=len(fit),fit_dates=TRAIN,cal_dates=OOF,temperature=b['temperature'],seconds=time.monotonic()-start,
        files={str(p):digest(p) for p in [path,pp]}))
    print('FIT opportunity seconds',round(time.monotonic()-start,1),flush=True)

def main():
    freeze();meta,y,z,x=load();fit,test=indices(meta,y,z)
    for task,family,j in [('direction','catboost',0),('return10_bps','xgboost',0),('max_up10_bps','xgboost',1),('max_down10_bps','xgboost',2),('rv10_bps','lightgbm',3)]:
        core(task,family,j,meta,y,z,x,fit,test)
    opportunity(meta,y,z,x,fit,test)
    f=pd.read_parquet(OUT/'predictions/opportunity.parquet')
    for task in ['direction',*REG_TARGETS]:
        g=pd.read_parquet(OUT/'predictions'/f'{task}.parquet');np.testing.assert_array_equal(f.ts_ns,g.ts_ns)
        cols=['p_down','p_flat','p_up'] if task=='direction' else [task];f[cols]=g[cols].to_numpy()
    f.to_parquet(OUT/'predictions/current_four_day_final.parquet',index=False)
    dump(OUT/'training_complete.json',dict(bundles=6,fit_dates=TRAIN,test_dates=TEST,rows=len(f),new_five_day_models_loaded=False))
    print('TRAINING_COMPLETE',len(f),flush=True)

if __name__=='__main__':main()
