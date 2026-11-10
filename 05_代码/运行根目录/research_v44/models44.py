"""Pooled horizon/side models; historical calibration and train-only factor views."""
from common44 import *
from data43 import features
from models43 import aligned_probability
from sklearn.metrics import log_loss,accuracy_score,balanced_accuracy_score,f1_score,average_precision_score,precision_score,recall_score,brier_score_loss,mean_squared_error,r2_score
from scipy.special import softmax
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore',message='X does not have valid feature names')

def matrix():
    p=OUT/'features_5s.npy'
    if not p.exists():np.save(p,features(5))
    return np.load(p,mmap_mode='r')

def config(stage,family,branch=None,count=515,interactions=False):
    branch=branch or stage
    return dict(id=f'{stage}_{family}_{count}'+('_cross' if interactions else ''),stage=stage,family=family,branch=branch,count=count,interactions=interactions)

def factor_view(x,rows,columns,interactions=False):
    a=np.asarray(x[np.asarray(rows)][:,columns],np.float32)
    if interactions:
        # Six strongest training-only factors: current level times its 5s change,
        # and signed standardized change times 5s variation. Inputs clipped.
        n=len(columns)//4;z=np.tanh(a)
        a=np.column_stack([a,*[z[:,j]*z[:,3*n+j] for j in range(6)],*[z[:,n+j]*z[:,2*n+j] for j in range(6)]])
    return a

def select_columns(x,fit,z,branch,count):
    if count==515:return np.arange(2060),np.arange(515),None
    good=np.isfinite(z['path_long_10'].iloc[fit] if branch=='L1' else z['net_long_10'].iloc[fit]);idx=fit[good]
    target=z['path_long_10'].iloc[idx].to_numpy(float) if branch=='L1' else z['net_long_10'].iloc[idx].to_numpy(float)/220
    a=np.asarray(x[idx],float);a-=a.mean(0);a/=np.maximum(a.std(0),1e-6);target-=target.mean();target/=max(target.std(),1e-6)
    importance=np.abs(a.T@target/len(a)).reshape(4,515).max(0)
    rank=np.argsort(-importance,kind='stable');picked=[]
    base=a[:,:515];corr=base.T@base/len(base)
    for j in rank:
        if not picked or np.max(np.abs(corr[j,picked]))<.97:picked.append(int(j))
        if len(picked)==count:break
    if len(picked)<count:picked+= [int(j) for j in rank if j not in picked][:count-len(picked)]
    selected=np.array(picked);cols=np.concatenate([selected+515*b for b in range(4)])
    return cols,selected,importance

def estimator(family,reg=False):
    if family=='catboost':
        from catboost import CatBoostClassifier,CatBoostRegressor
        cls=CatBoostRegressor if reg else CatBoostClassifier
        return cls(iterations=180,depth=3,learning_rate=.05,l2_leaf_reg=40,thread_count=4,random_seed=SEED,verbose=False,allow_writing_files=False)
    if family=='xgboost':
        from xgboost import XGBClassifier,XGBRegressor
        return (XGBRegressor if reg else XGBClassifier)(n_estimators=180,max_depth=3,learning_rate=.05,min_child_weight=40,reg_lambda=40,subsample=.8,colsample_bytree=.8,n_jobs=4,random_state=SEED,tree_method='hist')
    from sklearn.linear_model import Ridge
    from sparse44 import CertifiedSparseLogit
    return Ridge(alpha=1000) if reg else CertifiedSparseLogit(alpha=.003,l1_ratio=.8,tol=1e-5,max_iter=2000)

def augmented(a,h,sign):return np.column_stack([a,np.full(len(a),h/10,dtype=np.float32),np.full(len(a),sign,dtype=np.float32)])

def raw_heads(bundle,x,rows):
    a=factor_view(x,rows,bundle['columns'],bundle['config']['interactions'])
    if bundle['scaler'] is not None:a=np.clip(bundle['scaler'].transform(a),-8,8)
    out={};classes=4 if bundle['config']['branch']=='L1' else 2
    for side,sign in [('short',-1),('long',1)]:
        for h in HORIZONS:
            tag=key(side,h);probs=[];values=[]
            for start in range(0,len(a),8000):
                v=augmented(a[start:start+8000],h,sign);probs.append(aligned_probability(bundle['clf'],v,classes))
                if bundle['reg'] is not None:values.append(bundle['reg'].predict(v))
            out['class_'+tag]=np.vstack(probs)
            if values:out['value_'+tag]=np.concatenate(values)
    return out

def projected_horizon(a):
    """Euclidean isotonic projection for three ordered horizons, vectorized."""
    v=a.copy()
    for i in range(3):
        v[:,i]=np.maximum.reduce([np.minimum.reduce([a[:,lo:hi+1].mean(1) for hi in range(i,3)]) for lo in range(i+1)])
    return v

def calibrated_heads(raw,bundle):
    out={};branch=bundle['config']['branch']
    for side in ['short','long']:
        path=[]
        for h in HORIZONS:
            tag=key(side,h);p=softmax(np.log(np.maximum(raw['class_'+tag],1e-8))/bundle['temperature'],axis=1)
            if branch=='L1':path.append(np.column_stack([p[:,j+1:].sum(1) for j in range(3)]))
            else:
                out['win_'+tag]=p[:,1];out['value_'+tag]=np.clip(raw['value_'+tag]+bundle['bias'],-5,5)
        if branch=='L1':
            a=np.stack(path,axis=1)
            for j in range(3):a[:,:,j]=projected_horizon(a[:,:,j])
            for i,h in enumerate(HORIZONS):
                for j,k in enumerate(MULTIPLES):out[f'path_{side}_{h}_{k}']=a[:,i,j]
    return out

def prediction_frame(bundle,heads,rows,meta,phase,cal=False):
    # Direction/RV heads stay frozen to isolate opportunity-label/factor changes.
    base_family=bundle['base_family'];suffix='_cal' if cal else ''
    baseline=pd.read_parquet(BASE/'predictions'/f'{base_family}_{phase}{suffix}.parquet').set_index('ts_ns')
    frame=meta.iloc[rows].copy();frame[PRED_COLS]=baseline.loc[frame.ts_ns,PRED_COLS].to_numpy()
    frame['label_row']=rows
    for k,v in heads.items():frame[k]=v
    for side in ['short','long']:
        fields=[f'path_{side}_{h}_1.5' if bundle['config']['branch']=='L1' else f'win_{side}_{h}' for h in HORIZONS]
        frame['p_cost_'+side]=frame[fields].mean(axis=1)
        if bundle['config']['branch']=='L2':frame['model_ev_'+side]=frame[[f'value_{side}_{h}' for h in HORIZONS]].mean(axis=1)*frame.known_cost_cny
    return frame.reset_index(drop=True)

def binary_metrics(y,p,prior):
    yp=p>=.5
    return dict(points=len(y),accuracy=float(accuracy_score(y,yp)),balanced_accuracy=float(balanced_accuracy_score(y,yp)),precision=float(precision_score(y,yp,zero_division=0)),recall=float(recall_score(y,yp,zero_division=0)),ap=float(average_precision_score(y,p)),positive_rate=float(np.mean(y)),majority_accuracy=float(max(np.mean(y),1-np.mean(y))),fit_prior_accuracy=float(np.mean(y==(prior>=.5))),brier=float(brier_score_loss(y,p)),logloss=float(log_loss(y,p,labels=[0,1])),baseline_logloss=float(log_loss(y,np.full(len(y),np.clip(prior,1e-5,1-1e-5)),labels=[0,1])))

def scores(frame,z,y,fit,cfg,phase):
    rows=frame.label_row.to_numpy(int);result=[]
    for side in ['short','long']:
        for h in HORIZONS:
            tag=key(side,h)
            for j,k in enumerate(MULTIPLES if cfg['branch']=='L1' else [1.5]):
                target=z['path_'+tag] if cfg['branch']=='L1' else z['win_'+tag]
                good=target.iloc[rows].notna().to_numpy();truth=target.iloc[rows].to_numpy()[good]
                train=target.iloc[fit].dropna().to_numpy()
                if cfg['branch']=='L1':truth=(truth>j).astype(int);train=train>j
                p=frame[f'path_{side}_{h}_{k}' if cfg['branch']=='L1' else 'win_'+tag].to_numpy()[good]
                result.append(dict(stage=cfg['stage'],model=cfg['id'],phase=phase,task=cfg['branch'],side=side,horizon=h,multiple=k,**binary_metrics(truth.astype(int),p,float(np.mean(train)))))
    return pd.DataFrame(result)

def fit(cfg,phase,x,meta,y,z):
    tag=cfg['id']+'_'+phase;cp=OUT/'checkpoints'/f'{tag}.json'
    if cp.exists():
        for p,h in read(cp)['files'].items():assert digest(OUT/p)==h
        return
    start=time.monotonic();split_y=y.copy();split_y['last_ns']=np.maximum(y.last_ns,z.last_ns)
    fitidx,prob,policy,test=partitions(meta,split_y,phase);cols,selected,importance=select_columns(x,fitidx,z,cfg['branch'],cfg['count'])
    a=factor_view(x,fitidx,cols,cfg['interactions']);scaler=None
    if cfg['family']=='sparse':scaler=StandardScaler().fit(a);a=np.clip(scaler.transform(a),-8,8)
    xs=[];ys=[];values=[]
    for side,sign in [('short',-1),('long',1)]:
        for h in HORIZONS:
            tagh=key(side,h);target=z[('path_' if cfg['branch']=='L1' else 'win_')+tagh].iloc[fitidx].to_numpy();good=np.isfinite(target)
            xs.append(augmented(a[good],h,sign));ys.append(target[good].astype(int));values.append(np.clip(z['net_'+tagh].iloc[fitidx].to_numpy()[good]/meta.known_cost_cny.iloc[fitidx].to_numpy()[good],-5,5))
    xx=np.vstack(xs);target=np.concatenate(ys);pooled_rows=len(target);clf=estimator(cfg['family']);convergence=[]
    if cfg['family']=='sparse':
        old=OUT/'superseded_unconverged_sparse'/'models'/f'{tag}.joblib';initial=None
        if old.exists():
            previous=joblib.load(old);np.testing.assert_array_equal(previous['columns'],cols)
            initial=(previous['clf'].coef_,previous['clf'].intercept_)
        clf.fit(xx,target,initial=initial)
        convergence=[dict(c,max_iter=clf.max_iter,n_iter=clf.n_iter_.tolist(),tol=clf.tol,initialization='previous fitted coefficients' if initial is not None else 'zero') for c in clf.history_]
        assert convergence[-1]['converged'],'Sparse solver has not converged; no checkpoint or final report allowed'
    else:clf.fit(xx,target)
    reg=None
    if cfg['branch']=='L2':reg=estimator(cfg['family'],True);reg.fit(xx,np.concatenate(values))
    del xx,xs,a
    base_family=cfg.get('base_family',cfg['family'] if cfg['family']!='sparse' else 'catboost')
    bundle=dict(config=cfg,clf=clf,reg=reg,scaler=scaler,columns=cols,selected=selected,fit=fitidx,prob=prob,policy=policy,test=test,base_family=base_family,convergence=convergence)
    raw=raw_heads(bundle,x,prob);temps=[]
    for temp in [.75,1.,1.5,2.]:
        losses=[]
        for side in ['short','long']:
            for h in HORIZONS:
                tagh=key(side,h);target=z[('path_' if cfg['branch']=='L1' else 'win_')+tagh].iloc[prob].to_numpy();good=np.isfinite(target)
                p=softmax(np.log(np.maximum(raw['class_'+tagh][good],1e-8))/temp,axis=1);losses.append(log_loss(target[good].astype(int),p,labels=list(range(p.shape[1]))))
        temps.append((float(np.mean(losses)),temp))
    bundle['temperature']=min(temps)[1];bundle['bias']=0.
    if cfg['branch']=='L2':
        residual=[]
        for side in ['short','long']:
            for h in HORIZONS:
                v=z['net_'+key(side,h)].iloc[prob].to_numpy()/meta.known_cost_cny.iloc[prob].to_numpy();v[z['status_'+key(side,h)].iloc[prob].to_numpy()!=1]=np.nan
                residual.extend((np.clip(v,-5,5)-raw['value_'+key(side,h)]).tolist())
        bundle['bias']=float(np.nanmean(residual))
    mp=OUT/'models'/f'{tag}.joblib';joblib.dump(bundle,mp,compress=1);files=[mp]
    for suffix,idx in [('',test),('_cal',policy)]:
        heads=calibrated_heads(raw_heads(bundle,x,idx),bundle);frame=prediction_frame(bundle,heads,idx,meta,phase,cal=bool(suffix));p=OUT/'predictions'/f'{tag}{suffix}.parquet';frame.to_parquet(p,index=False);files.append(p)
        if not suffix:
            sp=OUT/'checkpoints'/f'{tag}_scores.csv';csv(sp,scores(frame,z,y,fitidx,cfg,phase));files.append(sp)
    catalog=pd.read_csv(V38/'feature_catalog.csv');cat=catalog.iloc[selected].copy();cat['rank']=np.arange(len(cat))+1
    if importance is not None:cat['fit_abs_correlation']=importance[selected]
    csv(OUT/'explanations'/f'{tag}_factors.csv',cat)
    dump(cp,dict(config=cfg,phase=phase,fit_anchors=len(fitidx),pooled_training_rows=pooled_rows,prob_rows=len(prob),policy_rows=len(policy),seconds=time.monotonic()-start,convergence=convergence,files={str(p.relative_to(OUT)):digest(p) for p in files}))
    print('FIT_DONE',tag,'seconds',round(time.monotonic()-start,1),flush=True)
