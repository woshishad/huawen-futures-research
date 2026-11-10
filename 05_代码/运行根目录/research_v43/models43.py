"""Eleven model families; temporal calibration and fit-only preprocessing."""
from common43 import *
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss,accuracy_score,balanced_accuracy_score,f1_score,mean_squared_error,r2_score,average_precision_score
from scipy.special import softmax, expit, logit
from sklearn.base import clone
from threadpoolctl import threadpool_limits
import warnings
warnings.filterwarnings("ignore", message="X does not have valid feature names")


def aligned_probability(model,x,classes=3):
    if hasattr(model,'predict_proba'):p=model.predict_proba(x)
    else:
        z=model.decision_function(x)
        if z.ndim==1:z=np.column_stack([-z,z])
        p=softmax(z,axis=1)
    out=np.full((len(x),classes),1e-8)
    for j,c in enumerate(model.classes_):out[:,int(c)]=p[:,j]
    return out/out.sum(1,keepdims=True)

def estimators(kind,screen=False):
    if kind in ['lightgbm','window_probe']:
        from lightgbm import LGBMClassifier,LGBMRegressor
        kw=dict(n_estimators=100 if screen else 280,max_depth=3 if screen else 4,num_leaves=7 if screen else 15,
            learning_rate=.035,min_child_samples=150,reg_lambda=30,n_jobs=4,verbosity=-1,random_state=SEED,deterministic=True,force_col_wise=True)
        return LGBMClassifier(**kw),LGBMRegressor(**kw)
    if kind=='catboost':
        from catboost import CatBoostClassifier,CatBoostRegressor
        kw=dict(iterations=400,depth=4,learning_rate=.025,l2_leaf_reg=40,thread_count=4,random_seed=SEED,verbose=False,allow_writing_files=False)
        return CatBoostClassifier(**kw),CatBoostRegressor(**kw)
    if kind=='xgboost':
        from xgboost import XGBClassifier,XGBRegressor
        kw=dict(n_estimators=260,max_depth=3,learning_rate=.035,min_child_weight=40,reg_lambda=40,subsample=.8,colsample_bytree=.8,n_jobs=4,random_state=SEED,tree_method='hist')
        return XGBClassifier(**kw),XGBRegressor(**kw)
    if kind in ['random_forest','extra_trees']:
        from sklearn.ensemble import RandomForestClassifier,RandomForestRegressor,ExtraTreesClassifier,ExtraTreesRegressor
        a,b=(RandomForestClassifier,RandomForestRegressor) if kind=='random_forest' else (ExtraTreesClassifier,ExtraTreesRegressor)
        kw=dict(n_estimators=120,max_depth=9,min_samples_leaf=60,max_features=.25,n_jobs=4,random_state=SEED)
        return a(**kw),b(**kw)
    if kind=='hist_gradient':
        from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
        kw=dict(max_iter=140,max_leaf_nodes=15,max_depth=4,min_samples_leaf=150,l2_regularization=30,learning_rate=.05,early_stopping=False,random_state=SEED)
        return HistGradientBoostingClassifier(**kw),HistGradientBoostingRegressor(**kw)
    if kind=='linear_svm':
        from sklearn.svm import LinearSVC,LinearSVR
        return LinearSVC(C=.015,dual='auto',max_iter=3500,random_state=SEED),LinearSVR(C=.005,epsilon=.15,loss='squared_epsilon_insensitive',dual='auto',max_iter=3500,random_state=SEED)
    if kind=='rbf_svm':
        from sklearn.svm import SVC,SVR
        return SVC(C=.8,gamma='scale',cache_size=512,decision_function_shape='ovr'),SVR(C=.5,epsilon=.15,gamma='scale',cache_size=512)
    from sklearn.linear_model import LogisticRegression,Ridge,ElasticNet,HuberRegressor
    if kind=='ridge_logistic':return LogisticRegression(C=.02,max_iter=180),Ridge(alpha=1000.)
    if kind=='elastic_logistic':
        from sklearn.linear_model import SGDClassifier
        return SGDClassifier(loss='log_loss',penalty='elasticnet',alpha=.002,l1_ratio=.2,max_iter=200,tol=1e-4,random_state=SEED),ElasticNet(alpha=.03,l1_ratio=.2,max_iter=500,tol=1e-3)
    if kind=='huber_logistic':return LogisticRegression(C=.02,max_iter=180),HuberRegressor(epsilon=1.35,alpha=10,max_iter=150,tol=1e-4)
    raise ValueError(kind)

def transform(bundle,x):
    z=np.asarray(x,np.float32)
    if bundle['scaler'] is not None:z=np.clip(bundle['scaler'].transform(z),-8,8)
    if bundle['pca'] is not None:z=bundle['pca'].transform(z)
    return z

def raw_predict(bundle,x,batch=6000):
    chunks=[]
    for start in range(0,len(x),batch):
        z=transform(bundle,x[start:start+batch]);a=[aligned_probability(bundle['classifiers'][0],z)]
        a += [aligned_probability(m,z,2)[:,1:2] for m in bundle['classifiers'][1:]]
        r=np.column_stack([m.predict(z) for m in bundle['regressors']])*bundle['yscale']+bundle['ymean']
        chunks.append(np.column_stack([*a,r]))
    return np.vstack(chunks)

def apply_cal(raw,c):
    out=raw.copy()
    out[:,:3]=softmax(np.log(np.maximum(raw[:,:3],1e-8))/c['temperature'][0],axis=1)
    for j in [1,2]:out[:,j+2]=expit(logit(np.clip(raw[:,j+2],1e-8,1-1e-8))/c['temperature'][j])
    out[:,5:]+=c['bias'];out[:,6:]=np.maximum(out[:,6:],0)
    return out

def calibrator(raw,y):
    temperatures=[]
    for j,col in enumerate(['direction','opportunity_short','opportunity_long']):
        good=y[col].notna().to_numpy();target=y.loc[good,col].astype(int);choices=[]
        for t in [.5,.75,1,1.5,2,3,5]:
            p=softmax(np.log(np.maximum(raw[good,:3],1e-8))/t,axis=1) if j==0 else expit(logit(np.clip(raw[good,j+2],1e-8,1-1e-8))/t)
            choices.append((log_loss(target,p,labels=[0,1,2] if j==0 else [0,1]),t))
        temperatures.append(min(choices)[1])
    return dict(temperature=temperatures,bias=np.nanmean(y[REG_TARGETS].to_numpy()-raw[:,5:],axis=0))

def metrics(pred,y,baseline,model,phase):
    good=y.valid.to_numpy();z=pred[good];y=y.loc[good]
    out=dict(model=model,phase=phase,scored=len(y));target=y.direction.to_numpy(int);p=z[:,:3]
    out['direction_accuracy']=float(accuracy_score(target,p.argmax(1)))
    out['direction_balanced_accuracy']=float(balanced_accuracy_score(target,p.argmax(1)))
    out['direction_macro_f1']=float(f1_score(target,p.argmax(1),average='macro',zero_division=0))
    out['direction_logloss']=float(log_loss(target,p,labels=[0,1,2]))
    out['direction_baseline_logloss']=float(log_loss(target,np.tile(baseline['direction'],(len(y),1)),labels=[0,1,2]))
    for j,side in enumerate(['short','long']):
        target=y['opportunity_'+side].to_numpy(int);p=z[:,3+j]
        out['cost_ap_'+side]=float(average_precision_score(target,p))
        out['cost_'+side+'_logloss']=float(log_loss(target,p,labels=[0,1]))
        out['cost_'+side+'_baseline_logloss']=float(log_loss(target,np.full(len(y),baseline['opportunity_'+side]),labels=[0,1]))
        out['cost_'+side+'_rate']=float(target.mean())
    out['cost_logloss']=(out['cost_short_logloss']+out['cost_long_logloss'])/2
    out['cost_baseline_logloss']=(out['cost_short_baseline_logloss']+out['cost_long_baseline_logloss'])/2
    for j,c in enumerate(REG_TARGETS):
        actual=y[c].to_numpy();estimated=z[:,5+j]
        out[c+'_rmse']=float(np.sqrt(mean_squared_error(actual,estimated)))
        out[c+'_r2']=float(r2_score(actual,estimated));out[c+'_baseline_mse']=float(np.mean((actual-baseline[c])**2))
    out['selection_loss']=float((out['direction_logloss']/out['direction_baseline_logloss']+out['cost_logloss']/out['cost_baseline_logloss']+out['rv10_bps_rmse']**2/out['rv10_bps_baseline_mse'])/3)
    side=np.argmax(z[:,:3],axis=1);q=np.where(side==2,z[:,4],z[:,3]);gate=(side!=1)&(q>=.5)
    truth=np.where(side==2,y.opportunity_long.to_numpy(),y.opportunity_short.to_numpy())
    out['gate_points']=int(gate.sum());out['gate_precision']=float(truth[gate].mean()) if gate.any() else None
    return out


def fit(kind,phase,x,meta,labels,screen=False,tag=None):
    tag=tag or kind;cp=OUT/'checkpoints'/f'{tag}_{phase}.json'
    if cp.exists():
        record=read(cp)
        for p,h in record['files'].items():assert digest(OUT/p)==h
        return record['metrics']
    start=time.monotonic();fitidx,calidx,test=split(meta,labels,phase)
    fitidx=fitidx[labels.valid.iloc[fitidx].to_numpy()];calvalid=labels.valid.iloc[calidx].to_numpy()
    sampled=False
    if kind=='rbf_svm' and len(fitidx)>5000:
        fitidx=fitidx[np.linspace(0,len(fitidx)-1,5000,dtype=int)];sampled=True
    xt=np.asarray(x[fitidx],np.float32)
    scale=None;pca=None
    if kind in ['ridge_logistic','elastic_logistic','huber_logistic','linear_svm','rbf_svm']:
        scale=StandardScaler().fit(xt);xt=np.clip(scale.transform(xt),-8,8)
    if kind=='rbf_svm':
        from sklearn.decomposition import PCA
        pca=PCA(n_components=48,svd_solver='randomized',random_state=SEED).fit(xt);xt=pca.transform(xt)
    y=labels.iloc[fitidx];values=y[REG_TARGETS].to_numpy();mean=values.mean(0);std=np.maximum(values.std(0),.05)
    clf,reg=estimators(kind,screen);clfs=[];regs=[]
    # Final fits use more CPU parallelism for the same seeded forest and tree budget.
    if phase=='final' and kind=='random_forest':
        clf.set_params(n_jobs=8);reg.set_params(n_jobs=8)
    for c in ['direction','opportunity_short','opportunity_long']:
        m=clone(clf);target=y[c].to_numpy(int)
        if len(np.unique(target))<2:
            from sklearn.dummy import DummyClassifier
            m=DummyClassifier(strategy='prior')
        m.fit(xt,target);clfs.append(m)
    for j,c in enumerate(REG_TARGETS):
        m=clone(reg)
        if screen and j<3:
            from sklearn.dummy import DummyRegressor
            m=DummyRegressor(strategy='mean')
        m.fit(xt,(values[:,j]-mean[j])/std[j]);regs.append(m)
    baseline={'direction':(np.bincount(y.direction.astype(int),minlength=3)+1)/(len(y)+3)}
    baseline.update({c:float(y[c].mean()) for c in ['opportunity_short','opportunity_long']})
    baseline.update({c:float(y[c].mean()) for c in REG_TARGETS})
    bundle=dict(family=kind,phase=phase,classifiers=clfs,regressors=regs,scaler=scale,pca=pca,
        ymean=mean,yscale=std,fit=fitidx,cal=calidx,test=test,baseline=baseline,rbf_subsampled=sampled)
    rawcal=raw_predict(bundle,x[calidx]);bundle['calibration']=calibrator(rawcal,labels.iloc[calidx])
    pred=apply_cal(raw_predict(bundle,x[test]),bundle['calibration']);cal=apply_cal(rawcal,bundle['calibration'])
    score=metrics(pred,labels.iloc[test].reset_index(drop=True),baseline,tag,phase)
    pp=OUT/('windows' if screen else 'predictions')/f'{tag}_{phase}.parquet'
    frame=meta.iloc[test].reset_index(drop=True).copy();frame[PRED_COLS]=pred;frame.to_parquet(pp,index=False)
    paths=[pp]
    if not screen:
        mp=OUT/'models'/f'{tag}_{phase}.joblib';joblib.dump(bundle,mp,compress=1);paths.append(mp)
        ca=meta.iloc[calidx].reset_index(drop=True).copy();ca[PRED_COLS]=cal;ca['label_row']=calidx
        ca.to_parquet(OUT/'predictions'/f'{tag}_{phase}_cal.parquet',index=False);paths.append(OUT/'predictions'/f'{tag}_{phase}_cal.parquet')
    record=dict(metrics=score,seconds=time.monotonic()-start,fit_rows=len(fitidx),cal_rows=len(calidx),predict_rows=len(test),screen=screen,
        files={str(p.relative_to(OUT)):digest(p) for p in paths})
    dump(cp,record);print('FIT_DONE',tag,phase,'sec',round(record['seconds'],1),'loss',round(score['selection_loss'],4),flush=True)
    return score


def ensembles(phase,meta,labels):
    from scipy.optimize import minimize
    frames=[pd.read_parquet(OUT/'predictions'/f'{k}_{phase}.parquet') for k in FAMILIES]
    cals=[pd.read_parquet(OUT/'predictions'/f'{k}_{phase}_cal.parquet') for k in FAMILIES]
    for f,c in zip(frames,cals):
        np.testing.assert_array_equal(f.ts_ns,frames[0].ts_ns);np.testing.assert_array_equal(c.label_row,cals[0].label_row)
    arr=np.stack([f[PRED_COLS].to_numpy() for f in frames]);cal=np.stack([f[PRED_COLS].to_numpy() for f in cals])
    y=labels.iloc[cals[0].label_row.to_numpy()].reset_index(drop=True);good=y.valid.to_numpy();target=y.loc[good]
    norm=max(float(target.rv10_bps.var()),.01)
    def objective(w):
        z=np.tensordot(w,cal[:,good],axes=1)
        return (log_loss(target.direction,z[:,:3],labels=[0,1,2])+(log_loss(target.opportunity_short,z[:,3],labels=[0,1])+log_loss(target.opportunity_long,z[:,4],labels=[0,1]))/2+mean_squared_error(target.rv10_bps,z[:,8])/norm)/3+.02*np.sum(w*w)
    equal=np.ones(len(FAMILIES))/len(FAMILIES)
    result=minimize(objective,equal,method='SLSQP',bounds=[(0,1)]*len(equal),constraints=[dict(type='eq',fun=lambda w:w.sum()-1)],options=dict(maxiter=100,ftol=1e-7))
    w=np.maximum(result.x,0);w/=w.sum();assert result.success,result.message
    bundle=joblib.load(OUT/'models'/f'lightgbm_{phase}.joblib');scores=[]
    for name,weights in [('blend_equal',equal),('blend_stacked',w)]:
        z=np.tensordot(weights,arr,axes=1);f=frames[0].copy();f[PRED_COLS]=z;f.to_parquet(OUT/'predictions'/f'{name}_{phase}.parquet',index=False)
        score=metrics(z,labels.iloc[bundle['test']].reset_index(drop=True),bundle['baseline'],name,phase);scores.append(score)
        dump(OUT/'models'/f'{name}_{phase}.json',dict(members=FAMILIES,weights=weights,cal_rows=cals[0].label_row.to_numpy(),cal_objective=float(objective(weights)),future_labels_used=False))
    return scores
