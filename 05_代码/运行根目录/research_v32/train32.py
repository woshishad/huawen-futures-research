"""Fit paired direction and net-return models on strictly earlier dates."""
from common32 import *
from concurrent.futures import ProcessPoolExecutor,as_completed
from sklearn.metrics import accuracy_score,balanced_accuracy_score,log_loss,average_precision_score
from sklearn.preprocessing import StandardScaler
import argparse


def estimators(algorithm):
    if algorithm=='linear':
        from sklearn.linear_model import LogisticRegression,Ridge
        return LogisticRegression(C=.05,max_iter=1200,random_state=SEED),Ridge(alpha=100.)
    if algorithm=='lgb':
        from lightgbm import LGBMClassifier,LGBMRegressor
        params=dict(n_estimators=220,max_depth=4,num_leaves=15,min_child_samples=150,
            learning_rate=.04,reg_lambda=30,n_jobs=4,random_state=SEED,deterministic=True,
            force_col_wise=True,verbosity=-1)
        return LGBMClassifier(**params),LGBMRegressor(**params)
    from catboost import CatBoostClassifier,CatBoostRegressor
    params=dict(iterations=300,depth=4,learning_rate=.04,l2_leaf_reg=30,random_seed=SEED,
        thread_count=4,verbose=False,allow_writing_files=False)
    return CatBoostClassifier(loss_function='MultiClass',**params),CatBoostRegressor(loss_function='MultiRMSE',**params)


def predict(bundle,x):
    if bundle['scaler'] is not None:x=bundle['scaler'].transform(x)
    p=np.asarray(bundle['direction'].predict_proba(x),float)
    p=p/p.sum(1,keepdims=True)
    if isinstance(bundle['net'],list):
        y=np.column_stack([m.predict(x) for m in bundle['net']])
    else:
        y=np.asarray(bundle['net'].predict(x)).reshape(len(x),2)
    return np.column_stack([p,y])


def score(pred,truth,h,prior,mean,model,phase):
    records=[]
    for day in ['all',*pred.trade_date.unique()]:
        mask=np.ones(len(pred),bool) if day=='all' else pred.trade_date.eq(day).to_numpy()
        valid=mask&truth[f'direction_valid_{h}'].to_numpy()
        y=truth.loc[valid,f'direction_{h}'].to_numpy(int)
        p=pred.loc[valid,['p_down','p_flat','p_up']].to_numpy(float)
        records.append(dict(model=model,horizon=h,phase=phase,day=day,target='direction',n=len(y),
            accuracy=accuracy_score(y,p.argmax(1)),balanced_accuracy=balanced_accuracy_score(y,p.argmax(1)),
            logloss=log_loss(y,p,labels=[0,1,2]),
            baseline_accuracy=float(np.mean(y==np.argmax(prior))),
            baseline_logloss=log_loss(y,np.tile(prior,(len(y),1)),labels=[0,1,2])))
        for j,side in enumerate(SIDES):
            values=truth[f'net_{h}_{side}'].to_numpy(float)/TICK_VALUE
            valid=mask&np.isfinite(values)
            y=values[valid];yp=pred[f'ev_{side}'].to_numpy()[valid]
            selected=yp>0
            binary=y>0
            records.append(dict(model=model,horizon=h,phase=phase,day=day,target=f'net_{side}',n=len(y),
                rmse_ticks=float(np.sqrt(np.mean((yp-y)**2))),
                baseline_rmse_ticks=float(np.sqrt(np.mean((mean[j]-y)**2))),
                mae_ticks=float(np.mean(abs(yp-y))),mean_prediction_ticks=float(yp.mean()),
                mean_actual_ticks=float(y.mean()),positive_rate=float(binary.mean()),
                profit_ap=float(average_precision_score(binary,yp)) if binary.any() else np.nan,
                predicted_positive=int(selected.sum()),
                positive_precision=float(binary[selected].mean()) if selected.any() else np.nan,
                positive_actual_mean_ticks=float(y[selected].mean()) if selected.any() else np.nan))
    return pd.DataFrame(records)


def fit_job(config,h,phase):
    stem=f"{config['id']}_h{h}_{phase}"
    checkpoint=OUT/'checkpoints'/f'{stem}.json'
    if checkpoint.exists():
        record=read(checkpoint)
        for name,expected in record['files'].items():assert digest(OUT/name)==expected
        return record
    started=time.monotonic()
    meta,x,labels=load()
    info=read(OUT/'features_ready.json')
    names=info['views'][config['view']]
    columns=[info['views']['cost'].index(n) for n in names]
    train,test,boundary=split(meta,labels,phase,h)
    xt=np.asarray(x[np.ix_(train,columns)]);xv=np.asarray(x[np.ix_(test,columns)])
    ydir=labels[f'direction_{h}'].iloc[train].to_numpy(int)
    ynet=labels[[f'net_{h}_{s}' for s in SIDES]].iloc[train].to_numpy(float)/TICK_VALUE
    weights=day_weights(meta.iloc[train])
    scaler=None
    if config['algorithm']=='linear':
        scaler=StandardScaler().fit(xt)
        xt=scaler.transform(xt)
    direction,net=estimators(config['algorithm'])
    direction.fit(xt,ydir,sample_weight=weights)
    assert list(direction.classes_)==[0,1,2]
    if config['algorithm']=='lgb':
        from sklearn.base import clone
        net=[clone(net).fit(xt,ynet[:,j],sample_weight=weights) for j in range(2)]
    else:
        net.fit(xt,ynet,sample_weight=weights)
    prior=np.bincount(ydir,weights=weights,minlength=3);prior=prior/prior.sum()
    mean=np.average(ynet,axis=0,weights=weights)
    bundle=dict(config=config,horizon=h,features=names,columns=columns,scaler=scaler,
        direction=direction,net=net,prior=prior,mean=mean,train_rows=train,
        train_last_ns=int(meta.ts_ns.iloc[train].max()),
        labels_last_ns=int(labels[f'last_ns_{h}'].iloc[train].max()),boundary=boundary)
    assert bundle['labels_last_ns']+10_000_000_000<boundary
    pred=meta.iloc[test][META].copy().reset_index(drop=True)
    pred[['p_down','p_flat','p_up','ev_long','ev_short']]=predict(bundle,xv)
    assert np.isfinite(pred[['p_down','p_flat','p_up','ev_long','ev_short']]).all().all()
    modelpath=OUT/'models'/f'{stem}.joblib';predpath=OUT/'predictions'/f'{stem}.parquet'
    joblib.dump(bundle,modelpath);pred.to_parquet(predpath,index=False)
    scorepath=OUT/'checkpoints'/f'{stem}_scores.csv'
    csv(scorepath,score(pred,labels.iloc[test].reset_index(drop=True),h,prior,mean,config['id'],phase))
    importance=[]
    for head,model in [('direction',direction),*[(f'net_{i}',m) for i,m in enumerate(net if isinstance(net,list) else [net])]]:
        values=(np.mean(abs(np.atleast_2d(model.coef_)),axis=0) if hasattr(model,'coef_')
                else np.asarray(model.feature_importances_))
        importance.extend(dict(feature=n,head=head,importance=float(v)) for n,v in zip(names,values))
    csv(OUT/'checkpoints'/f'{stem}_importance.csv',pd.DataFrame(importance))
    record=dict(model=config['id'],view=config['view'],algorithm=config['algorithm'],horizon=h,phase=phase,
        train_rows=len(train),test_rows=len(test),features=len(names),seconds=time.monotonic()-started,
        estimator_fits=1+(len(net) if isinstance(net,list) else 1),
        train_last_ns=bundle['train_last_ns'],labels_last_ns=bundle['labels_last_ns'],boundary=boundary,
        files={str(p.relative_to(OUT)):digest(p) for p in [modelpath,predpath,scorepath]})
    dump(checkpoint,record)
    return record


def main(phases):
    freeze()
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(fit_job,c,h,p) for p in phases for c in SPECS for h in HORIZONS]
        for job in as_completed(jobs):
            r=job.result()
            print('FIT',r['model'],r['horizon'],r['phase'],r['train_rows'],round(r['seconds'],1),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['early','final'])
    args=p.parse_args();main(PHASES[:2] if args.phase=='early' else ['final'])
