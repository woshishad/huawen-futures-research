"""Two CPU workers train masked tree tasks and historical calibration."""
from common38 import *
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse


def predict(bundle,x):
    x=np.asarray(x[:,bundle['columns']]);p=bundle['direction'].predict_proba(x)
    if isinstance(bundle['regression'],list):
        y=np.column_stack([m.predict(x) for m in bundle['regression']])
    else:y=bundle['regression'].predict(x)
    return np.column_stack([p,y*bundle['scale']+bundle['mean']])


def fit_job(config,phase):
    if cached(config['id'],phase):return config['id']
    started=time.monotonic();meta,labels,full,x=load()
    fit,cal,test,boundary=split(meta,labels,phase)
    source=meta.factor_row.to_numpy();names=read(OUT/'features_ready.json')['names']
    columns=np.arange(438 if config['view']=='base' else x.shape[1])
    importance=None
    if config['view']=='top96':
        from lightgbm import LGBMClassifier
        ranker=LGBMClassifier(n_estimators=150,max_depth=3,num_leaves=7,learning_rate=.04,
                             min_child_samples=150,reg_lambda=80,n_jobs=6,verbosity=-1,random_state=SEED)
        good=labels.direction.iloc[fit].to_numpy()>=0
        ranker.fit(np.asarray(x[source[fit[good]]]),labels.direction.iloc[fit[good]])
        rank=np.argsort(-ranker.feature_importances_);sample=np.asarray(x[source[fit[good]][::4]],float)
        corr=np.nan_to_num(np.corrcoef(sample,rowvar=False));selected=[]
        for k in rank:
            if not selected or np.max(abs(corr[k,selected]))<.97:selected.append(int(k))
            if len(selected)==96:break
        columns=np.array(selected);importance=ranker.feature_importances_
    xt=np.asarray(x[np.ix_(source[fit],columns)]);xc=np.asarray(x[np.ix_(source[cal],columns)])
    prior,mean,scale=constants(meta,labels,fit)
    yf=(labels[TARGETS].iloc[fit].to_numpy()-mean)/scale
    yc=(labels[TARGETS].iloc[cal].to_numpy()-mean)/scale
    df=labels.direction.iloc[fit].to_numpy();dc=labels.direction.iloc[cal].to_numpy()
    wf=day_weights(meta.iloc[fit]);wc=day_weights(meta.iloc[cal])
    if config['kind']=='cat':
        from catboost import CatBoostClassifier,CatBoostRegressor,Pool
        params=dict(iterations=config['iterations'],depth=config['depth'],learning_rate=config['lr'],
                    l2_leaf_reg=80,thread_count=6,random_seed=SEED,verbose=False,allow_writing_files=False)
        direction=CatBoostClassifier(loss_function='MultiClass',**params)
        direction.fit(xt[df>=0],df[df>=0],sample_weight=wf[df>=0],
                      eval_set=Pool(xc[dc>=0],dc[dc>=0],weight=wc[dc>=0]),early_stopping_rounds=100)
        regression=CatBoostRegressor(loss_function='MultiRMSEWithMissingValues',**params)
        regression.fit(xt,yf,sample_weight=wf,eval_set=Pool(xc,yc,weight=wc),early_stopping_rounds=100)
        iterations=[direction.tree_count_,regression.tree_count_]
    else:
        from lightgbm import LGBMClassifier,LGBMRegressor,early_stopping
        params=dict(n_estimators=config['iterations'],max_depth=config['depth'],num_leaves=2**config['depth']-1,
                    learning_rate=config['lr'],min_child_samples=200,reg_lambda=80,n_jobs=6,
                    random_state=SEED,deterministic=True,force_col_wise=True,verbosity=-1)
        direction=LGBMClassifier(**params)
        direction.fit(xt[df>=0],df[df>=0],sample_weight=wf[df>=0],eval_set=[(xc[dc>=0],dc[dc>=0])],
                      eval_sample_weight=[wc[dc>=0]],callbacks=[early_stopping(100,verbose=False)])
        regression=[]
        for j in range(len(TARGETS)):
            good=np.isfinite(yf[:,j]);cv=np.isfinite(yc[:,j]);m=LGBMRegressor(**params)
            m.fit(xt[good],yf[good,j],sample_weight=wf[good],eval_set=[(xc[cv],yc[cv,j])],
                  eval_sample_weight=[wc[cv]],callbacks=[early_stopping(100,verbose=False)])
            regression.append(m)
        iterations=[direction.best_iteration_,*[m.best_iteration_ for m in regression]]
    bundle=dict(config=config,columns=columns,features=[names[k] for k in columns],direction=direction,
        regression=regression,prior=prior,mean=mean,scale=scale,fit=fit,cal=cal,boundary=boundary,
        device='CPU 6 threads',iterations=iterations,rank_importance=importance)
    rawcal=predict(bundle,np.asarray(x[source[cal]]));bundle['calibration']=calibration(rawcal,labels.iloc[cal])
    raw=predict(bundle,np.asarray(x[source[test]]));save(config,phase,bundle,raw,meta,labels,test,started)
    importance=pd.DataFrame(dict(feature=bundle['features'],importance=direction.feature_importances_))
    csv(OUT/'checkpoints'/f"{config['id']}_{phase}_importance.csv",importance)
    return config['id']


def main(phase):
    freeze()
    if phase=='final':assert (OUT/'selection.json').exists()
    phases=PHASES[:2] if phase=='early' else ['final']
    with ProcessPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(fit_job,c,p) for p in phases for c in TREE]
        for future in as_completed(futures):print('TREE_DONE',future.result(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['early','final']);main(p.parse_args().phase)
