"""Masked CPU tree regressors and direct long/short/either path classifiers."""
from common41 import *
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse

def predict(bundle,x):
 x=np.asarray(x[:,bundle['columns']]);p=bundle['direction'].predict_proba(x)
 net=bundle['regression'];y=np.column_stack([m.predict(x) for m in net]) if isinstance(net,list) else net.predict(x)
 q=np.column_stack([m.predict_proba(x)[:,1] for m in bundle['profit']])
 return np.column_stack([p,y*bundle['scale']+bundle['mean'],q])

def fit_job(config,phase):
 if cached(config['id'],phase):return config['id']
 started=time.monotonic();meta,labels,_,x=load();fit,cal,test,boundary=split(meta,labels,phase)
 source=meta.factor_row.to_numpy();names=pd.read_csv(V38/'feature_catalog.csv').feature.tolist()
 columns=np.arange(438 if config['view']=='base' else x.shape[1]);rank=None
 if config['view']=='top96':
  from lightgbm import LGBMClassifier
  ranker=LGBMClassifier(n_estimators=150,max_depth=3,num_leaves=7,learning_rate=.04,min_child_samples=150,reg_lambda=80,n_jobs=6,verbosity=-1,random_state=SEED)
  good=labels.opportunity2c_either.iloc[fit].notna().to_numpy();rs=fit[good]
  ranker.fit(np.asarray(x[source[rs]]),labels.opportunity2c_either.iloc[rs]);rank=ranker.feature_importances_
  a=np.asarray(x[source[rs[::4]]],float);corr=np.nan_to_num(np.corrcoef(a,rowvar=False));chosen=[]
  for k in np.argsort(-rank):
   if not chosen or max(abs(corr[k,chosen]))<.97:chosen.append(int(k))
   if len(chosen)==96:break
  columns=np.array(chosen)
 xt=np.asarray(x[np.ix_(source[fit],columns)]);xc=np.asarray(x[np.ix_(source[cal],columns)])
 prior,mean,scale,binary=constants(meta,labels,fit);wf=day_weights(meta.iloc[fit]);wc=day_weights(meta.iloc[cal])
 yf=(labels[TARGETS].iloc[fit].to_numpy()-mean)/scale;yc=(labels[TARGETS].iloc[cal].to_numpy()-mean)/scale
 df=labels.direction10.iloc[fit].to_numpy();dc=labels.direction10.iloc[cal].to_numpy()
 if config['kind']=='cat':
  from catboost import CatBoostClassifier,CatBoostRegressor,Pool
  params=dict(iterations=config['iterations'],depth=config['depth'],learning_rate=config['lr'],l2_leaf_reg=80,thread_count=6,random_seed=SEED,verbose=False,allow_writing_files=False)
  direction=CatBoostClassifier(loss_function='MultiClass',**params)
  direction.fit(xt[df>=0],df[df>=0],sample_weight=wf[df>=0],eval_set=Pool(xc[dc>=0],dc[dc>=0],weight=wc[dc>=0]),early_stopping_rounds=100)
  regression=CatBoostRegressor(loss_function='MultiRMSEWithMissingValues',**params)
  regression.fit(xt,yf,sample_weight=wf,eval_set=Pool(xc,yc,weight=wc),early_stopping_rounds=100)
  profit=[]
  for c in BINARY:
   y=labels[c].iloc[fit].to_numpy();v=labels[c].iloc[cal].to_numpy();g=np.isfinite(y);h=np.isfinite(v)
   m=CatBoostClassifier(loss_function='Logloss',**params)
   m.fit(xt[g],y[g],sample_weight=wf[g],eval_set=Pool(xc[h],v[h],weight=wc[h]),early_stopping_rounds=100);profit.append(m)
  iterations=[direction.tree_count_,regression.tree_count_,*[m.tree_count_ for m in profit]]
 elif config['kind']=='lgb':
  from lightgbm import LGBMClassifier,LGBMRegressor,early_stopping
  params=dict(n_estimators=config['iterations'],max_depth=config['depth'],num_leaves=2**config['depth']-1,learning_rate=config['lr'],min_child_samples=200,reg_lambda=80,n_jobs=6,random_state=SEED,deterministic=True,force_col_wise=True,verbosity=-1)
  direction=LGBMClassifier(**params)
  direction.fit(xt[df>=0],df[df>=0],sample_weight=wf[df>=0],eval_set=[(xc[dc>=0],dc[dc>=0])],eval_sample_weight=[wc[dc>=0]],callbacks=[early_stopping(100,verbose=False)])
  regression=[];profit=[]
  for j in range(len(TARGETS)):
   g=np.isfinite(yf[:,j]);h=np.isfinite(yc[:,j]);m=LGBMRegressor(**params)
   m.fit(xt[g],yf[g,j],sample_weight=wf[g],eval_set=[(xc[h],yc[h,j])],eval_sample_weight=[wc[h]],callbacks=[early_stopping(100,verbose=False)]);regression.append(m)
  for c in BINARY:
   y=labels[c].iloc[fit].to_numpy();v=labels[c].iloc[cal].to_numpy();g=np.isfinite(y);h=np.isfinite(v);m=LGBMClassifier(**params)
   m.fit(xt[g],y[g],sample_weight=wf[g],eval_set=[(xc[h],v[h])],eval_sample_weight=[wc[h]],callbacks=[early_stopping(100,verbose=False)]);profit.append(m)
  iterations=[direction.best_iteration_,*[m.best_iteration_ for m in regression+profit]]
 else:
  from sklearn.dummy import DummyClassifier
  def classifier(binary=False):
   if config['kind']=='xgb':
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=config['iterations'],max_depth=3,learning_rate=.025,
     min_child_weight=50,reg_lambda=80,n_jobs=6,random_state=SEED,tree_method='hist')
   if config['kind']=='extra':
    from sklearn.ensemble import ExtraTreesClassifier
    return ExtraTreesClassifier(n_estimators=160,max_depth=10,min_samples_leaf=80,n_jobs=6,random_state=SEED)
   from sklearn.pipeline import make_pipeline
   from sklearn.preprocessing import StandardScaler,FunctionTransformer
   from sklearn.linear_model import LogisticRegression
   return make_pipeline(StandardScaler(),FunctionTransformer(np.arcsinh),LogisticRegression(C=.05,max_iter=600,random_state=SEED))
  def regressor():
   if config['kind']=='xgb':
    from xgboost import XGBRegressor
    return XGBRegressor(n_estimators=config['iterations'],max_depth=3,learning_rate=.025,
     min_child_weight=50,reg_lambda=80,n_jobs=6,random_state=SEED,tree_method='hist')
   if config['kind']=='extra':
    from sklearn.ensemble import ExtraTreesRegressor
    return ExtraTreesRegressor(n_estimators=160,max_depth=10,min_samples_leaf=80,n_jobs=6,random_state=SEED)
   from sklearn.pipeline import make_pipeline
   from sklearn.preprocessing import StandardScaler,FunctionTransformer
   from sklearn.linear_model import Ridge
   return make_pipeline(StandardScaler(),FunctionTransformer(np.arcsinh),Ridge(alpha=100.))
  def fit_estimator(m,a,b,w):
   if hasattr(m,'steps'):m.fit(a,b,**{m.steps[-1][0]+'__sample_weight':w})
   else:m.fit(a,b,sample_weight=w)
   return m
  direction=fit_estimator(classifier(),xt[df>=0],df[df>=0],wf[df>=0])
  regression=[];profit=[]
  for j in range(len(TARGETS)):
   g=np.isfinite(yf[:,j]);regression.append(fit_estimator(regressor(),xt[g],yf[g,j],wf[g]))
  for c in BINARY:
   y=labels[c].iloc[fit].to_numpy();g=np.isfinite(y)
   profit.append(fit_estimator(classifier(True),xt[g],y[g],wf[g]))
  iterations=[config['iterations']]

 bundle=dict(config=config,columns=columns,features=[names[k] for k in columns],direction=direction,regression=regression,
   profit=profit,prior=prior,mean=mean,scale=scale,binary=binary,fit=fit,cal=cal,boundary=boundary,
   rank_importance=rank,iterations=iterations,device='CPU6')
 rawcal=predict(bundle,np.asarray(x[source[cal]]));bundle['calibration']=calibrate(rawcal,labels.iloc[cal])
 raw=predict(bundle,np.asarray(x[source[test]]));save(config,phase,bundle,raw,meta,labels,test,started)
 csv(OUT/'checkpoints'/f"{config['id']}_{phase}_importance.csv",pd.DataFrame(dict(feature=bundle['features'],direction=getattr(direction,'feature_importances_',np.zeros(len(columns))),opportunity=getattr(profit[2],'feature_importances_',np.zeros(len(columns))))))
 return config['id']

def main(phase):
 freeze()
 if phase=='final':assert (OUT/'selection.json').exists()
 with ProcessPoolExecutor(max_workers=2) as pool:
  futures=[pool.submit(fit_job,c,p) for p in (PHASES[:2] if phase=='early' else ['final']) for c in TREE]
  for f in as_completed(futures):print('MODEL',f.result(),flush=True)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['early','final']);main(p.parse_args().phase)
