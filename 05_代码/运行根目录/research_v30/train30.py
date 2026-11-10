from common30 import *
from catboost import CatBoostRegressor,CatBoostClassifier
from sklearn.metrics import average_precision_score,mean_squared_error,log_loss
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse,time,os

def select_features(x,train,importance):
 """Rank and remove near-duplicates on TRAIN ONLY; retain each causal family."""
 order=np.argsort(-importance);sample=train[::max(1,len(train)//12000)]
 z=np.asarray(x[sample],float);z-=z.mean(axis=0);sd=z.std(axis=0)
 z/=np.maximum(sd,1e-9);corr=z.T@z/len(z)
 chosen=[]
 for family in ['book','flow','time','price']:
  for j in [j for j in order if group(FEATURES[j])==family][:8]:
   if sd[j]>1e-9 and (not chosen or abs(corr[j,chosen]).max()<.98):chosen.append(int(j))
 for j in order:
  if j not in chosen and sd[j]>1e-9 and (not chosen or abs(corr[j,chosen]).max()<.98):chosen.append(int(j))
  if len(chosen)>=128:break
 assert len(chosen)>=128
 return chosen

def fit_job(args):
 phase,specid=args;checkpoint=OUT/'checkpoints'/f'{specid}_{phase}.json'
 if checkpoint.exists():return read(checkpoint)
 started=time.monotonic();meta,x,labels=load();train,test,boundary=split(meta,labels,phase)
 spec=SPECS[specid];view=spec['view']
 if view=='full':cols=list(range(len(FEATURES)))
 elif view.startswith('top'):cols=read(OUT/'checkpoints'/f'features_{phase}.json')['ranked'][:int(view[3:])]
 else:cols=[i for i,n in enumerate(FEATURES) if group(n)!=view[3:]]
 weights=day_weights(meta.iloc[train]);params={k:v for k,v in spec.items() if k!='view'}
 params.update(random_seed=20260918,l2_leaf_reg=30,border_count=64,thread_count=5,verbose=False,allow_writing_files=False)
 xt=np.asarray(x[np.ix_(train,cols)]);xv=np.asarray(x[np.ix_(test,cols)]);y=labels.loc[train,TARGETS].to_numpy()
 reg=CatBoostRegressor(loss_function='MultiRMSE',**params).fit(xt,y,sample_weight=weights)
 prediction=reg.predict(xv);reg.save_model(str(OUT/'models'/f'{specid}_{phase}_net.cbm'))
 if specid=='full_d5_n700':
  importance=reg.feature_importances_;ranked=select_features(x,train,importance)
  dump(OUT/'checkpoints'/f'features_{phase}.json',dict(ranked=ranked,names=[FEATURES[i] for i in ranked],
    training_rows=len(train),last_train_ns=int(meta.ts_ns.iloc[train].max()),next_ns=boundary))
  csv(OUT/f'importance_{phase}.csv',pd.DataFrame(dict(name=FEATURES,group=[group(n) for n in FEATURES],importance=importance)).sort_values('importance',ascending=False))
 clf=CatBoostClassifier(loss_function='MultiLogloss',**params).fit(xt,(y>0).astype(int),sample_weight=weights)
 probabilities=clf.predict_proba(xv);clf.save_model(str(OUT/'models'/f'{specid}_{phase}_profit.cbm'))
 scores=meta.iloc[test].copy();records=[];valid=labels.resolved.iloc[test].to_numpy()
 for j,n in enumerate(TARGETS):
  scores[f'ev_{n}']=prediction[:,j];scores[f'p_{n}']=probabilities[:,j]
  actual=labels[n].iloc[test].to_numpy()[valid];est=prediction[valid,j];p=probabilities[valid,j];binary=actual>0
  base=float(np.average(y[:,j],weights=weights));basep=float(np.average(y[:,j]>0,weights=weights))
  records.append(dict(model=specid,phase=phase,target=n,samples=len(actual),features=len(cols),
   rmse=float(np.sqrt(mean_squared_error(actual,est))),constant_rmse=float(np.sqrt(mean_squared_error(actual,np.full(len(actual),base)))),
   AP=float(average_precision_score(binary,p)),positive_rate=float(binary.mean()),brier=float(np.mean((p-binary)**2)),
   constant_brier=float(np.mean((basep-binary)**2)),logloss=float(log_loss(binary,p,labels=[False,True])),
   predicted_positive=int((est>0).sum()),mean_prediction=float(est.mean())))
 scores.to_parquet(OUT/'predictions'/f'{specid}_{phase}.parquet',index=False)
 csv(OUT/'checkpoints'/f'{specid}_{phase}_scores.csv',pd.DataFrame(records))
 result=dict(model=specid,phase=phase,features=[FEATURES[c] for c in cols],columns=cols,params=params,
  train_rows=len(train),test_rows=len(test),last_decision_ns=int(meta.ts_ns.iloc[train].max()),
  last_label_ns=int(labels.last_ns.iloc[train].max()),boundary=boundary,seconds=time.monotonic()-started,new_fits=2)
 assert result['last_label_ns']<boundary and result['last_decision_ns']+10_000_000_000<boundary
 dump(checkpoint,result);print('TRAINED',specid,phase,len(cols),round(result['seconds'],1),flush=True);return result

def main():
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['early','final']);a=p.parse_args()
 phases=EARLY if a.phase=='early' else ['final']
 if a.phase=='final':assert (OUT/'frozen_selection.json').exists()
 with ProcessPoolExecutor(max_workers=3) as pool:
  for f in as_completed([pool.submit(fit_job,(phase,'full_d5_n700')) for phase in phases]):f.result()
  for f in as_completed([pool.submit(fit_job,(phase,s)) for phase in phases for s in SPECS if s!='full_d5_n700']):f.result()
 csv(OUT/'prediction_scores.csv',pd.concat([pd.read_csv(p) for p in (OUT/'checkpoints').glob('*_scores.csv')],ignore_index=True))

if __name__=='__main__':main()
