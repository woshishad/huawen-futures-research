"""Separate fill/profit/value heads and a full-history probability model."""
from common49 import *
from labels49 import build
from catboost import CatBoostClassifier,CatBoostRegressor
from sklearn.dummy import DummyClassifier

def probability(model,x):
    p=model.predict_proba(x);out=np.zeros(len(x))
    if 1 in model.classes_:out=p[:,list(model.classes_).index(1)]
    return out

def fit_classifier(x,y,w):
    model=(CatBoostClassifier(iterations=180,depth=4,learning_rate=.05,l2_leaf_reg=30,thread_count=4,random_seed=20260922,verbose=False,allow_writing_files=False)
           if len(np.unique(y))>1 else DummyClassifier(strategy='prior'))
    model.fit(x,y,sample_weight=w);return model

def tree_predict(b,x):
    out={'fill':probability(b['fill'],x)}
    for side in ['long','short']:
        p=probability(b['profit_'+side],x);c=b['constants'][side]
        out['profit_'+side]=p;out['ev_'+side]=out['fill']*(p*c['gain']-(1-p)*c['loss'])
        out['direct_'+side]=b['net_'+side].predict(x)*100
    return out

def fit_tree(policy,phase):
    stem=f"tree_{policy['id']}_{phase}";mp=OUT/'models'/f'{stem}.joblib';pp=OUT/'predictions'/f'{stem}.parquet'
    if mp.exists() and pp.exists():return
    meta,y,full,raw=context();labels=build(policy);rows,test,bound=train_rows(meta,labels,phase)
    x=np.asarray(raw[meta.factor_row.iloc[rows].to_numpy(int)],np.float32);w=weights(meta,rows)
    filled=labels.filled_long.iloc[rows].to_numpy()==1
    b=dict(policy=policy,phase=phase,fit=rows,test=test,boundary=bound,constants={},features=515)
    b['fill']=fit_classifier(x,filled.astype(int),w)
    for side in ['long','short']:
        target=labels['net_'+side].iloc[rows].to_numpy();win=target>0
        b['profit_'+side]=fit_classifier(x[filled],win[filled].astype(int),w[filled])
        b['constants'][side]=dict(gain=float(np.average(target[filled&win],weights=w[filled&win])) if (filled&win).any() else 0.,
            loss=float(np.average(-target[filled&~win],weights=w[filled&~win])) if (filled&~win).any() else 0.)
        model=CatBoostRegressor(iterations=260,depth=4,learning_rate=.035,l2_leaf_reg=50,loss_function='RMSE',thread_count=4,random_seed=20260922,verbose=False,allow_writing_files=False)
        model.fit(x,target/100,sample_weight=w);b['net_'+side]=model
    joblib.dump(b,mp,compress=1);f=meta.iloc[test].copy();f['label_row']=test
    pred=tree_predict(b,np.asarray(raw[f.factor_row.to_numpy(int)],np.float32))
    for k,v in pred.items():f['tree_'+k]=v
    f.to_parquet(pp,index=False);dump(OUT/'checkpoints'/f'{stem}.json',dict(fit_rows=len(rows),fit_dates=sorted(meta.trade_date.iloc[rows].unique()),
        last_label_ns=int(labels.last_ns.iloc[rows].max()),next_ns=bound,files={str(p):digest(p) for p in [mp,pp]}))
    print('TREE',stem,len(rows),flush=True)

def fit_all_trees(policy):
    for phase in PHASES:fit_tree(policy,phase)

if __name__=='__main__':freeze();fit_all_trees(DEFAULT)
