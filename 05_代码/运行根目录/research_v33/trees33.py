"""Current-vector tree controls on the common complete-history sample."""
from common33 import *
from metrics33 import score,directional_precision
from train32 import estimators
import argparse


def predict(bundle,x):
    p=np.asarray(bundle['direction'].predict_proba(x),float);p/=p.sum(1,keepdims=True)
    net=bundle['net']
    y=np.column_stack([m.predict(x) for m in net]) if isinstance(net,list) else np.asarray(net.predict(x)).reshape(len(x),2)
    return np.column_stack([p,y])


def train(config,phase,meta,labels,factors):
    if cached(config,phase):return
    started=time.monotonic();train,test,boundary=split(meta,labels,phase)
    src=meta.factor_row.to_numpy()
    xt=np.asarray(factors[src[train]]);xv=np.asarray(factors[src[test]])
    weights=day_weights(meta.iloc[train]);direction,net=estimators(config['kind'])
    direction.fit(xt,labels.direction_8.iloc[train].to_numpy(int),sample_weight=weights)
    assert list(direction.classes_)==[0,1,2]
    y=labels[NET].iloc[train].to_numpy()
    if config['kind']=='lgb':
        from sklearn.base import clone
        net=[clone(net).fit(xt,y[:,j],sample_weight=weights) for j in range(2)]
    else:net.fit(xt,y,sample_weight=weights)
    prior,mean=constants(meta,labels,train)
    bundle=dict(config=config,features=FEATURES,direction=direction,net=net,prior=prior,mean=mean,
        train_rows=train,boundary=boundary,labels_last_ns=int(labels.last_ns_8.iloc[train].max()))
    pred=meta.iloc[test][META+['notional_cny']].copy().reset_index(drop=True)
    pred[OUTPUTS]=predict(bundle,xv)
    truth=labels.iloc[test].reset_index(drop=True)
    scores=score(pred,truth,pred,prior,mean,config,phase)
    csv(OUT/'checkpoints'/f"{config['id']}_{phase}_precision.csv",directional_precision(truth,pred,config,phase))
    importance=pd.DataFrame(dict(feature=FEATURES,direction_importance=direction.feature_importances_))
    for j,m in enumerate(net if isinstance(net,list) else [net]):importance[f'return_importance_{j}']=m.feature_importances_
    csv(OUT/'checkpoints'/f"{config['id']}_{phase}_importance.csv",importance)
    save(config,phase,bundle,pred,scores,started,estimator_fits=3 if config['kind']=='lgb' else 2)


def main(phases):
    freeze();meta,labels,_,factors=load()
    if phases==['final']:assert (OUT/'selection.json').exists()
    for p in phases:
        for c in CONFIGS:
            if c['kind'] in ['cat','lgb']:train(c,p,meta,labels,factors)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['early','final'])
    a=p.parse_args();main(PHASES[:2] if a.phase=='early' else ['final'])
