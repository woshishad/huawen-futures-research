"""Separate directional precision, return prediction and execution results."""
from common33 import *
from sklearn.metrics import accuracy_score,balanced_accuracy_score,log_loss,average_precision_score


def score(meta,labels,pred,prior,mean,config,phase):
    records=[]
    for day in ['all',*meta.trade_date.unique()]:
        subset=np.ones(len(meta),bool) if day=='all' else meta.trade_date.eq(day).to_numpy()
        valid=subset&labels.direction_valid_8.to_numpy()
        p=pred.loc[valid,['p_down','p_flat','p_up']].to_numpy()
        y=labels.direction_8.to_numpy()[valid]
        base=dict(model=config['id'],history_seconds=config['seconds'],phase=phase,day=day)
        records.append(dict(**base,target='direction',n=len(y),accuracy=accuracy_score(y,p.argmax(1)),
            balanced_accuracy=balanced_accuracy_score(y,p.argmax(1)),logloss=log_loss(y,p,labels=[0,1,2]),
            baseline_accuracy=float((y==prior.argmax()).mean()),
            baseline_logloss=log_loss(y,np.tile(prior,(len(y),1)),labels=[0,1,2])))
        for j,side in enumerate(SIDES):
            y=labels[f'return_{side}_bps'].to_numpy()
            valid=subset&np.isfinite(y);y=y[valid]
            yp=pred[f'return_{side}_bps'].to_numpy()[valid]
            positive=yp>0;event=y>0
            records.append(dict(**base,target=f'return_{side}',n=len(y),
                rmse_bps=float(np.sqrt(np.mean((yp-y)**2))),mae_bps=float(abs(yp-y).mean()),
                baseline_rmse_bps=float(np.sqrt(np.mean((mean[j]-y)**2))),
                mean_actual_bps=float(y.mean()),mean_prediction_bps=float(yp.mean()),positive_rate=float(event.mean()),
                profit_ap=float(average_precision_score(event,yp)) if event.any() else np.nan,
                predicted_positive=int(positive.sum()),positive_precision=float(event[positive].mean()) if positive.any() else np.nan))
    return pd.DataFrame(records)


def directional_precision(labels,pred,config,phase):
    records=[]
    known=(labels.direction_valid_8&labels.net_valid_8).to_numpy()
    prob=pred[['p_down','p_flat','p_up']].to_numpy();winner=prob.argmax(1)
    for side,cls in [('long',2),('short',0)]:
        actual_dir=labels.direction_8.eq(cls).to_numpy()
        actual_net=labels[f'net_8_{side}'].gt(0).to_numpy()
        for threshold in [0.,.5,.6]:
            select=(winner==cls)&(prob[:,cls]>threshold)
            for net_gate in [False,True]:
                mask=select&(pred[f'return_{side}_bps'].to_numpy()>0) if net_gate else select
                valid=mask&known;n=int(valid.sum())
                records.append(dict(model=config['id'],history_seconds=config['seconds'],phase=phase,side=side,
                    probability_threshold=threshold,predicted_positive_return_required=net_gate,
                    signals=int(mask.sum()),evaluable=n,unknown=int((mask&~known).sum()),
                    direction_hits=int((valid&actual_dir).sum()),profit_hits=int((valid&actual_net).sum()),
                    both_hits=int((valid&actual_dir&actual_net).sum()),
                    direction_precision=float(actual_dir[valid].mean()) if n else np.nan,
                    profit_precision=float(actual_net[valid].mean()) if n else np.nan,
                    both_precision=float((actual_dir&actual_net)[valid].mean()) if n else np.nan))
    return pd.DataFrame(records)
