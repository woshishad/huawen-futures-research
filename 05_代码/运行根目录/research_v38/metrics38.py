"""Direction, economic precision and scale-relative regression diagnostics."""
from common38 import *
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss, average_precision_score


def score(pred, truth, bundle, model, phase):
    rows=[]
    for day in ['all',*pred.trade_date.unique()]:
        mask=np.ones(len(pred),bool) if day=='all' else pred.trade_date.eq(day).to_numpy()
        good=mask&truth.direction.ge(0).to_numpy()
        y=truth.direction.to_numpy()[good];p=pred[PROBS].to_numpy()[good]
        directional=p.argmax(1)!=1
        rows.append(dict(model=model,phase=phase,day=day,target='direction',n=len(y),
            accuracy=accuracy_score(y,p.argmax(1)),balanced_accuracy=balanced_accuracy_score(y,p.argmax(1)),
            logloss=log_loss(y,p,labels=[0,1,2]),baseline_accuracy=float((y==np.argmax(bundle['prior'])).mean()),
            baseline_logloss=log_loss(y,np.tile(bundle['prior'],(len(y),1)),labels=[0,1,2]),
            directional_n=int(directional.sum()),directional_precision=float((y[directional]==p.argmax(1)[directional]).mean()) if directional.any() else np.nan))
        for j,name in enumerate(TARGETS):
            good=mask&truth[name].notna().to_numpy();y=truth[name].to_numpy()[good];yp=pred[name].to_numpy()[good]
            error=float(np.sqrt(np.mean((yp-y)**2)));base=float(np.sqrt(np.mean((bundle['mean'][j]-y)**2)))
            chosen=yp>0
            rows.append(dict(model=model,phase=phase,day=day,target=name,n=len(y),rmse_bps=error,baseline_rmse_bps=base,
                relative_rmse=error/base,mae_bps=float(np.mean(abs(yp-y))),correlation=float(np.corrcoef(y,yp)[0,1]) if np.std(yp)>1e-10 else 0.,
                predicted_positive=int(chosen.sum()),positive_precision=float((y[chosen]>0).mean()) if chosen.any() else np.nan,
                selected_actual_mean_bps=float(y[chosen].mean()) if chosen.any() else np.nan,
                profit_ap=float(average_precision_score(y>0,yp)) if (y>0).any() else np.nan))
    return pd.DataFrame(rows)
