"""Evaluate frozen predictions; missing future labels never enter trading decisions."""
from common46 import *
from channel46 import masks
from sklearn.metrics import accuracy_score,balanced_accuracy_score,average_precision_score,precision_score,recall_score,mean_squared_error,r2_score


def evaluate():
    meta,y,z=load();f=pd.read_parquet(OUT/'validation_events.parquet');rows=f.label_row.to_numpy(int)
    config=read(OUT/'before_validation_freeze.json')['configs'][1];m=masks(f,config)
    cat=joblib.load(V45/'models/base_catboost.joblib');xgb=joblib.load(V45/'models/base_xgboost.joblib')
    lgb=joblib.load(V45/'models/base_lightgbm.joblib');op=joblib.load(V45/'models/L1_xgboost_515.joblib')
    domains={'共同全部预测点':np.ones(len(f),bool),'通道候选事件':m['G1'],'G2通过事件':m['G2'],'G3通过事件':m['G3']}
    output=[]
    for domain,domain_mask in domains.items():
        for day in ['ALL',*TEST_DATES]:
            use=domain_mask&(np.ones(len(f),bool) if day=='ALL' else f.trade_date.eq(day).to_numpy())
            good=use&(y.direction.iloc[rows].to_numpy()>=0)&np.isfinite(y.direction.iloc[rows].to_numpy())
            actual=y.direction.iloc[rows].to_numpy()[good].astype(int);p=f[['p_down','p_flat','p_up']].to_numpy()[good]
            base=dict(domain=domain,day=day,model='M1_routed',task='十秒末方向',side='both',horizon=10,multiple=None,points=int(good.sum()))
            if len(actual):
                pred=np.argmax(p,axis=1);prior=int(np.argmax(cat['baseline']['direction']))
                base.update(accuracy=accuracy_score(actual,pred),baseline_accuracy=float(np.mean(actual==prior)),
                            balanced_accuracy=balanced_accuracy_score(actual,pred))
                if domain!='共同全部预测点':base['channel_direction_accuracy']=float(np.mean(actual==np.where(f.event_sign.to_numpy()[good]==1,2,0)))
            output.append(base)
            for target in REG_TARGETS:
                truth=y[target].iloc[rows].to_numpy();prediction=f[target].to_numpy();g=use&np.isfinite(truth)&np.isfinite(prediction)
                entry=dict(domain=domain,day=day,model='M1_routed',task=target,side='both',horizon=10,multiple=None,points=int(g.sum()))
                if g.any():
                    baseline=(lgb if target=='rv10_bps' else xgb)['baseline'][target]
                    entry.update(rmse=float(np.sqrt(mean_squared_error(truth[g],prediction[g]))),
                                 baseline_rmse=float(np.sqrt(np.mean((truth[g]-baseline)**2))),
                                 r2=float(r2_score(truth[g],prediction[g])) if g.sum()>1 else None)
                output.append(entry)
            for side in ['long','short']:
                for horizon in [5,8,10]:
                    truth=z[f'path_{side}_{horizon}'].iloc[rows].to_numpy();fit=z[f'path_{side}_{horizon}'].iloc[op['fit']].dropna().to_numpy()
                    for ordinal,multiple in enumerate([1.2,1.5,1.7],1):
                        probability=f[f'path_{side}_{horizon}_{multiple}'].to_numpy();g=use&np.isfinite(truth)&np.isfinite(probability)
                        entry=dict(domain=domain,day=day,model='M1_routed',task='区间内机会',side=side,horizon=horizon,multiple=multiple,points=int(g.sum()))
                        if g.any():
                            actual=(truth[g]>=ordinal).astype(int);pred=probability[g]>=.5;prior=int(np.mean(fit>=ordinal)>=.5)
                            entry.update(accuracy=float(accuracy_score(actual,pred)),baseline_accuracy=float(np.mean(actual==prior)),
                                positive_rate=float(actual.mean()),precision=float(precision_score(actual,pred,zero_division=0)),
                                recall=float(recall_score(actual,pred,zero_division=0)),ap=float(average_precision_score(actual,probability[g])) if actual.any() else None)
                        output.append(entry)
    metrics=pd.DataFrame(output);csv(OUT/'prediction_metrics.csv',metrics);return metrics
