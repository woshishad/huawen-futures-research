"""Monetary stacking of strictly forward base forecasts, plus causal state."""
from common49 import *
from labels49 import build
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

RULES={'imbalance_l1':1,'weighted_imbalance':8,'momentum_1s':20,'momentum_5s':28,'ofi_1s':53}
FAMILIES=['tree_ev','tree_direct','gru_ev','ridge100','ridge1000']

def frame(policy,phase):
    f=pd.read_parquet(OUT/'predictions'/f"tree_{policy['id']}_{phase}.parquet").reset_index(drop=True)
    g=pd.read_parquet(OUT/'predictions'/f"gru_{policy['id']}_{phase}.parquet")
    c=current(phase)
    for a in [g,c]:np.testing.assert_array_equal(f.ts_ns,a.ts_ns)
    for col in g:
        if col.startswith('gru_'):f[col]=g[col].to_numpy()
    for col in c:
        if col not in f:f[col]=c[col].to_numpy()
    b=joblib.load(OUT/'models'/f"tree_{policy['id']}_{phase}.joblib")
    for side in ['long','short']:
        p=f['gru_profit_'+side];k=b['constants'][side]
        f['gru_ev_'+side]=f.tree_fill*(p*k['gain']-(1-p)*k['loss'])
    _,_,_,raw=context()
    for name,i in RULES.items():f['rule_'+name]=raw[f.factor_row.to_numpy(int),i]
    return f

def design(f):
    cols=[c for c in f if c.startswith(('tree_','gru_','p_','path_','rule_'))]
    cols+=['spread','known_cost_cny','gap_seconds','return10_bps','max_up10_bps','max_down10_bps','rv10_bps']
    x=f[cols].astype(float).copy()
    x['direction_edge']=f.p_up-f.p_down
    x['time_to_close_s']=np.minimum((f.close_ns-f.ts_ns)/NS,600)
    for side,p in [('long',f.p_up),('short',f.p_down)]:
        for family in ['tree_ev','tree_direct','gru_ev']:
            x[f'{family}_{side}_direction']=f[f'{family}_{side}']*p
    assert np.isfinite(x).all().all()
    return x

def fit_stack(policy,phase,training,prediction,alpha):
    labels=build(policy);f=training.reset_index(drop=True);rr=f.label_row.to_numpy(int)
    a=f[['session_id','ts_ns']].copy();a['bucket']=a.ts_ns//(2*NS)
    ix=a.drop_duplicates(['session_id','bucket']).index.to_numpy()
    bound=int(prediction.ts_ns.min())
    good=np.isfinite(labels[['net_long','net_short']].iloc[rr]).all(axis=1).to_numpy()
    good&=(f.spread<=3).to_numpy() & ((f.close_ns-f.ts_ns)>20*NS).to_numpy()
    good&=(labels.last_ns.iloc[rr].to_numpy()+10*NS<bound)&(f.ts_ns.to_numpy()+180*NS<bound)
    ix=ix[good[ix]];fit=f.iloc[ix];x=design(fit);w=weights(f,ix)
    scaler=StandardScaler().fit(x,sample_weight=w);z=scaler.transform(x)
    y=labels[['net_long','net_short']].iloc[fit.label_row.to_numpy(int)].to_numpy()
    model=Ridge(alpha=alpha,solver='svd').fit(z,y,sample_weight=w)
    residual=model.predict(z)-y
    grad=z.T@(w[:,None]*residual)+alpha*model.coef_.T
    relative=float(np.linalg.norm(grad)/max(1,np.linalg.norm(z.T@(w[:,None]*y))))
    intercept_residual=float(np.max(np.abs(np.average(residual,axis=0,weights=w))))
    assert relative<1e-8 and intercept_residual<1e-7
    b=dict(model=model,scaler=scaler,features=x.columns.tolist(),fit_rows=fit.label_row.to_numpy(int),
           fit_dates=sorted(fit.trade_date.unique()),last_label_ns=int(labels.last_ns.iloc[fit.label_row.to_numpy(int)].max()),
           boundary=bound,alpha=alpha,policy=policy,relative_gradient=relative,intercept_residual=intercept_residual)
    stem=f"ridge{alpha}_{policy['id']}_{phase}"
    joblib.dump(b,OUT/'models'/f'{stem}.joblib',compress=1)
    dump(OUT/'checkpoints'/f'{stem}.json',{k:v for k,v in b.items() if k not in ['model','scaler','fit_rows']})
    return infer_stack(b,prediction)

def infer_stack(b,f):
    x=design(f);assert list(x)==b['features']
    return b['model'].predict(b['scaler'].transform(x))

def augmented(policy,phase):
    f=frame(policy,phase)
    earlier=[d for d in OOF if phase=='final' or d<phase]
    if earlier:
        train=pd.concat([frame(policy,d) for d in earlier],ignore_index=True)
        for alpha in [100,1000]:f[[f'ridge{alpha}_long',f'ridge{alpha}_short']]=fit_stack(policy,phase,train,f,alpha)
    f.to_parquet(OUT/'predictions'/f"combined_{policy['id']}_{phase}.parquet",index=False)
    return f

def signals(f,cfg):
    a=f[[cfg['family']+'_long',cfg['family']+'_short']].to_numpy(float)
    prefer=a[:,0]>=a[:,1]
    valid=(f.spread<=3).to_numpy() & ((f.close_ns-f.ts_ns)>20*NS).to_numpy()
    out=f[old.META].copy()
    for j,(side,p,choice) in enumerate([('long','p_up',prefer),('short','p_down',~prefer)]):
        allow=valid&choice&(a[:,j]>cfg['threshold'])
        if cfg.get('confirm',True):allow&=f[p].to_numpy()>.5
        out['pred_'+side]=np.where(allow,a[:,j],-1.)
    return out
