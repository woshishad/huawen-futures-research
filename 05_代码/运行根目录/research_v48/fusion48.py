"""Chronological logistic stacking with explicit numerical convergence evidence."""
from common48 import *
from scipy.optimize import minimize
from scipy.special import softmax, expit

PROB=['p_down','p_flat','p_up']
OLD_FIELDS=['pred_long','event_long','opportunity_long','pred_short','event_short','opportunity_short']

def frame(phase,meta):
    current=(OUT/'predictions/current_four_day_final.parquet' if phase=='final' else V44/'predictions/M1_routed_2026-06-18.parquet')
    f=pd.read_parquet(current).copy().reset_index(drop=True)
    oldp=pd.read_parquet(old.V27/'predictions'/f'd5_lr030_n700_{phase}.parquet').set_index('ts_ns')
    olds=pd.read_parquet(WORKSPACE/'04_实验结果/v18_规则模型融合/predictions'/f'stack_rules_take2_{phase}.parquet').set_index('ts_ns')
    assert oldp.index.is_unique and olds.index.is_unique and f.ts_ns.is_unique
    assert set(olds.index).issubset(set(f.ts_ns))
    a=oldp.reindex(f.ts_ns);b=olds.reindex(f.ts_ns)
    f['old_available']=a.p_down.notna().to_numpy() & b.pred_long.notna().to_numpy()
    for col in PROB:f['old_'+col]=a[col].to_numpy()
    for col in OLD_FIELDS:f['old_'+col]=b[col].to_numpy()
    missing=~f.old_available
    for col in PROB:f.loc[missing,'old_'+col]=1/3
    for col in OLD_FIELDS:f.loc[missing,'old_'+col]=0.
    assert np.array_equal(meta.ts_ns.iloc[f.label_row.to_numpy(int)],f.ts_ns)
    from common47 import rule_frame
    return rule_frame(f)

def design(f):
    a=f[['old_'+c for c in PROB+OLD_FIELDS]+PROB+['p_cost_short','p_cost_long','return10_bps','max_up10_bps','max_down10_bps','rv10_bps','spread','rule_votes']].copy()
    for side in ['short','long']:
        for h in HORIZONS:a[f'path_{side}_{h}']=f[f'path_{side}_{h}_1.5']
    for side in ['short','long']:
        a['old_net_over_cost_'+side]=f['old_pred_'+side]*100/f.known_cost_cny
        a['amplitude_over_cost_'+side]=f['max_up10_bps' if side=='long' else 'max_down10_bps']*f.notional_cny/10000/f.known_cost_cny
    assert np.isfinite(a.to_numpy()).all()
    return a

def fit_head(a,target,classes):
    """Convex softmax objective; regularized slopes and free intercepts."""
    x=np.column_stack([a,np.ones(len(a))]);y=np.eye(classes)[target]
    strength=1/(.02*len(y))
    def objective(v):
        w=v.reshape(x.shape[1],classes);score=x@w
        peak=score.max(axis=1,keepdims=True);normal=np.log(np.exp(score-peak).sum(1))+peak[:,0]
        loss=np.mean(normal-np.sum(score*y,axis=1))+.5*strength*np.sum(w[:-1]**2)
        grad=x.T@(softmax(score,axis=1)-y)/len(y);grad[:-1]+=strength*w[:-1]
        return float(loss),grad.ravel()
    v=np.zeros(x.shape[1]*classes);history=[]
    for budget in [1000,3000,10000]:
        r=minimize(objective,v,jac=True,method='L-BFGS-B',options=dict(maxiter=budget,gtol=1e-8,ftol=1e-15,maxls=80))
        value,grad=objective(r.x);norm=float(np.max(np.abs(grad)))
        history.append(dict(iterations=int(r.nit),objective=value,gradient_inf=norm,solver_success=bool(r.success),message=str(r.message)))
        v=r.x
        if norm<=1e-6:break
    assert norm<=1e-6,history
    return dict(weights=v.reshape(x.shape[1],classes),classes=classes,history=history,converged=True,gradient_inf=norm)

def fit_meta(f,y,mask,tag):
    d=design(f);idx=np.flatnonzero(mask);rows=f.label_row.to_numpy(int)[idx]
    a=d.iloc[idx].to_numpy(float);mean=a.mean(0);scale=np.maximum(a.std(0),1e-6);a=(a-mean)/scale
    heads={}
    for col,n in [('direction',3),('opportunity_short',2),('opportunity_long',2)]:
        target=y[col].iloc[rows].to_numpy(int);heads[col]=fit_head(a,target,n)
    b=dict(columns=d.columns.tolist(),mean=mean,scale=scale,heads=heads,fit_ts=f.ts_ns.iloc[idx].to_numpy(),
           label_rows=rows,fit_dates=sorted(f.trade_date.iloc[idx].unique()),tag=tag,
           training_baseline={col:np.bincount(y[col].iloc[rows].to_numpy(int),minlength=n)/len(rows)
               for col,n in [('direction',3),('opportunity_short',2),('opportunity_long',2)]})
    joblib.dump(b,OUT/'models'/f'fusion_{tag}.joblib',compress=1)
    return b

def infer_meta(b,f):
    d=design(f);assert d.columns.tolist()==b['columns']
    a=np.column_stack([(d.to_numpy()-b['mean'])/b['scale'],np.ones(len(f))]);out=f.copy()
    out[['fusion_down','fusion_flat','fusion_up']]=softmax(a@b['heads']['direction']['weights'],axis=1)
    for side in ['short','long']:out['fusion_cost_'+side]=softmax(a@b['heads']['opportunity_'+side]['weights'],axis=1)[:,1]
    # Outside old model's causal readiness domain, use the current model only.
    g=~f.old_available
    out.loc[g,['fusion_down','fusion_flat','fusion_up']]=f.loc[g,PROB].to_numpy()
    for side in ['short','long']:out.loc[g,'fusion_cost_'+side]=f.loc[g,'p_cost_'+side]
    return out

def internal(meta,y):
    f=frame('2026-06-18',meta);buckets=f.ts_ns//(2*NS)
    anchors=~pd.DataFrame(dict(session=f.session_id,bucket=buckets)).duplicated().to_numpy()
    anchors &= f.old_available.to_numpy()
    ix=np.flatnonzero(anchors);boundary=int(f.ts_ns.iloc[ix[len(ix)//2]])
    rr=f.label_row.to_numpy(int);last=y.last_ns.iloc[rr].to_numpy()
    good=y.valid.iloc[rr].to_numpy()
    train=anchors & good & (f.ts_ns.to_numpy()+180*NS<boundary) & (last+10*NS<boundary)
    policy=f.ts_ns.to_numpy()>=boundary
    assert train.sum()>100 and not np.any(train & policy)
    b=fit_meta(f,y,train,'selection')
    r=infer_meta(b,f).loc[policy].reset_index(drop=True)
    r.to_parquet(OUT/'predictions/internal_policy.parquet',index=False)
    dump(OUT/'internal_split.json',dict(fusion_training_dates=['2026-06-18'],fusion_fit_rows=int(train.sum()),
        policy_boundary_ns=boundary,policy_boundary_beijing=str(pd.to_datetime(boundary,utc=True).tz_convert('Asia/Shanghai')),
        fit_last_label_ns=int(last[train].max()),embargo_seconds=180,policy_rows=len(r),
        caveat='One historical OOF date; existing base architectures were selected on17/18, so this is development selection, not untouched validation.'))
    return r,f,anchors,good

def final(meta,y,f,anchors,good):
    future=frame('final',meta);bound=int(future.ts_ns.min());rr=f.label_row.to_numpy(int)
    mask=anchors & good & (f.ts_ns.to_numpy()+180*NS<bound) & (y.last_ns.iloc[rr].to_numpy()+10*NS<bound)
    b=fit_meta(f,y,mask,'final');result=infer_meta(b,future)
    result.to_parquet(OUT/'predictions/fused_final.parquet',index=False)
    return result,b
