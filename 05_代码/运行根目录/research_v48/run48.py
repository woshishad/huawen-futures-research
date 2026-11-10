"""Select fusion only inside four training dates, then freeze three-day replay."""
from common48 import *
from fusion48 import internal,final,PROB
from sklearn.metrics import accuracy_score,log_loss,average_precision_score,mean_squared_error,r2_score

def candidates():
    out=[dict(id='old',family='old')]
    for p in [.45,.5]:
        for q in [.20,.25]:out.append(dict(id=f'current_p{p}_q{q}',family='current',p=p,q=q))
        for q in [.15,.25]:out.append(dict(id=f'fusion_p{p}_q{q}',family='fusion',p=p,q=q))
        for q in [.10,.20]:out.append(dict(id=f'confirm_p{p}_q{q}',family='confirm',p=p,q=q))
    for veto in [.55,.65,.75]:
        for q in [.20,.25]:out.append(dict(id=f'union_veto{veto}_q{q}',family='union',veto=veto,q=q))
    return out

def side_gate(p,qshort,qlong,pmin,qmin):
    winner=p.argmax(1);sign=np.where(winner==2,1,np.where(winner==0,-1,0))
    q=np.where(sign==1,qlong,qshort)
    return np.where((sign!=0)&(p.max(1)>=pmin)&(q>=qmin),sign,0)

def signs(f,cfg):
    oldside=np.where(f.old_pred_long.to_numpy()>=f.old_pred_short.to_numpy(),1,-1)
    op=np.where(oldside==1,f.old_p_up,f.old_p_down)
    oldok=f.old_available.to_numpy() & (f[['old_pred_long','old_pred_short']].max(axis=1).to_numpy()>0)
    osign=np.where(oldok & (op>.5),oldside,0)
    p=f[PROB].to_numpy();fp=f[['fusion_down','fusion_flat','fusion_up']].to_numpy()
    if cfg['family']=='old':return osign
    if cfg['family']=='current':
        sign=side_gate(p,f.p_cost_short.to_numpy(),f.p_cost_long.to_numpy(),cfg['p'],cfg['q'])
        return np.where(f.rule_vote3.to_numpy(),sign,0)
    if cfg['family']=='fusion':
        sign=side_gate(fp,f.fusion_cost_short.to_numpy(),f.fusion_cost_long.to_numpy(),cfg['p'],cfg['q'])
        # Recompute votes against the fused direction, not the current model winner.
        return np.where(votes(f,sign)>=3,sign,0)
    if cfg['family']=='confirm':
        sign=side_gate(fp,f.fusion_cost_short.to_numpy(),f.fusion_cost_long.to_numpy(),cfg['p'],cfg['q'])
        return np.where(oldok & (sign==oldside),sign,0)
    sign=side_gate(p,f.p_cost_short.to_numpy(),f.p_cost_long.to_numpy(),.5,cfg['q'])
    sign=np.where(f.rule_vote3.to_numpy(),sign,0)
    proposal=np.where(osign!=0,osign,sign)
    opposite=np.where(proposal==1,fp[:,0],fp[:,2])
    return np.where(opposite>=cfg['veto'],0,proposal)

def votes(f,sign):
    from common47 import RULE_FEATURES
    x=np.load(V44/'features_5s.npy',mmap_mode='r');rr=f.label_row.to_numpy(int)
    a=np.column_stack([x[rr,j] for j in RULE_FEATURES.values()])
    return (a*sign[:,None]>1e-12).sum(1)

def signal_frame(f,cfg):
    side=signs(f,cfg);out=f[old.META].copy()
    out['pred_long']=np.where(side==1,1.,-1.);out['pred_short']=np.where(side==-1,1.,-1.)
    return out

def replay(f,cfg,books,phase,scenario='base'):
    s=signal_frame(f,cfg);stress=dict(base='base',slip1='extra_half_tick',latency500='latency500')[scenario]
    ex,cost=old.scenarios(stress)
    t,a=execution.simulate(s,old.POLICIES['fixed60'],books,None,ex,cost)
    ref,ra=independent.replay(s,books,None,old.POLICIES['fixed60'],ex,cost)
    if len(t) or len(ref):exact_trades(t,ref)
    assert a==ra and a['unresolved_positions']==0
    dates=['2026-06-18'] if phase=='internal' else TEST
    days,curve,dd=ledger(t,books,dates,scenario)
    stem=f"{cfg['id']}_{phase}_{scenario}"
    t.to_parquet(OUT/'runs'/f'{stem}_trades.parquet',index=False)
    curve.to_parquet(OUT/'runs'/f'{stem}_curve.parquet',index=False)
    csv(OUT/'runs'/f'{stem}_daily.csv',days)
    r=dict(**cfg,phase=phase,scenario=scenario,entries_by_day='/'.join(days.entries.astype(str)),trades=len(t),
        net_cny=float(t.net_cny.sum()),net_per_lot=float(t.net_cny.mean()) if len(t) else None,mtm_drawdown=dd,
        min_day_net=float(days.net_cny.min()),unresolved=a['unresolved_positions'],ledger_points=len(curve),score=float(t.net_cny.sum())-.25*dd)
    dump(OUT/'runs'/f'{stem}.json',r)
    return r

def metrics(f,y,z,bundle):
    rr=f.label_row.to_numpy(int);good=y.valid.iloc[rr].to_numpy();truth=y.direction.iloc[rr].to_numpy()
    base=joblib.load(OUT/'models/direction.joblib');_,train_y,_,_=load()
    prior=np.bincount(train_y.direction.iloc[base['fit']].to_numpy(int),minlength=3).argmax()
    records=[]
    for day in ['ALL',*TEST]:
        mask=np.ones(len(f),bool) if day=='ALL' else f.trade_date.eq(day).to_numpy()
        for name,cols in [('current',PROB),('fusion',['fusion_down','fusion_flat','fusion_up'])]:
            g=mask & good;p=f[cols].to_numpy()[g];a=truth[g].astype(int)
            records.append(dict(model=name,day=day,task='direction10',samples=len(a),accuracy=accuracy_score(a,p.argmax(1)),
                                class_baseline=float((a==prior).mean()),logloss=log_loss(a,p,labels=[0,1,2])))
        for side in ['short','long']:
            for name in ['current','fusion']:
                for h in HORIZONS if name=='current' else [10]:
                    a=(z[f'path_{side}_{h}'] if name=='current' else y['opportunity_'+side]).iloc[rr].to_numpy()
                    g=mask & np.isfinite(a);a=(a[g]>=2).astype(int) if name=='current' else a[g].astype(int)
                    p=f[f'path_{side}_{h}_1.5' if name=='current' else 'fusion_cost_'+side].to_numpy()[g]
                    records.append(dict(model=name,day=day,task=f'within{h}s_cost1.5_{side}',samples=len(a),
                        accuracy=accuracy_score(a,p>=.5),class_baseline=float((a==0).mean()),positive_rate=float(a.mean()),
                        ap=average_precision_score(a,p),logloss=log_loss(a,p,labels=[0,1])))
        for task in REG_TARGETS:
            g=mask & good;a=y[task].iloc[rr].to_numpy()[g];p=f[task].to_numpy()[g]
            records.append(dict(model='current',day=day,task=task,samples=len(a),rmse=float(np.sqrt(mean_squared_error(a,p))),r2=r2_score(a,p)))
    csv(OUT/'prediction_metrics.csv',pd.DataFrame(records))

def main():
    plan=freeze();meta,y,z,x=load();books=joblib.load(ROOT/OLD['books_path'])
    # Register finite alternatives before reading any final prediction or outcome.
    cfgs=candidates();dump(OUT/'candidate_grid.json',cfgs)
    internal_frame,full,anchors,good=internal(meta,y)
    rows=[replay(internal_frame,c,books,'internal') for c in cfgs]
    ranking=pd.DataFrame(rows);ranking['active']=ranking.trades>0
    ranking=ranking.sort_values(['active','score','trades','id'],ascending=[False,False,True,True])
    csv(OUT/'internal_ranking.csv',ranking)
    selected=ranking.groupby('family',sort=False).head(1)
    ids=selected.id.tolist();chosen=[next(c for c in cfgs if c['id']==name) for name in ids]
    stress=[replay(internal_frame,c,books,'internal',scenario) for c in chosen for scenario in ['slip1','latency500']]
    csv(OUT/'internal_stress.csv',pd.DataFrame(stress));official='cash'
    for r in selected.to_dict('records'):
        st=[s for s in stress if s['id']==r['id']]
        if r['trades']>=5 and r['net_cny']>0 and all(v['net_cny']>0 for v in st):official=r['id'];break
    selection=dict(selected=chosen,diagnostic=ranking.iloc[0].id,official=official,
                   train_dates=TRAIN,test_dates=TEST,selection_dates=['2026-06-18'],final_outcomes_used=False,
                   frozen_time_ns=time.time_ns(),internal_split=read(OUT/'internal_split.json'))
    dump(OUT/'before_final_freeze.json',selection)
    print('FROZEN',selection['diagnostic'],official,flush=True)
    f,b=final(meta,y,full,anchors,good)
    # Models are frozen before any final labels are scored or trades evaluated.
    dump(OUT/'models_frozen.json',dict(files={str(p):digest(p) for p in sorted((OUT/'models').glob('*.joblib'))},
        selection_hash=digest(OUT/'before_final_freeze.json'),time_ns=time.time_ns()))
    results=[]
    for c in chosen:
        for scenario in ['base','slip1','latency500']:
            r=replay(f,c,books,'final',scenario);results.append(r);print('FINAL',r['id'],scenario,r['entries_by_day'],r['net_cny'],flush=True)
    csv(OUT/'final_results.csv',pd.DataFrame(results));metrics(f,y,z,b)
    # Old entry conditions on the larger current readiness domain must retain old fills.
    ours=pd.read_parquet(OUT/'runs/old_final_base_trades.parquet')
    saved=pd.read_csv(old.OUT/'trades/stack_rules_d5_lr030_n700_direction_fixed60_final_base.csv')
    exact_trades(ours,saved)
    for path,h in plan['inputs'].items():assert digest(Path(path))==h,path
    dump(OUT/'completion.json',dict(final_replays=len(results),internal_replays=len(rows)+len(stress),
        total_replays=len(results)+len(rows)+len(stress),official=official,diagnostic=selection['diagnostic'],
        old_control_exactly_matched=True,protected_inputs_unchanged=True))
    print('DONE',OUT,flush=True)

if __name__=='__main__':main()
