"""Select within training dates, freeze, refit matched targets, then test once."""
from common49 import *
from stack49 import frame,augmented,signals,FAMILIES
from paths49 import study
from labels49 import build
from models49 import fit_tree

def replay(s,policy,books,tag,dates,scenario='base'):
    ex,cost=old.scenarios(SCENARIOS[scenario])
    t,a=execution.simulate(s,policy,books,None,ex,cost)
    ref,ra=independent.replay(s,books,None,policy,ex,cost)
    if len(t) or len(ref):exact_trades(t,ref)
    assert a==ra and a['unresolved_positions']==0
    daily,curve,dd=ledger(t,books,dates,scenario)
    assert curve.positions.max()<=1
    stem=f'{tag}_{scenario}'
    t.to_parquet(OUT/'runs'/f'{stem}_trades.parquet',index=False)
    s.to_parquet(OUT/'runs'/f'{stem}_signals.parquet',index=False)
    curve.to_parquet(OUT/'runs'/f'{stem}_curve.parquet',index=False)
    csv(OUT/'runs'/f'{stem}_daily.csv',daily)
    r=dict(id=tag,policy=policy['id'],scenario=scenario,dates=dates,trades=len(t),
           entries_by_day='/'.join(daily.entries.astype(str)),net_cny=float(t.net_cny.sum()),
           net_per_lot=float(t.net_cny.mean()) if len(t) else None,mtm_drawdown=dd,
           score=float(t.net_cny.sum())-.25*dd,ledger_points=len(curve),audit=a,independent_matched=True)
    dump(OUT/'runs'/f'{stem}.json',r)
    print('REPLAY',tag,scenario,r['entries_by_day'],r['net_cny'],flush=True)
    return r

def ranked(records):
    f=pd.DataFrame(records);f['active3']=f.trades>=3
    return f.sort_values(['active3','score','trades','id'],ascending=[False,False,True,True])

def current_signals(f):
    # Prespecified v48-style current-model control, with five-day v45 forecasts.
    p=f[['p_down','p_flat','p_up']].to_numpy();winner=p.argmax(1)
    sign=np.where(winner==2,1,np.where(winner==0,-1,0))
    q=np.where(sign==1,f.p_cost_long,f.p_cost_short)
    rules=f[[c for c in f if c.startswith('rule_')]].to_numpy()
    allow=(p.max(1)>.5)&(q>=.25)&((rules*sign[:,None]>1e-12).sum(1)>=3)
    s=f[old.META].copy()
    s['pred_long']=np.where(allow&(sign==1),1.,-1.)
    s['pred_short']=np.where(allow&(sign==-1),1.,-1.)
    return s

def main():
    plan=freeze();books=joblib.load(ROOT/OLD['books_path'])
    configs=[dict(id=f'{family}_net{v}',family=family,threshold=v,confirm=True) for family in FAMILIES for v in [0,50,100]]
    dump(OUT/'candidate_grid.json',dict(signals=configs,exits=EXITS,selection_day=TRAIN[-1]))
    f=augmented(DEFAULT,TRAIN[-1]);rows=[]
    for c in configs:
        r=replay(signals(f,c),DEFAULT,books,'select_'+c['id'],[TRAIN[-1]])
        rows.append(dict(**r,family=c['family'],threshold=c['threshold']))
    ranking=ranked(rows);csv(OUT/'signal_ranking.csv',ranking)
    best=ranking.iloc[0];cfg=next(c for c in configs if 'select_'+c['id']==best.id)
    per_family=[]
    for _,r in ranking.groupby('family',sort=False).head(1).iterrows():
        per_family.append(next(c for c in configs if 'select_'+c['id']==r.id))
    s=signals(f,cfg)
    study(s,books,'selected_forward22')
    study(current_signals(f),books,'current_forward22')
    exits=[replay(s,p,books,'exit_'+p['id'],[TRAIN[-1]]) for p in EXITS]
    ranking_exit=ranked(exits);csv(OUT/'exit_ranking.csv',ranking_exit)
    chosen=next(p for p in EXITS if p['id']==ranking_exit.iloc[0].policy)
    selection=dict(signal=cfg,per_family=per_family,exit=chosen,train_dates=TRAIN,test_dates=TEST,
                   selection_dates=[TRAIN[-1]],stack_fit_dates=OOF[:2],test_outcomes_used=False,
                   time_ns=time.time_ns(),plan_hash=digest(OUT/'plan.json'),
                   path_warning='Signal family and exit selected on22; path diagnostics of that family share selection data. Not independent evidence.')
    dump(OUT/'selection_frozen.json',selection)
    print('FROZEN',cfg,chosen,flush=True)
    # For isolation, retain the default-label model. Refit labels if the exit changes.
    from neural49 import fit_gru
    if chosen['id']!=DEFAULT['id']:
        build(chosen)
        for phase in OOF:fit_tree(chosen,phase);fit_gru(chosen,phase)
        matched_internal=augmented(chosen,TRAIN[-1])
    else:matched_internal=f
    admission=[replay(signals(matched_internal,cfg),chosen,books,'matched_internal',[TRAIN[-1]],z) for z in SCENARIOS]
    official=cfg['id'] if admission[0]['trades']>=5 and all(r['net_cny']>0 for r in admission) else 'cash'
    csv(OUT/'internal_admission.csv',pd.DataFrame(admission))
    dump(OUT/'admission_frozen.json',dict(official=official,time_ns=time.time_ns(),selection_hash=digest(OUT/'selection_frozen.json')))
    if chosen['id']!=DEFAULT['id']:study(signals(matched_internal,cfg),books,'matched_forward22')
    for policy in [DEFAULT]+([chosen] if chosen['id']!=DEFAULT['id'] else []):
        fit_tree(policy,'final');fit_gru(policy,'final')
    final=augmented(DEFAULT,'final')
    matched=augmented(chosen,'final') if chosen['id']!=DEFAULT['id'] else final
    dump(OUT/'models_frozen.json',dict(files={str(p):digest(p) for p in sorted((OUT/'models').glob('*.joblib'))},
        selection_hash=digest(OUT/'selection_frozen.json'),time_ns=time.time_ns()))
    recipes=[(c['id'],signals(final,c),DEFAULT) for c in per_family]
    recipes += [('selected_default',signals(final,cfg),DEFAULT),
                ('selected_exit_only',signals(final,cfg),chosen),
                ('selected_matched',signals(matched,cfg),chosen),
                ('selected_no_direction',signals(matched,dict(cfg,confirm=False)),chosen),
                ('current_control',current_signals(final),DEFAULT)]
    old_s=pd.read_parquet(old.OUT/'signals/stack_rules_d5_lr030_n700_direction_final.parquet')
    old_s=old_s[old_s.trade_date.isin(TEST)].copy()
    recipes += [('old_historical_control',old_s,DEFAULT)]
    results=[]
    for name,s,p in recipes:
        for scenario in SCENARIOS:results.append(replay(s,p,books,'final_'+name,TEST,scenario))
    csv(OUT/'final_results.csv',pd.DataFrame(results))
    actual=pd.read_parquet(OUT/'runs/final_old_historical_control_base_trades.parquet')
    historical=pd.read_csv(old.OUT/'trades/stack_rules_d5_lr030_n700_direction_fixed60_final_base.csv')
    exact_trades(actual,historical[historical.trade_date.isin(TEST)].reset_index(drop=True))
    for path,h in plan['inputs'].items():assert digest(Path(path))==h,path
    dump(OUT/'completion.json',dict(official=official,old_control_exact=True,protected_inputs_unchanged=True,
        replay_count=len(rows)+len(exits)+len(admission)+len(results),final_replays=len(results),test_dates=TEST))
    print('DONE',OUT,flush=True)

if __name__=='__main__':main()
