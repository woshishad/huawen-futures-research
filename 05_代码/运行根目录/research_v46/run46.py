"""Training-pool selection first, then nine frozen validation/stress replays."""
from common46 import *
from channel46 import attach, masks
from execution46 import prepare_sessions, simulate
from experiment45 import oof


def replay(frame, books, cfg, phase, scenario):
    name=f"{cfg['id']}_{phase}_{scenario}"
    cp=OUT/'runs'/f'{name}.json'
    if cp.exists():
        rec=read(cp)
        for key,value in cfg.items():assert rec['result'][key]==value
        for p,h in rec['files'].items():assert digest(OUT/p)==h
        return rec['result']
    trades,stats,days,curve,orders=simulate(prepare_sessions(frame,books),cfg,
        slip=1. if scenario=='slip1' else .5,latency=.5 if scenario=='latency500' else .1,trace=True)
    assert stats['unresolved']==0, 'Unresolved positions: preserve outputs and investigate'
    days['net_per_lot']=days.net_cny/days.trades.replace(0,np.nan)
    for f in [trades,days,curve,orders]:
        f['group']=cfg['group'];f['phase']=phase;f['scenario']=scenario;f['run']=name
    paths=[]
    for suffix,f in [('trades',trades),('curve',curve),('orders',orders)]:
        p=OUT/'runs'/f'{name}_{suffix}.parquet';f.to_parquet(p,index=False);paths.append(p)
    dp=OUT/'runs'/f'{name}_daily.csv';csv(dp,days);paths.append(dp)
    result=dict(**cfg,phase=phase,scenario=scenario,stress=scenario,**stats,
        entries_by_day='/'.join(days.entries.astype(str)),net_per_lot=stats['net_cny']/len(trades) if len(trades) else None,
        min_day_net=float(days.net_cny.min()),sum_day_drawdown=float(days.mtm_drawdown.sum()),
        days_positive=int(days.net_cny.gt(0).sum()),days_8_12=int(days.entries.between(8,12).sum()),
        fixed_extra100_net=stats['net_cny']-100*len(trades))
    dump(OUT/'runs'/f'{name}.json',dict(result=result,files={str(p.relative_to(OUT)):digest(p) for p in paths}))
    print('REPLAY',phase,cfg['id'],scenario,result['entries_by_day'],result['net_cny'],flush=True)
    return result


def ranked(rows):
    f=pd.DataFrame(rows);f['active']=f.trades.gt(0)&f.unresolved.eq(0)
    f['all_positive']=f.min_day_net.gt(0)
    f['score']=f.net_cny-.25*f.sum_day_drawdown
    return f.sort_values(['active','all_positive','score','adverse','take_multiple','cost_p','amplitude_multiple'],
                        ascending=[False,False,False,True,True,False,False])


def config_from_row(row):
    return recipe(row['group'],row['cost_p'],row['amplitude_multiple'],row['take_multiple'],row['adverse'])


def funnel(frame, cfg, scenario, phase):
    d=masks(frame,cfg,1. if scenario=='slip1' else .5);rows=[]
    for day in sorted(frame.trade_date.unique()):
        daymask=frame.trade_date.eq(day).to_numpy()
        for side,sign in [('long',1),('short',-1)]:
            b=daymask&frame.event_sign.eq(sign).to_numpy()
            rows.append(dict(phase=phase,scenario=scenario,day=day,side=side,
                events=int(b.sum()),opportunity_pass=int((b&d['opportunity']).sum()),
                magnitude_pass=int((b&d['amplitude']).sum()),both_pass=int((b&d['G2']).sum()),
                direction_pass=int((b&d['G3']).sum())))
    return rows


def main():
    plan=freeze();books=joblib.load(ROOT/OLD['books_path'])
    historical=oof('M1_routed');assert set(historical.trade_date)==set(OOF_DATES)
    internal,coverage=attach(historical,books)
    internal.to_parquet(OUT/'internal_events.parquet',index=False)
    csv(OUT/'internal_channel_coverage.csv',coverage)
    original_hashes={str((SOURCE/name).relative_to(WORKSPACE)):digest(SOURCE/name)
                     for name in ['common46.py','channel46.py','execution46.py','run46.py']}
    rows=[];exit_rows=[]
    for take in plan['grid']['take_multiple']:
        for adverse in plan['grid']['adverse_multiple']:
            exit_rows.append(replay(internal,books,recipe('G1',take=take,adverse=adverse),'internal','base'))
    rows.extend(exit_rows);exit_rank=ranked(exit_rows);shared=config_from_row(exit_rank.iloc[0])
    grid=[]
    for q in plan['grid']['opportunity_p']:
        for amplitude in plan['grid']['magnitude_multiple']:
            grid.append(replay(internal,books,recipe('G2',q,amplitude,shared['take_multiple'],shared['adverse']),'internal','base'))
    rows.extend(grid);ranking=ranked(grid);csv(OUT/'internal_grid.csv',ranking)
    g2=config_from_row(ranking.iloc[0]) if ranking.active.any() else recipe('G2',take=shared['take_multiple'],adverse=shared['adverse'])
    configs=[shared,g2,recipe('G3',g2['cost_p'],g2['amplitude_multiple'],shared['take_multiple'],shared['adverse'])]
    rows.append(replay(internal,books,configs[2],'internal','base'))
    optimized=[shared]
    for group in ['G2','G3']:
        trials=[]
        for take in plan['grid']['take_multiple']:
            for adverse in plan['grid']['adverse_multiple']:
                trials.append(replay(internal,books,recipe(group,g2['cost_p'],g2['amplitude_multiple'],take,adverse),'internal','base'))
        rows.extend(trials);exit_rows.extend(trials);rank=ranked(trials)
        best=config_from_row(rank.iloc[0]) if rank.active.any() else next(c for c in configs if c['group']==group)
        optimized.append(best)
    csv(OUT/'internal_exit_grid.csv',pd.DataFrame(exit_rows))
    unique=list({c['id']:c for c in configs+optimized}.values())
    for cfg in unique:
        for scenario in SCENARIOS[1:]:rows.append(replay(internal,books,cfg,'internal',scenario))
    qualified=[]
    for cfg in unique:
        base=next(r for r in rows if r['id']==cfg['id'] and r['scenario']=='base')
        stress=[r for r in rows if r['id']==cfg['id'] and r['scenario']!='base']
        if base['days_8_12']==3 and base['days_positive']==3 and all(r['net_cny']>0 for r in stress):qualified.append(base)
    qualified.sort(key=lambda r:r['net_cny']-.25*r['sum_day_drawdown'],reverse=True)
    selection=dict(configs=configs,optimized_configs=optimized,dates=OOF_DATES,official=qualified[0]['id'] if qualified else 'cash',
                   source_code=original_hashes,plan_sha256=digest(OUT/'plan.json'),frozen_at_ns=time.time_ns(),
                   internal_events_sha256=digest(OUT/'internal_events.parquet'))
    cp=OUT/'before_validation_freeze.json'
    if cp.exists():
        old=read(cp);assert old['configs']==configs and old['source_code']==original_hashes
    else:dump(cp,selection)
    print('TRAINING_SELECTION_FROZEN',configs,'OPTIMIZED',optimized,flush=True)
    final=pd.read_parquet(V45/'predictions/M1_routed_final.parquet')
    assert set(final.trade_date)==set(TEST_DATES)
    final,coverage=attach(final,books);final.to_parquet(OUT/'validation_events.parquet',index=False)
    csv(OUT/'validation_channel_coverage.csv',coverage)
    funnels=[]
    for frame,phase in [(internal,'internal'),(final,'validation')]:
        for scenario in SCENARIOS:funnels.extend(funnel(frame,g2,scenario,phase))
    csv(OUT/'signal_funnel.csv',pd.DataFrame(funnels))
    for cfg in unique:
        for scenario in SCENARIOS:rows.append(replay(final,books,cfg,'validation',scenario))
    results=pd.DataFrame(rows).drop_duplicates(['id','phase','scenario']);csv(OUT/'all_replays.csv',results)
    dump(OUT/'replay_complete.json',dict(replays=len(results),official=selection['official'],new_models=0,
                                       reused_model='v45 M1_routed',new_strategy_groups=3))


if __name__=='__main__':main()
