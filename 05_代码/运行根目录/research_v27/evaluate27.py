"""Frozen rule-fusion strategy evaluated with each selected direction model."""
from common27 import *
from evaluate26 import stress_settings


def evaluate(phase,selection):
    b,lab,_=load_context();books=joblib.load(ROOT/OLD['books_path'])
    source=pd.read_parquet(V20/'signals'/f'stack_rules_positive_{phase}.parquet')
    ids=sorted(set(CONTROLS)|{r['id'] for r in selection['roles'].values()})
    score_rows,strategies,daily,sides,fixed,details=[],[],[],[],[],[]
    for mid in ids:
        f=forecast(mid,phase)
        if mid in CONTROLS:
            config,n=CONTROLS[mid]
            bundle=joblib.load(V26/'models'/f'{config}_{phase}.joblib')
        else:
            r=next(r for r in selection['roles'].values() if r['id']==mid)
            bundle=joblib.load(OUT/'models'/f"{r['config']}_{phase}.joblib")
        for scope in (['final']+DATES[4:] if phase=='final' else [phase]):
            sub=f if scope=='final' else f[f.trade_date.eq(scope)]
            score_rows.append(dict(model=mid,phase=phase,scope=scope,**metrics(sub,lab,bundle['class_prior'])))
        for variant in VARIANTS:
            scores=apply_filter(source,f,variant)
            scores.to_parquet(OUT/'signals'/f'{mid}_{variant}_{phase}.parquet',index=False)
            for stress in (['base','latency500','extra_tick','extra_fee40'] if phase=='final' else ['base']):
                ex,fee=stress_settings(stress)
                trades,audit=simulate(scores,POLICIES['hold60'],books=books,ex=ex,extra_fee=fee)
                tag=f'{mid}_{variant}_{phase}_{stress}'
                csv(OUT/'trades'/f'{tag}.csv',trades);dump(OUT/'trades'/f'{tag}.json',audit)
                strategies.append(dict(model=mid,phase=phase,variant=variant,stress=stress,tag=tag,**statistics(trades,audit)))
                if stress=='base':
                    if mid in CONTROLS:
                        old=pd.read_csv(V26/'trades'/f'{mid}_{variant}_{phase}_base.csv')
                        pd.testing.assert_frame_equal(trades,old,check_dtype=False,atol=1e-7,rtol=1e-12)
                    for day in scores.trade_date.unique():
                        t=trades[trades.trade_date.eq(day)]
                        daily.append(dict(model=mid,variant=variant,day=day,**statistics(t,{})))
                    for side,sign in [('long',1),('short',-1)]:
                        t=trades[trades.direction.eq(sign)]
                        sides.append(dict(model=mid,variant=variant,side=side,trades=len(t),net_cny=float(t.net_cny.sum())))
                    fixed.append(dict(model=mid,variant=variant,trades=len(trades),base=float(trades.net_cny.sum()),
                        extra_tick=float(trades.net_cny.sum()-200*len(trades)),extra_fee40=float(trades.net_cny.sum()-40*len(trades))))
                    aligned=f.set_index('ts_ns')
                    for r in trades.itertuples(index=False):
                        p=aligned.loc[r.decision_ns]
                        details.append(dict(model=mid,variant=variant,decision_ns=r.decision_ns,
                            time=str(pd.Timestamp(r.decision_ns,unit='ns',tz='UTC').tz_convert('Asia/Shanghai')),
                            side='long' if r.direction==1 else 'short',net_score=r.entry_score,
                            direction_probability=float(p.p_up if r.direction==1 else p.p_down),
                            predicted_range8=float(p.predicted_range8),entry=r.entry_price,exit=r.exit_price,
                            seconds=r.holding_seconds,net_cny=r.net_cny,path_min=r.path_min))
    for name,values in [('direction_scores',score_rows),('strategy_results',strategies),('daily_strategy',daily),
                        ('side_strategy',sides),('fixed_fill_costs',fixed),('trade_predictions',details)]:
        csv(OUT/f'{name}_{phase}.csv',pd.DataFrame(values))
    if phase==EARLY[-1]:
        frame=pd.DataFrame(strategies)
        chosen=frame[frame.model.eq(selection['roles']['accuracy']['id'])&frame.variant.eq('direction')].iloc[0]
        dump(OUT/'frozen_selection.json',dict(model=chosen.model,variant='direction',early_trades=int(chosen.trades),
            early_net=float(chosen.net_cny),early_pass=bool(chosen.trades>=3 and chosen.net_cny>0 and chosen.unresolved_positions==0),
            production_policy='cash',independent_unseen=False))
    print('SCORES',phase,pd.DataFrame(score_rows)[['model','scope','accuracy','logloss']].to_string(index=False),flush=True)
    print('STRATEGIES',phase,pd.DataFrame(strategies).query("stress=='base'")[['model','variant','trades','net_cny']].to_string(index=False),flush=True)
