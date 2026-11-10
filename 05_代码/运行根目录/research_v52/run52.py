"""Train-only horizon/exit selection, then frozen 23/24 ten-lot replay."""
from common52 import *
from portfolio52 import primary_replay,ledger52,stats52,typed
import reference52

def exact_primary_reference(a,b):
    exact_trades(a,b)
    for c in ['trigger_ns','exit_reason','prediction_ns','confirmation_start_ns']:
        av=a[c].reset_index(drop=True);bv=b[c].reset_index(drop=True)
        pd.testing.assert_series_equal(av,bv,check_dtype=False,check_names=False)
    for c in ['path_min','path_max','path_drawdown']:
        np.testing.assert_allclose(a[c],b[c],atol=1e-7,rtol=0)

def replay_one(scores,obs,policy,books,tag,dates,scenario='base'):
    ex,cost=old.scenarios(SCENARIOS[scenario])
    primary,pa,accepted,monitor,events=primary_replay(scores,books,obs,effective(policy),ex,cost)
    ref,ra,refaccepted=reference52.independent_replay(scores,books,obs,effective(policy),ex,cost)
    exact_primary_reference(primary,ref);assert pa==ra
    assert pa['unresolved_positions']==0 and pa['max_total']<=MAX_POSITIONS
    daily,curve,dd=ledger52(primary,books,dates,scenario)
    assert int(curve.positions.max(initial=0))<=MAX_POSITIONS
    stem=f'{tag}_{scenario}'
    primary.to_parquet(OUT/'runs'/f'{stem}_trades.parquet',index=False)
    typed(monitor).to_parquet(OUT/'runs'/f'{stem}_monitor.parquet',index=False)
    typed(events).to_parquet(OUT/'runs'/f'{stem}_events.parquet',index=False)
    csv(OUT/'runs'/f'{stem}_daily.csv',daily)
    curve.to_parquet(OUT/'runs'/f'{stem}_curve.parquet',index=False)
    result=dict(id=tag,policy=policy['id'],family=policy['family'],horizon=policy['horizon'],scenario=scenario,dates=dates,
        **stats52(primary),entries_by_day='/'.join(daily.entries.astype(str)),mtm_drawdown=dd,
        min_day_net=float(daily.net_cny.min()) if len(daily) else 0.,min_day_trades=int(daily.entries.min()) if len(daily) else 0,
        max_day_mtmdd=float(daily.mtm_drawdown.max()) if len(daily) else 0.,
        active_both=bool((daily.entries>=3).all()) if len(daily) else False,
        score=float(daily.net_cny.min())+.25*float(primary.net_cny.sum())-.25*float(daily.mtm_drawdown.max()) if len(daily) else -1e99,
        audit=pa,independent_matched=True,ledger_points=len(curve),max_portfolio=pa['max_total'],
        reversal_exits=int(primary.prediction_ns.notna().sum()))
    dump(OUT/'runs'/f'{stem}.json',result)
    return result

def paired_one(scores,obs,policy,books,tag,scenario='base'):
    """Overlapping point-wise diagnostic; actual account uses the ten-lot replay above."""
    ex,cost=old.scenarios(SCENARIOS[scenario]);p=effective(policy);rows=[];bysid={sid:g for sid,g in obs.groupby('session_id',sort=False)};cache={}
    for row in scores[scores[['pred_long','pred_short']].max(axis=1)>0].itertuples(index=False):
        sid=row.session_id
        if sid not in cache:cache[sid]=old.book_arrays(books[sid])
        side='long' if row.pred_long>=row.pred_short else 'short'
        q=resolve(row,cache[sid],side,p,bysid[sid],ex,cost)
        ref=reference_one(row,books[sid],bysid[sid],side,p,ex,cost)
        assert q['filled']==ref['filled']
        if q['filled']:
            for c in ['entry_ns','exit_ns','trigger_ns','prediction_ns','confirmation_start_ns','net_cny','reason']:
                assert q[c]==ref[c],(tag,c,q[c],ref[c])
        rows.append(dict(decision_ns=int(row.ts_ns),trade_date=row.trade_date,session_id=sid,side=side,filled=q['filled'],
            entry_ns=q.get('entry_ns',-1) if q['filled'] else -1,exit_ns=q.get('exit_ns',-1) if q.get('exit_ns') is not None else -1,
            trigger_ns=q.get('trigger_ns',-1),prediction_ns=q.get('prediction_ns',-1) if q.get('prediction_ns') is not None else -1,
            confirmation_start_ns=q.get('confirmation_start_ns',-1) if q.get('confirmation_start_ns') is not None else -1,
            net_cny=q.get('net_cny',0.),exit_reason=q.get('reason','not_filled'),
            holding_seconds=(q['exit_ns']-q['entry_ns'])/NS if q['filled'] else np.nan,
            path_min=q.get('path_min',np.nan),path_max=q.get('path_max',np.nan),
            max_quote_gap=q.get('max_quote_gap',np.nan),late_exit=bool(q['filled'] and q['exit_ns']-q['trigger_ns']-int(ex.latency*NS)>2*NS)))
    detail=typed(pd.DataFrame(rows));detail.to_parquet(OUT/'paired'/f'{tag}_{scenario}.parquet',index=False)
    filled=detail[detail.filled]
    result=dict(id=tag,policy=policy['id'],family=policy['family'],horizon=policy['horizon'],scenario=scenario,candidates=len(detail),
        cancelled=int((~detail.filled).sum()),**stats52(filled),descriptive_only='Overlapping entries; not account P&L')
    dump(OUT/'paired'/f'{tag}_{scenario}.json',result)
    return result

def main():
    plan=freeze();books=joblib.load(ROOT/OLD['books_path']);pols=policies();run_tests52()
    internal=pd.concat([frame(d) for d in INTERNAL],ignore_index=True);scores={n:entry(internal,n) for n in [0,50]}
    training=[]
    for threshold in [0,50]:
        for i,p in enumerate(pols):
            r=replay_one(scores[threshold],internal,p,books,f'sweep_net{threshold}_{p["id"]}',INTERNAL)
            r['threshold']=threshold;training.append(r)
            if i%4==0:print('TRAIN',threshold,i+1,len(pols),p['id'],r['entries_by_day'],r['net_cny'],flush=True)
    ranking=pd.DataFrame(training).sort_values(['active_both','score','trades','id'],ascending=[False,False,True,True]);csv(OUT/'training_ranking.csv',ranking)
    selected=[]
    for threshold in [0,50]:
        r=ranking[ranking.threshold.eq(threshold)].iloc[0]
        selected.append(dict(threshold=threshold,policy=next(p for p in pols if p['id']==r.policy),internal_run=r.id))
    stress=[]
    for c in selected:
        for scenario in ['slip1','latency500']:
            r=replay_one(scores[c['threshold']],internal,c['policy'],books,c['internal_run'],INTERNAL,scenario);r['threshold']=c['threshold'];stress.append(r)
    official=[]
    for c in selected:
        base=next(r for r in training if r['id']==c['internal_run']);ss=[r for r in stress if r['id']==c['internal_run']]
        if base['active_both'] and base['min_day_net']>0 and all(r['net_cny']>0 and r['active_both'] for r in ss):official.append(c)
    csv(OUT/'internal_selected_stress.csv',pd.DataFrame(stress))
    selection=dict(selected=selected,official=official[0] if official else 'cash',selection_dates=INTERNAL,test_dates=TEST,
        frozen_ns=time.time_ns(),test_outcomes_used=False,plan_hash=digest(OUT/'plan.json'))
    dump(OUT/'selection_frozen.json',selection);print('FROZEN',selection,flush=True)
    final=frame('final');day22=frame('2026-06-22');results=[];pairs=[]
    for threshold in [0,50]:
        for p in pols:
            for scenario in SCENARIOS:
                r=replay_one(entry(final,threshold),final,p,books,f'final_net{threshold}_{p["id"]}',TEST,scenario);r['threshold']=threshold;results.append(r)
            r=paired_one(entry(day22,threshold),day22,p,books,f'points22_net{threshold}_{p["id"]}','base');r['threshold']=threshold;pairs.append(r)
            print('FINAL',threshold,p['id'],next(x for x in results[::-1] if x['threshold']==threshold and x['policy']==p['id'] and x['scenario']=='base')['entries_by_day'],flush=True)
    csv(OUT/'final_results.csv',pd.DataFrame(results));csv(OUT/'paired_78_36_results.csv',pd.DataFrame(pairs))
    for path,h in plan['inputs'].items():assert digest(Path(path))==h,path
    dump(OUT/'completion.json',dict(passed=True,account_replays=len(training)+len(stress)+len(results),paired_replays=len(pairs),
        official=selection['official'],independent_replays=True,max_positions=MAX_POSITIONS,history_unchanged=True))
    print('DONE',OUT,flush=True)

def run_tests52():
    # Keep v51 causal behavior tests as a regression suite; v52 changes only horizon/capacity.
    from test52 import run
    run()

if __name__=='__main__':main()
