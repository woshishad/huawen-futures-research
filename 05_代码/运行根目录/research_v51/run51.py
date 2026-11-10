"""Training-only rule selection, freeze, final account and fixed-entry comparisons."""
from common51 import *
import execution51 as primary
import reference51 as reference
from test51 import run_tests

def match(a,b):
    if len(a) or len(b):
        exact_trades(a,b)
        for col in ['trigger_ns','exit_reason','prediction_ns','confirmation_start_ns']:
            pd.testing.assert_series_equal(a[col].reset_index(drop=True),b[col].reset_index(drop=True),check_names=False,check_dtype=False)
        for col in ['path_min','path_max','path_drawdown']:
            np.testing.assert_allclose(a[col],b[col],atol=1e-8,rtol=0)

def typed(frame):
    # Build ns columns without a float intermediate when values may be missing.
    for c in frame.columns:
        if c.endswith('_ns'):frame[c]=pd.array(frame[c],dtype='Int64')
    return frame

def replay(scores,obs,policy,books,tag,dates,scenario='base'):
    ex,cost=old.scenarios(SCENARIOS[scenario]);p=effective(policy);monitors=[];events=[]
    def capture(row,arrays,side,policy,observations,ex,cost):
        q=primary.resolve(row,arrays,side,policy,observations,ex,cost)
        if q['filled']:
            monitors.append(dict(decision_ns=int(row.ts_ns),**q['monitor']))
            if not tag.startswith('sweep_'):
                events.extend(dict(decision_ns=int(row.ts_ns),**v) for v in q['events'])
        return q
    t,a=execution.simulate(scores,p,books,obs,ex,cost,resolver=capture)
    ref,ra=reference.replay(scores,books,obs,p,ex,cost);match(t,ref);assert a==ra
    assert a['unresolved_positions']==0
    daily,curve,dd=ledger(t,books,dates,scenario);assert curve.positions.max()<=1
    stem=f'{tag}_{scenario}'
    t.to_parquet(OUT/'runs'/f'{stem}_trades.parquet',index=False)
    typed(pd.DataFrame(monitors)).to_parquet(OUT/'runs'/f'{stem}_monitor.parquet',index=False)
    csv(OUT/'runs'/f'{stem}_daily.csv',daily)
    if not tag.startswith('sweep_'):
        curve.to_parquet(OUT/'runs'/f'{stem}_curve.parquet',index=False)
        typed(pd.DataFrame(events)).to_parquet(OUT/'runs'/f'{stem}_events.parquet',index=False)
    result=dict(id=tag,policy=policy['id'],family=policy['family'],scenario=scenario,dates=dates,
        **stats(t),entries_by_day='/'.join(daily.entries.astype(str)),mtm_drawdown=dd,
        min_day_net=float(daily.net_cny.min()),min_day_trades=int(daily.entries.min()),
        max_day_mtmdd=float(daily.mtm_drawdown.max()),active_both=bool((daily.entries>=3).all()),
        score=float(daily.net_cny.min())+.25*float(t.net_cny.sum())-.25*float(daily.mtm_drawdown.max()),
        audit=a,independent_matched=True,ledger_points=len(curve),reversal_exits=int(t.prediction_ns.notna().sum()))
    dump(OUT/'runs'/f'{stem}.json',result)
    return result

def paired(scores,obs,policy,books,tag,scenario='base'):
    ex,cost=old.scenarios(SCENARIOS[scenario]);p=effective(policy);rows=[];events=[];cache={}
    bysid={sid:g for sid,g in obs.groupby('session_id',sort=False)}
    for r in scores[scores[['pred_long','pred_short']].max(axis=1)>0].itertuples(index=False):
        if r.session_id not in cache:cache[r.session_id]=old.book_arrays(books[r.session_id])
        side='long' if r.pred_long>=r.pred_short else 'short'
        q=primary.resolve(r,cache[r.session_id],side,p,bysid[r.session_id],ex,cost)
        ref=reference.one(r,books[r.session_id],bysid[r.session_id],side,p,ex,cost)
        assert q['filled']==ref['filled']
        if q['filled']:
            for c in ['entry_ns','exit_ns','trigger_ns','net_cny','reason','prediction_ns','confirmation_start_ns']:
                assert q[c]==ref[c],(tag,c,q[c],ref[c])
        rows.append(dict(decision_ns=int(r.ts_ns),day=r.trade_date,session_id=r.session_id,side=side,
            filled=q['filled'],entry_state=q['entry_state'],entry_ns=q['entry_ns'] if q['filled'] else -1,
            exit_ns=q['exit_ns'] if q['exit_ns'] is not None else -1,
            trigger_ns=q.get('trigger_ns',-1),prediction_ns=q.get('prediction_ns') if q.get('prediction_ns') is not None else -1,
            confirmation_start_ns=q.get('confirmation_start_ns') if q.get('confirmation_start_ns') is not None else -1,
            net_cny=q['net_cny'],exit_reason=q.get('reason','not_filled'),path_min=q.get('path_min',np.nan),
            holding_seconds=(q['exit_ns']-q['entry_ns'])/NS if q['filled'] else np.nan,
            max_quote_gap=q.get('max_quote_gap',np.nan),late_exit=bool(q['filled'] and q['exit_ns']-q['trigger_ns']-int(ex.latency*NS)>2*NS),
            **q['monitor']))
        if scenario=='base':events.extend(dict(decision_ns=int(r.ts_ns),**v) for v in q['events'])
    detail=typed(pd.DataFrame(rows));detail.to_parquet(OUT/'paired'/f'{tag}_{scenario}.parquet',index=False)
    if scenario=='base':typed(pd.DataFrame(events)).to_parquet(OUT/'paired'/f'{tag}_{scenario}_events.parquet',index=False)
    result=dict(id=tag,policy=policy['id'],family=policy['family'],scenario=scenario,candidates=len(detail),
        cancelled=int((~detail.filled).sum()),**stats(detail[detail.filled]),
        reversal_exits=int(detail.prediction_ns.gt(0).sum()),descriptive_only='Overlapping isolated entries, not account P&L')
    dump(OUT/'paired'/f'{tag}_{scenario}.json',result)
    return result

def main():
    run_tests();plan=freeze();books=joblib.load(ROOT/OLD['books_path']);policies=grid()
    internal=pd.concat([frame(d) for d in INTERNAL],ignore_index=True)
    scores={v:entry(internal,v) for v in [0,50]};sweep=[]
    for threshold in [0,50]:
        for i,p in enumerate(policies):
            r=replay(scores[threshold],internal,p,books,f'sweep_net{threshold}_{p["id"]}',INTERNAL)
            r['threshold']=threshold;sweep.append(r)
            if i%5==0:print('TRAIN',threshold,i+1,len(policies),r['net_cny'],flush=True)
    ranked=pd.DataFrame(sweep).sort_values(['active_both','score','trades','id'],ascending=[False,False,True,True])
    csv(OUT/'training_ranking.csv',ranked);byid={p['id']:p for p in policies};selected=[]
    for threshold in [0,50]:
        row=ranked[(ranked.threshold==threshold)&ranked.family.eq('state')].iloc[0]
        selected.append(dict(threshold=threshold,policy=byid[row.policy],internal_run=row.id))
    stress=[];official=[]
    for c in selected:
        for scenario in ['slip1','latency500']:
            r=replay(scores[c['threshold']],internal,c['policy'],books,c['internal_run'],INTERNAL,scenario)
            r['threshold']=c['threshold'];stress.append(r)
        base=next(r for r in sweep if r['id']==c['internal_run'])
        if base['min_day_trades']>=3 and base['min_day_net']>0 and all(r['net_cny']>0 for r in stress if r['id']==c['internal_run']):official.append(c)
    csv(OUT/'internal_selected_stress.csv',pd.DataFrame(stress))
    alltests=[]
    for c in selected:
        p=c['policy'];control=next(v for v in policies if v['family']=='continuity' and v['min_count']==p['min_count'] and v['confirm']==p['confirm'] and v['probability']==p['probability'])
        for role,v in [('price_only',BASE),('same_confirmation_only',control),('state_selected',p)]:
            alltests.append(dict(threshold=c['threshold'],policy=v,role=role))
    diagnostic=next(c for c in selected if c['internal_run']==next(r.id for r in ranked.itertuples() if r.family=='state'))
    selection=dict(selected=selected,diagnostic=diagnostic,all_tests=alltests,official=official[0] if official else 'cash',
        selection_dates=INTERNAL,test_dates=TEST,frozen_ns=time.time_ns(),test_outcomes_used=False,plan_hash=digest(OUT/'plan.json'))
    dump(OUT/'selection_frozen.json',selection);print('FROZEN',selection,flush=True)
    # Final forecast is opened only after training-only selection was serialized.
    final=frame('final');results=[];pairs=[];day22=frame('2026-06-22')
    for c in alltests:
        threshold=c['threshold'];p=c['policy']
        for scenario in SCENARIOS:
            r=replay(entry(final,threshold),final,p,books,f'final_net{threshold}_{p["id"]}',TEST,scenario)
            r.update(threshold=threshold,role=c['role']);results.append(r)
            q=paired(entry(day22,threshold),day22,p,books,f'points22_net{threshold}_{p["id"]}',scenario)
            q.update(threshold=threshold,role=c['role']);pairs.append(q)
            print('FINAL',threshold,c['role'],scenario,r['entries_by_day'],r['net_cny'],r['reversal_exits'],flush=True)
    csv(OUT/'final_results.csv',pd.DataFrame(results));csv(OUT/'paired_78_36_results.csv',pd.DataFrame(pairs))
    for path,h in plan['inputs'].items():assert digest(Path(path))==h,path
    dump(OUT/'completion.json',dict(passed=True,account_replays=len(sweep)+len(stress)+len(results),
        paired_replays=len(pairs),official=selection['official'],independent_replays=True,history_unchanged=True))
    print('DONE',OUT,flush=True)

if __name__=='__main__':main()
