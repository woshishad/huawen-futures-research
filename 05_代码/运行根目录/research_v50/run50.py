"""Finite training-only exit sweep, exact-entry comparison, then frozen replay."""
from common50 import *

def stats(t):
    n=len(t);net=t.net_cny.to_numpy(float);wins=net[net>0];losses=net[net<0]
    avgwin=float(wins.mean()) if len(wins) else None;avgloss=float(-losses.mean()) if len(losses) else None
    return dict(trades=n,net_cny=float(net.sum()),net_per_lot=float(net.mean()) if n else None,
                wins=len(wins),losses=len(losses),win_rate=len(wins)/n if n else None,
                average_win=avgwin,average_loss=avgloss,profit_factor=float(wins.sum()/-losses.sum()) if len(losses) else None,
                break_even_win_rate=avgloss/(avgwin+avgloss) if avgwin is not None and avgloss is not None else None,
                max_loss=float(-net.min()) if n and net.min()<0 else 0.,
                mean_hold_s=float(t.holding_seconds.mean()) if n else None,
                gapped_trades=int(t.max_quote_gap.gt(2).sum()),late_exits=int(t.late_exit.sum()))

def replay(scores,policy,books,tag,dates,scenario='base',full_audit=True,observations=None,destination=OUT):
    ex,cost=old.scenarios(SCENARIOS[scenario]);p=effective(policy)
    t,a=execution.simulate(scores,p,books,observations,ex,cost)
    if full_audit:
        ref,ra=independent.replay(scores,books,observations,p,ex,cost)
        if len(t) or len(ref):exact_trades(t,ref)
        assert a==ra
    assert a['unresolved_positions']==0
    daily,curve,dd=ledger(t,books,dates,scenario);assert curve.positions.max()<=1
    if len(t):assert (t.entry_ns.to_numpy()[1:]>t.exit_ns.to_numpy()[:-1]+int(ex.cooldown*NS)).all()
    stem=f'{tag}_{scenario}';t.to_parquet(destination/'runs'/f'{stem}_trades.parquet',index=False)
    csv(destination/'runs'/f'{stem}_daily.csv',daily)
    if not tag.startswith('sweep_'):curve.to_parquet(destination/'runs'/f'{stem}_curve.parquet',index=False)
    # Daily peak resets are used only for selection; full-period DD is separately reported.
    score=float(daily.net_cny.min())+.25*float(t.net_cny.sum())-.25*float(daily.mtm_drawdown.max())
    r=dict(id=tag,policy=policy['id'],family=policy['family'],scenario=scenario,dates=dates,
           **stats(t),entries_by_day='/'.join(daily.entries.astype(str)),mtm_drawdown=dd,
           min_day_net=float(daily.net_cny.min()),min_day_trades=int(daily.entries.min()),
           max_day_mtmdd=float(daily.mtm_drawdown.max()),active_both=bool((daily.entries>=3).all()),
           score=score,audit=a,independent_matched=full_audit,ledger_points=len(curve))
    dump(destination/'runs'/f'{stem}.json',r)
    return r

def paired(scores,policy,books,tag,scenario='base',observations=None,destination=OUT):
    ex,cost=old.scenarios(SCENARIOS[scenario]);p=effective(policy);rows=[];cache={}
    positive=scores[scores[['pred_long','pred_short']].max(axis=1)>0]
    obs={} if observations is None else {sid:g for sid,g in observations.groupby('session_id',sort=False)}
    for r in positive.itertuples(index=False):
        if r.session_id not in cache:cache[r.session_id]=old.book_arrays(books[r.session_id])
        side='long' if r.pred_long>=r.pred_short else 'short'
        q=execution.resolve(r,cache[r.session_id],side,p,obs.get(r.session_id),ex,cost)
        reference=independent.independent_one(r,books[r.session_id],obs.get(r.session_id),side,p,ex,cost)
        assert q['filled']==reference['filled']
        row=dict(decision_ns=int(r.ts_ns),day=r.trade_date,session_id=r.session_id,side=side,
                 filled=q['filled'],entry_state=q['entry_state'],entry_ns=int(q['entry_ns']) if q['filled'] else -1,
                 exit_ns=int(q['exit_ns']) if q['exit_ns'] is not None else -1,net_cny=float(q['net_cny']),
                 exit_reason=q.get('reason','not_filled'),holding_seconds=(q['exit_ns']-q['entry_ns'])/NS if q['filled'] else np.nan,
                 max_quote_gap=q.get('max_quote_gap',np.nan),late_exit=bool(q['filled'] and q['exit_ns']-q['trigger_ns']-int(ex.latency*NS)>2*NS))
        if q['filled']:
            assert q['exit_ns']==reference['exit_ns'] and q['entry_ns']==reference['entry_ns']
            np.testing.assert_allclose(q['net_cny'],reference['net_cny'],rtol=0,atol=1e-8)
        rows.append(row)
    detail=pd.DataFrame(rows);detail.to_parquet(destination/'paired'/f'{tag}_{scenario}.parquet',index=False)
    filled=detail[detail.filled];result=dict(id=tag,policy=policy['id'],family=policy['family'],scenario=scenario,
        candidates=len(detail),cancelled=int((~detail.filled).sum()),**stats(filled),
        descriptive_only='Isolated overlapping entries. Sum is not realizable portfolio P&L.')
    dump(destination/'paired'/f'{tag}_{scenario}.json',result)
    return result

def main():
    plan=freeze();books=joblib.load(ROOT/OLD['books_path']);grid=policies()
    internal=pd.concat([frame(day) for day in INTERNAL],ignore_index=True)
    allscores={threshold:entry(internal,threshold) for threshold in [0,50]}
    sweep=[]
    for threshold,scores in allscores.items():
        for i,p in enumerate(grid):
            tag=f'sweep_net{threshold}_{p["id"]}'
            r=replay(scores,p,books,tag,INTERNAL);r['threshold']=threshold;sweep.append(r)
            if i%12==0:print('SWEEP',threshold,i+1,len(grid),r['net_cny'],flush=True)
    ranked=pd.DataFrame(sweep).sort_values(['active_both','score','trades','id'],ascending=[False,False,True,True])
    csv(OUT/'training_exit_ranking.csv',ranked)
    selected=[]
    for _,r in ranked.groupby(['threshold','family'],sort=False).head(1).iterrows():
        selected.append(dict(threshold=int(r.threshold),policy=next(p for p in grid if p['id']==r.policy),internal_run=r.id))
    chosen=next(c for c in selected if c['internal_run']==ranked[ranked.family.ne('original')].iloc[0].id)
    stress=[]
    for c in selected:
        for scenario in ['slip1','latency500']:
            r=replay(allscores[c['threshold']],c['policy'],books,c['internal_run'],INTERNAL,scenario)
            r['threshold']=c['threshold'];stress.append(r)
    csv(OUT/'internal_selected_stress.csv',pd.DataFrame(stress))
    official='cash'
    for c in selected:
        r=next(r for r in sweep if r['id']==c['internal_run'])
        st=[r for r in stress if r['id']==c['internal_run']]
        if r['min_day_trades']>=3 and r['min_day_net']>0 and all(r['net_cny']>0 for r in st):
            official=c['internal_run'];break
    selection=dict(selected=selected,diagnostic=chosen,official=official,selection_dates=INTERNAL,test_dates=TEST,
                   time_ns=time.time_ns(),test_outcomes_used=False,plan_hash=digest(OUT/'plan.json'))
    dump(OUT/'selection_frozen.json',selection)
    print('FROZEN',chosen,'official',official,flush=True)
    # Show the exact78/36 points under representative fixed exits and selected variants.
    day22=frame('2026-06-22');paired_rows=[]
    for threshold in [0,50]:
        score=entry(day22,threshold)
        assert int(score[['pred_long','pred_short']].max(axis=1).gt(0).sum())==(78 if threshold==0 else 36)
        benchmark=[grid[0],next(p for p in grid if p['family']=='first_positive' and p['stop'] is None and p['horizon']==120),
                   next(p for p in grid if p['family']=='first_positive' and p['stop']==1000 and p['horizon']==120)]
        benchmark += [c['policy'] for c in selected if c['threshold']==threshold]
        unique={p['id']:p for p in benchmark}
        for p in unique.values():
            for scenario in SCENARIOS:
                r=paired(score,p,books,f'points22_net{threshold}_{p["id"]}',scenario)
                r['threshold']=threshold;paired_rows.append(r)
    csv(OUT/'paired_78_36_results.csv',pd.DataFrame(paired_rows))
    final=frame('final');results=[]
    for c in selected:
        scores=entry(final,c['threshold']);p=c['policy']
        for scenario in SCENARIOS:
            r=replay(scores,p,books,f'final_net{c["threshold"]}_{p["id"]}',TEST,scenario)
            r['threshold']=c['threshold'];results.append(r)
            print('FINAL',c['threshold'],p['family'],scenario,r['entries_by_day'],r['net_cny'],flush=True)
    csv(OUT/'final_results.csv',pd.DataFrame(results))
    baseline=next(r for r in results if r['threshold']==50 and r['family']=='original' and r['scenario']=='base')
    actual=pd.read_parquet(OUT/'runs'/f'{baseline["id"]}_base_trades.parquet')
    expected=pd.read_parquet(V49/'runs/final_selected_matched_base_trades.parquet');exact_trades(actual,expected)
    for p,h in plan['inputs'].items():assert digest(Path(p))==h,p
    dump(OUT/'completion.json',dict(passed=True,official=official,selected=chosen,
        account_replays=len(sweep)+len(stress)+len(results),paired_replays=len(paired_rows),
        independent_account_replays=True,independent_paired_replays=True,original_control_exact=True,
        history_unchanged=True,train_dates=TRAIN,test_dates=TEST))
    print('DONE',OUT,flush=True)

if __name__=='__main__':main()
