"""Independent event replay and cash-ledger verification for the cost change."""
from common29 import *


def independent_one(row,quotes,observations,side,policy,ex,cost):
    times=quotes.ts_ns.to_numpy(np.int64)
    bids=np.rint(quotes.bid_price1.to_numpy()/TICK).astype(int)
    asks=np.rint(quotes.ask_price1.to_numpy()/TICK).astype(int)
    t=int(row.ts_ns);delay=int(ex.latency*1e9)
    after=np.flatnonzero(times>=t+delay) if delay else np.flatnonzero(times>t)
    timely=len(after)>0 and times[after[0]]<=t+delay+int(ex.entry_timeout*1e9)
    q=dict(filled=False,entry_state='cancelled' if timely else 'timeout',occupied_ns=int(times[after[0]]) if timely else t+delay+int(ex.entry_timeout*1e9))
    if not timely:return q
    e=int(after[0]);sign=1 if side=='long' else -1
    if row.spread>ex.max_spread+1e-6 or row.close_ns-t<=20_000_000_000:return q
    if asks[e]-bids[e]>ex.max_spread or min(quotes.bid_volume1.iloc[e],quotes.ask_volume1.iloc[e])<1:return q
    opening=int(asks[e] if sign==1 else bids[e])
    nominal=t+int(policy['horizon']*1e9);deadline=min(nominal,int(row.close_ns)-2_000_000_000)
    trigger=deadline;reason='时段结束' if deadline<nominal else '到期'
    prediction=None;confirmation=None;last=None;opposite=np.nan;peak=None
    total_cost=cost.open_cny+cost.close_cny+2*cost.slip_ticks*TICK_VALUE
    events=[(int(times[k]),0,k) for k in range(e,len(times)) if times[k]<deadline]
    if policy['reverse']:
        obs=observations[(observations.ts_ns>times[e])&(observations.ts_ns<deadline)]
        events.extend((int(p.ts_ns),1,p) for p in obs.itertuples(index=False))
    events.sort(key=lambda item:(item[0],item[1]))
    for now,kind,value in events:
        if kind==0:
            closing=int(bids[value] if sign==1 else asks[value])
            floating=sign*(closing-opening)*TICK_VALUE-total_cost
            peak=floating if peak is None else max(peak,floating)
            stop=floating<=-policy['stop']*TICK_VALUE
            take=policy['take'] is not None and floating>=policy['take']*TICK_VALUE
            trail=policy['arm'] is not None and peak>=policy['arm']*TICK_VALUE and peak-floating>=policy['back']*TICK_VALUE
            if stop or take or trail:
                trigger=now;reason='止损' if stop else '止盈' if take else '移动止盈';break
        else:
            past=times[times<=now]
            if not len(past) or now-int(past[-1])>1_000_000_000:
                confirmation=None;last=None;continue
            if last is None or now-last>1_000_000_000:confirmation=None
            last=now;prob=float(value.p_down if sign==1 else value.p_up)
            if prob<=.5:confirmation=None;continue
            if confirmation is None:confirmation=now
            if now-confirmation>=int(policy['confirm']*1e9):
                trigger=now;prediction=now;opposite=prob
                reason='预测反向' if policy['confirm']==0 else '预测反向确认';break
    exits=np.flatnonzero(times>=trigger+delay) if delay else np.flatnonzero(times>trigger)
    q.update(filled=True,entry_state='filled',entry_ns=int(times[e]),entry_price=opening*TICK,
        exit_ns=None,trigger_ns=trigger,reason=reason,prediction_ns=prediction,exit_opposite_probability=opposite,
        confirmation_start_ns=confirmation if prediction is not None else None,session_clipped=deadline<nominal)
    if not len(exits):return q
    x=int(exits[0]);closing=int(bids[x] if sign==1 else asks[x])
    path=[0.]
    for k in range(e,x+1):
        mark=int(bids[k] if sign==1 else asks[k]);path.append(sign*(mark-opening)*TICK_VALUE-total_cost)
    running=0.;drawdown=0.
    for amount in path:
        running=max(running,amount);drawdown=max(drawdown,running-amount)
    q.update(exit_ns=int(times[x]),exit_price=closing*TICK,gross_cny=sign*(closing-opening)*TICK_VALUE,
        net_cny=path[-1],fee_cny=cost.open_cny+cost.close_cny,slippage_cny=2*cost.slip_ticks*TICK_VALUE,
        path_min=min(path),path_max=max(path),path_drawdown=drawdown,
        max_quote_gap=float(np.diff(times[e:x+1]).max()/1e9) if x>e else 0.)
    return q


def replay(scores,books,obs,policy,ex,cost):
    by_session={} if obs is None else {sid:g for sid,g in obs.groupby('session_id')}
    rows=[];occupied=-1;pnl={};counts={};stopped=set()
    audit=dict(signals=0,entry_timeout=0,entry_spread_cancel=0,late_exits=0,unresolved_positions=0,daily_blocks=0)
    for r in scores.sort_values('ts_ns').itertuples(index=False):
        t=int(r.ts_ns);day=r.trade_date
        if t<=occupied or max(r.pred_long,r.pred_short)<=0 or r.spread>ex.max_spread+1e-6 or r.close_ns-t<=20_000_000_000:continue
        if day in stopped or pnl.get(day,0)<=-ex.daily_loss or counts.get(day,0)>=ex.daily_limit:
            audit['daily_blocks']+=1;continue
        audit['signals']+=1;side='long' if r.pred_long>=r.pred_short else 'short'
        q=independent_one(r,books[r.session_id],by_session.get(r.session_id),side,policy,ex,cost)
        if not q['filled']:
            audit['entry_timeout' if q['entry_state']=='timeout' else 'entry_spread_cancel']+=1
            occupied=q['occupied_ns'];continue
        if q['exit_ns'] is None:audit['unresolved_positions']+=1;break
        if pnl.get(day,0)+q['path_min']<=-ex.daily_loss:stopped.add(day)
        late=q['exit_ns']-q['trigger_ns']-int(ex.latency*1e9)>2_000_000_000;audit['late_exits']+=int(late)
        fields=['entry_ns','exit_ns','trigger_ns','entry_price','exit_price','gross_cny','net_cny','fee_cny','slippage_cny',
            'path_min','path_max','path_drawdown','max_quote_gap','prediction_ns','exit_opposite_probability','confirmation_start_ns','session_clipped']
        item={key:q[key] for key in fields}
        item.update(decision_ns=t,direction=1 if side=='long' else -1,trade_date=day,session_id=r.session_id,
            exit_reason=q['reason'],late_exit=late)
        rows.append(item);pnl[day]=pnl.get(day,0)+q['net_cny'];counts[day]=counts.get(day,0)+1
        occupied=q['exit_ns']+int(ex.cooldown*1e9)
    result=pd.DataFrame(rows)
    for col in ['prediction_ns','confirmation_start_ns']:
        if len(result):result[col]=pd.array([r[col] for r in rows],dtype='Int64')
    return result,audit


def main():
    plan=freeze();books=joblib.load(ROOT/OLD['books_path']);n=0;cache={};forecasts={}
    records=pd.concat([pd.read_csv(OUT/f'strategy_results_{phase}.csv') for phase in [EARLY[-1],'final']])
    for r in records.itertuples(index=False):
        key=f'{r.source}_{r.model}_{r.variant}_{r.phase}'
        if key not in cache:
            cache[key]=pd.read_parquet(OUT/'signals'/f'{key}.parquet')
            pd.testing.assert_frame_equal(cache[key],signals(r.source,r.model,r.variant,r.phase))
        if r.model!='none' and (r.model,r.phase) not in forecasts:forecasts[r.model,r.phase]=forecast(r.model,r.phase)
        obs=forecasts.get((r.model,r.phase));ex,cost=scenarios(r.stress)
        actual,audit=replay(cache[key],books,obs,POLICIES[r.policy],ex,cost)
        saved=pd.read_csv(OUT/'trades'/f'{r.tag}.csv',dtype={'prediction_ns':'Int64','confirmation_start_ns':'Int64'})
        assert len(actual)==len(saved)==r.trades,r.tag
        if len(actual):
            pd.testing.assert_frame_equal(actual,saved[actual.columns],check_dtype=False,atol=1e-7,rtol=1e-12)
            np.testing.assert_allclose(saved.gross_cny-saved.fee_cny-saved.slippage_cny,saved.net_cny,atol=1e-7)
            np.testing.assert_allclose(saved.open_fee_cny,cost.open_cny);np.testing.assert_allclose(saved.close_fee_cny,cost.close_cny)
            np.testing.assert_allclose(saved.open_slippage_cny,cost.slip_ticks*TICK_VALUE)
            np.testing.assert_allclose(saved.close_slippage_cny,cost.slip_ticks*TICK_VALUE)
            for col in ['entry_price','exit_price']:np.testing.assert_allclose(saved[col]/TICK,np.rint(saved[col]/TICK),atol=1e-7)
            changed=saved[saved.prediction_ns.notna()]
            assert (changed.prediction_ns>changed.entry_ns).all() and (changed.exit_opposite_probability>.5).all()
        assert audit==read(OUT/'trades'/f'{r.tag}.json'),r.tag
        np.testing.assert_allclose(saved.net_cny.sum(),r.net_cny,atol=1e-7);n+=len(saved)
    pairs=pd.read_csv(OUT/'paired/individual.csv')
    for mid,g in pairs.groupby('model'):
        scores=signals('stack_rules',mid,'direction','final').set_index('ts_ns');obs=forecast(mid,'final')
        for r in g.itertuples(index=False):
            row=scores.loc[r.decision_ns].copy();row['ts_ns']=r.decision_ns
            q=independent_one(row,books[row.session_id],obs[obs.session_id.eq(row.session_id)],
                'long' if row.pred_long>=row.pred_short else 'short',POLICIES[r.new],EX,COST)
            assert q['entry_ns']==r.entry_ns and q['exit_ns']==r.new_exit_ns
            np.testing.assert_allclose(q['net_cny'],r.new_net,atol=1e-7)
    label_checks=0
    labels=pd.read_parquet(OUT/'labels/eight_second_final.parquet').set_index('ts_ns')
    template=signals('stack_rules','none','base','final')
    for row in template.iloc[np.unique(np.linspace(0,len(template)-1,201).astype(int))].itertuples(index=False):
        for side in SIDES:
            q=independent_one(row,books[row.session_id],None,side,POLICIES['fixed8'],EX,COST)
            saved=labels.loc[row.ts_ns]
            assert q['filled']==saved[f'filled_{side}']
            if q['filled']:
                assert q['exit_ns']==saved[f'exit_ns_{side}']
                np.testing.assert_allclose(q['net_cny']/TICK_VALUE,saved[f'net_{side}'],atol=1e-7)
            else:assert saved[f'net_{side}']==0
            label_checks+=1
    for name,h in {**plan['inputs'],**plan['protected']}.items():assert digest(WORKSPACE/name)==h,name
    result=dict(passed=True,strategy_replays=len(records),trade_records=n,paired_entries=len(pairs),
        protected_files=len(plan['protected']),cash_slippage_verified=True,label_side_checks=label_checks,independent_unseen=False)
    dump(OUT/'audit.json',result);print(result,flush=True)


if __name__=='__main__':main()
