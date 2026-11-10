"""Open-ended causal resolver: price stop or confirmed state, then session boundary."""
from common53 import *

def resolve_open(row,arrays,side,policy,obs=None,ex=old.EX,cost=old.COST):
    qt,bid,ask,bv,av=arrays;t=int(row.ts_ns);delay=int(ex.latency*NS)
    e=int(np.searchsorted(qt,t+delay,side='left' if delay else 'right'))
    expiry=t+delay+int(ex.entry_timeout*NS);timely=e<len(qt) and qt[e]<=expiry
    known=row.spread<=ex.max_spread+1e-6 and row.close_ns-t>20*NS
    filled=timely and known and ask[e]-bid[e]<=ex.max_spread and min(bv[e],av[e])>=1
    q=dict(filled=bool(filled),entry_state='filled' if filled else 'cancelled' if timely else 'timeout',
           occupied_ns=int(qt[e]) if timely else expiry,entry_ns=None,exit_ns=None,net_cny=0.)
    q['monitor']=dict(observations=0,opposite_observations=0,single_blips_ignored=0,interrupted_streaks=0,
                      confirmed_observations=0,confirmed_state_held=0,confirmed_book_held=0)
    q['events']=[]
    if not filled:return q
    sign=1 if side=='long' else -1;opening=int(ask[e] if sign==1 else bid[e]);mark=bid if sign==1 else ask
    # The only finite boundary is the end of the current tradable session.
    deadline=min(int(row.close_ns)-2*NS,int(qt[-1]));end=int(np.searchsorted(qt,deadline,side='left'))
    if end<=e:end=min(len(qt),e+1)
    liquidation=sign*(mark[e:end]-opening)*old.TICK_VALUE-cost.fee-cost.slippage
    initial=float(liquidation[0]);peak=np.maximum.accumulate(liquidation)
    stop_hits=np.flatnonzero(liquidation<=-policy['stop']*old.TICK_VALUE)
    price_trigger=int(qt[e+int(stop_hits[0])]) if len(stop_hits) else deadline
    trigger=price_trigger;reason='止损' if len(stop_hits) else '交易时段结束';hit=None
    if policy.get('reverse'):
        assert obs is not None
        times=obs.ts_ns.to_numpy(np.int64);a=int(np.searchsorted(times,int(qt[e]),side='right'));b=int(np.searchsorted(times,price_trigger))
        start=None;last=None;count=0
        def reset():
            nonlocal start,last,count
            if count==1:q['monitor']['single_blips_ignored']+=1
            if count:q['monitor']['interrupted_streaks']+=1
            start=None;last=None;count=0
        for r in obs.iloc[a:b][OBS_COLS].itertuples(index=False):
            now=int(r.ts_ns);q['monitor']['observations']+=1
            k=int(np.searchsorted(qt,now,side='right'))-1
            if k<e or k>=end or now-int(qt[k])>int(policy['quote_fresh']*NS):reset();continue
            if last is not None and now-last>int(policy['max_gap']*NS):reset()
            opposite=float(r.p_down if sign==1 else r.p_up)
            if opposite<=policy['probability']:reset();continue
            q['monitor']['opposite_observations']+=1
            if start is None:start=now
            count+=1;last=now;current=float(liquidation[k-e]);past=float(peak[k-e])
            votes=int(sign*r.rule_weighted_imbalance<-.1)+int(sign*r.rule_ofi_1s<0)+int(sign*r.rule_momentum_1s<0)
            confirmed=count>=policy['min_count'] and now-start>=int(policy['confirm']*NS)
            loss=policy.get('state',False) and current<=-policy['loss_cny'] and initial-current>=policy['deterioration_cny']
            profit=policy.get('state',False) and past>=policy['profit_arm_cny'] and past-current>=policy['giveback_cny']
            state_ok=not policy.get('state',False) or loss or profit
            book_ok=not policy.get('state',False) or not policy.get('require_book',False) or votes>=policy['book_votes']
            event=dict(ts_ns=now,quote_ns=int(qt[k]),start_ns=start,count=count,duration_s=(now-start)/NS,
                opposite_probability=opposite,current_net=current,initial_net=initial,past_peak=past,giveback=past-current,
                deterioration=initial-current,book_votes=votes,confirmed=confirmed,loss_gate=bool(loss),profit_gate=bool(profit),
                state_ok=bool(state_ok),book_ok=bool(book_ok),exit_submitted=bool(confirmed and state_ok and book_ok))
            q['events'].append(event)
            if confirmed:
                q['monitor']['confirmed_observations']+=1;q['monitor']['confirmed_state_held']+=int(not state_ok)
                q['monitor']['confirmed_book_held']+=int(state_ok and not book_ok)
                if state_ok and book_ok:hit=event;break
        if hit is not None:
            trigger=hit['ts_ns'];reason='连续反向减亏' if hit['loss_gate'] else '连续反向护盈' if hit['profit_gate'] else '连续反向确认'
    x=int(np.searchsorted(qt,trigger+delay,side='left' if delay else 'right'))
    q.update(entry_ns=int(qt[e]),entry_price=opening*old.TICK,trigger_ns=int(trigger),reason=reason,
        fee_cny=cost.fee,slippage_cny=cost.slippage,session_clipped=True,net_cny=np.nan,
        prediction_ns=hit['ts_ns'] if hit is not None else None,
        exit_opposite_probability=hit['opposite_probability'] if hit is not None else np.nan,
        confirmation_start_ns=hit['start_ns'] if hit is not None else None,
        exit_state=hit if hit is not None else None)
    if x>=len(qt):return q
    closing=int(mark[x]);path=np.r_[0.,sign*(mark[e:x+1]-opening)*old.TICK_VALUE-cost.fee-cost.slippage]
    q.update(exit_ns=int(qt[x]),exit_price=closing*old.TICK,gross_cny=float(sign*(closing-opening)*old.TICK_VALUE),
        effective_entry_price=(opening+sign*cost.slip_ticks)*old.TICK,
        effective_exit_price=(closing-sign*cost.slip_ticks)*old.TICK,
        open_fee_cny=cost.open_cny,close_fee_cny=cost.close_cny,open_slippage_cny=cost.slip_ticks*old.TICK_VALUE,
        close_slippage_cny=cost.slip_ticks*old.TICK_VALUE,path_min=float(path.min()),path_max=float(path.max()),
        net_cny=float(path[-1]),path_drawdown=float((np.maximum.accumulate(path)-path).max()),
        max_quote_gap=float(np.diff(qt[e:x+1]).max()/NS) if x>e else 0.)
    return q
