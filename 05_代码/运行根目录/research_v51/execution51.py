"""Vectorized price competition and strictly causal prediction/state transitions."""
from common51 import *

def resolve(row, arrays, side, policy, obs=None, ex=old.EX, cost=old.COST):
    # The existing resolver establishes entry and the first independent price/time exit.
    q = execution.resolve(row, arrays, side, dict(policy, reverse=False), None, ex, cost)
    q['monitor'] = dict(observations=0, opposite_observations=0, single_blips_ignored=0,
        interrupted_streaks=0, confirmed_observations=0, confirmed_state_held=0, confirmed_book_held=0)
    q['events'] = []
    if not q['filled'] or not policy['reverse']: return q
    assert obs is not None
    qt,bid,ask,_,_ = arrays
    sign = 1 if side=='long' else -1
    e=int(np.searchsorted(qt,q['entry_ns'])); limit=int(np.searchsorted(qt,q['trigger_ns']))
    opening=int(ask[e] if sign==1 else bid[e]); mark=bid if sign==1 else ask
    liquidation=sign*(mark[e:limit]-opening)*old.TICK_VALUE-cost.fee-cost.slippage
    if not len(liquidation): return q
    past_peak=np.maximum.accumulate(liquidation)
    initial=float(sign*(mark[e]-opening)*old.TICK_VALUE-cost.fee-cost.slippage)
    obs_times=obs.ts_ns.to_numpy(np.int64)
    a=np.searchsorted(obs_times,q['entry_ns'],side='right'); b=np.searchsorted(obs_times,q['trigger_ns'])
    start=None; last=None; count=0; hit=None
    def reset():
        nonlocal start,last,count
        if count==1:q['monitor']['single_blips_ignored']+=1
        if count:q['monitor']['interrupted_streaks']+=1
        start=None;last=None;count=0
    for r in obs.iloc[a:b][OBS_COLS].itertuples(index=False):
        now=int(r.ts_ns);q['monitor']['observations']+=1
        k=int(np.searchsorted(qt,now,side='right'))-1
        if k<e or now-int(qt[k])>int(policy['quote_fresh']*NS):reset();continue
        if last is not None and now-last>int(policy['max_gap']*NS):reset()
        opposite=float(r.p_down if sign==1 else r.p_up)
        if opposite<=policy['probability']:reset();continue
        q['monitor']['opposite_observations']+=1
        if start is None:start=now
        count+=1;last=now
        current=float(liquidation[k-e]);peak=float(past_peak[k-e])
        votes=int(sign*r.rule_weighted_imbalance<-.1)+int(sign*r.rule_ofi_1s<0)+int(sign*r.rule_momentum_1s<0)
        confirmed=count>=policy['min_count'] and now-start>=int(policy['confirm']*NS)
        loss=policy['state'] and current<=-policy['loss_cny'] and initial-current>=policy['deterioration_cny']
        profit=policy['state'] and peak>=policy['profit_arm_cny'] and peak-current>=policy['giveback_cny']
        state_ok=not policy['state'] or loss or profit
        book_ok=not policy['state'] or not policy['require_book'] or votes>=policy['book_votes']
        event=dict(ts_ns=now,quote_ns=int(qt[k]),start_ns=start,count=count,duration_s=(now-start)/NS,
                   opposite_probability=opposite,current_net=current,initial_net=initial,past_peak=peak,
                   giveback=peak-current,deterioration=initial-current,book_votes=votes,
                   confirmed=confirmed,loss_gate=bool(loss),profit_gate=bool(profit),
                   state_ok=bool(state_ok),book_ok=bool(book_ok),exit_submitted=bool(confirmed and state_ok and book_ok))
        q['events'].append(event)
        if confirmed:
            q['monitor']['confirmed_observations']+=1
            q['monitor']['confirmed_state_held']+=int(not state_ok)
            q['monitor']['confirmed_book_held']+=int(state_ok and not book_ok)
            if state_ok and book_ok:hit=event;break
    if hit is None:return q
    trigger=hit['ts_ns'];delay=int(ex.latency*NS)
    x=int(np.searchsorted(qt,trigger+delay,side='left' if delay else 'right'))
    q.update(trigger_ns=trigger,exit_ns=None,net_cny=np.nan,prediction_ns=trigger,
             confirmation_start_ns=hit['start_ns'],exit_opposite_probability=hit['opposite_probability'],
             reason='连续反向减亏' if hit['loss_gate'] else '连续反向护盈' if hit['profit_gate'] else '连续反向确认',
             exit_state=hit)
    if x>=len(qt):return q
    closing=int(mark[x]);path=np.r_[0.,sign*(mark[e:x+1]-opening)*old.TICK_VALUE-cost.fee-cost.slippage]
    q.update(exit_ns=int(qt[x]),exit_price=closing*old.TICK,gross_cny=float(sign*(closing-opening)*old.TICK_VALUE),
             net_cny=float(path[-1]),effective_exit_price=(closing-sign*cost.slip_ticks)*old.TICK,
             path_min=float(path.min()),path_max=float(path.max()),
             path_drawdown=float((np.maximum.accumulate(path)-path).max()),
             max_quote_gap=float(np.diff(qt[e:x+1]).max()/NS) if x>e else 0.)
    return q
