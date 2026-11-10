"""Reuse price execution and add an earlier causal prediction-driven exit."""
from common28 import *
from execution20 import resolve as price_resolve,TRADE_COLUMNS


def prediction_trigger(arrays,observations,entry_ns,deadline,side,confirmation):
    times=observations.ts_ns.to_numpy(np.int64)
    lo,hi=np.searchsorted(times,[entry_ns,deadline],side='right')
    qt=arrays[0];start=None;last=None
    for r in observations.iloc[lo:hi].itertuples(index=False):
        t=int(r.ts_ns)
        if t>=deadline:break
        q=int(np.searchsorted(qt,t,side='right')-1)
        if q<0 or t-int(qt[q])>1_000_000_000:
            start=None;last=None;continue
        if last is None or t-last>1_000_000_000:start=None
        last=t
        opposite=float(r.p_down if side=='long' else r.p_up)
        if opposite<=.5:
            start=None;continue
        if start is None:start=t
        if t-start>=int(confirmation*1e9):return dict(ts_ns=t,opposite_probability=opposite,start_ns=start)
    return None


def resolve(row,arrays,side,policy,observations,ex=EX,extra_fee=0.):
    q=price_resolve(row,arrays,side,policy,ex,extra_fee)
    q.update(prediction_ns=None,exit_opposite_probability=None,confirmation_start_ns=None)
    if not q['filled'] or not policy['reverse']:return q
    hit=prediction_trigger(arrays,observations,q['entry_ns'],q['trigger_ns'],side,policy['confirm'])
    if hit is None:return q
    qt,bid,ask,_,_=arrays
    sign=1 if side=='long' else -1
    trigger=hit['ts_ns'];delay=int(ex.latency*1e9)
    x=int(np.searchsorted(qt,trigger+delay,side='left' if delay else 'right'))
    q.update(trigger_ns=trigger,reason='预测反向' if policy['confirm']==0 else '预测反向确认',
        prediction_ns=trigger,exit_opposite_probability=hit['opposite_probability'],confirmation_start_ns=hit['start_ns'],
        exit_ns=None,net_cny=np.nan)
    if x>=len(qt):return q
    e=int(np.searchsorted(qt,q['entry_ns']))
    opening=int(np.rint(q['entry_price']/TICK))
    closing=int(bid[x]-ex.slip_ticks if sign==1 else ask[x]+ex.slip_ticks)
    marks=bid[e:x+1]-ex.slip_ticks if sign==1 else ask[e:x+1]+ex.slip_ticks
    path=np.r_[0.,sign*(marks-opening)*TICK_VALUE-q['fee_cny']]
    q.update(exit_ns=int(qt[x]),exit_price=closing*TICK,net_cny=float(path[-1]),path_min=float(path.min()),
        path_max=float(path.max()),path_drawdown=float((np.maximum.accumulate(path)-path).max()),
        max_quote_gap=float(np.diff(qt[e:x+1]).max()/1e9) if x>e else 0.)
    return q


def simulate(scores,policy,books,observations,ex=EX,extra_fee=0.):
    cache={};obs={sid:g for sid,g in observations.groupby('session_id',sort=False)}
    rows=[];pnl={};counts={};stopped=set();occupied=-1
    audit=dict(signals=0,entry_timeout=0,entry_spread_cancel=0,late_exits=0,unresolved_positions=0,daily_blocks=0)
    assert scores.ts_ns.is_unique and observations.ts_ns.is_unique
    assert observations.ts_ns.is_monotonic_increasing
    probabilities=observations[['p_down','p_flat','p_up']].to_numpy()
    assert np.isfinite(probabilities).all() and (probabilities>=0).all() and (probabilities<=1).all()
    np.testing.assert_allclose(probabilities.sum(axis=1),1.,atol=1e-10)
    assert np.isfinite(scores[['pred_long','pred_short']]).all().all()
    for r in scores.sort_values('ts_ns').itertuples(index=False):
        t=int(r.ts_ns);day=r.trade_date
        if max(r.pred_long,r.pred_short)<=0 or t<=occupied or r.spread>ex.max_spread+1e-6 or r.close_ns-t<=20_000_000_000:continue
        if day in stopped or pnl.get(day,0)<=-ex.daily_loss or counts.get(day,0)>=ex.daily_limit:
            audit['daily_blocks']+=1;continue
        audit['signals']+=1;side='long' if r.pred_long>=r.pred_short else 'short'
        if r.session_id not in cache:cache[r.session_id]=book_arrays(books[r.session_id])
        q=resolve(r,cache[r.session_id],side,policy,obs[r.session_id],ex,extra_fee)
        if not q['filled']:
            audit['entry_timeout' if q['entry_state']=='timeout' else 'entry_spread_cancel']+=1
            occupied=int(q['occupied_ns']);continue
        if q['exit_ns'] is None:audit['unresolved_positions']+=1;break
        if pnl.get(day,0)+q['path_min']<=-ex.daily_loss:stopped.add(day)
        late=q['exit_ns']-q['trigger_ns']-int(ex.latency*1e9)>2_000_000_000;audit['late_exits']+=int(late)
        rows.append(dict(trade_date=day,session_id=r.session_id,decision_ns=t,entry_ns=q['entry_ns'],exit_ns=q['exit_ns'],trigger_ns=q['trigger_ns'],
            direction=1 if side=='long' else -1,entry_price=q['entry_price'],exit_price=q['exit_price'],gross_cny=q['net_cny']+q['fee_cny'],fee_cny=q['fee_cny'],
            net_cny=q['net_cny'],holding_seconds=(q['exit_ns']-q['entry_ns'])/1e9,decision_to_exit_seconds=(q['exit_ns']-t)/1e9,
            path_min=q['path_min'],path_max=q['path_max'],path_drawdown=q['path_drawdown'],late_exit=bool(late),exit_reason=q['reason'],
            horizon=policy['horizon'],entry_score=max(r.pred_long,r.pred_short),session_clipped=q['session_clipped'],max_quote_gap=q['max_quote_gap'],
            account_fee_confirmed=FEES.account_confirmed,prediction_ns=q['prediction_ns'],
            exit_opposite_probability=q['exit_opposite_probability'],confirmation_start_ns=q['confirmation_start_ns']))
        pnl[day]=pnl.get(day,0)+q['net_cny'];counts[day]=counts.get(day,0)+1
        occupied=q['exit_ns']+int(ex.cooldown*1e9)
    result=pd.DataFrame(rows,columns=TRADE_COLUMNS+['prediction_ns','exit_opposite_probability','confirmation_start_ns'])
    for col in ['prediction_ns','confirmation_start_ns']:
        result[col]=pd.array([r[col] for r in rows],dtype='Int64')
    return result,audit
