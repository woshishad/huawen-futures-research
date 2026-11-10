"""Fractional slippage is a separate cash debit, never rounded into quote ticks."""
from common29 import *
from execution28 import prediction_trigger

COLUMNS=['trade_date','session_id','decision_ns','entry_ns','exit_ns','trigger_ns','direction',
    'entry_price','exit_price','effective_entry_price','effective_exit_price','gross_cny','fee_cny',
    'open_fee_cny','close_fee_cny','open_slippage_cny','close_slippage_cny','slippage_cny','net_cny',
    'holding_seconds','path_min','path_max','path_drawdown','max_quote_gap','late_exit','exit_reason',
    'horizon','entry_score','session_clipped','prediction_ns','exit_opposite_probability','confirmation_start_ns']


def resolve(row,arrays,side,policy,obs=None,ex=EX,cost=COST):
    qt,bid,ask,bv,av=arrays;t=int(row.ts_ns);delay=int(ex.latency*1e9)
    e=int(np.searchsorted(qt,t+delay,side='left' if delay else 'right'))
    expiry=t+delay+int(ex.entry_timeout*1e9)
    timely=e<len(qt) and qt[e]<=expiry
    known=row.spread<=ex.max_spread+1e-6 and row.close_ns-t>20_000_000_000
    filled=timely and known and ask[e]-bid[e]<=ex.max_spread and min(bv[e],av[e])>=1
    q=dict(filled=bool(filled),entry_state='filled' if filled else 'cancelled' if timely else 'timeout',
        occupied_ns=int(qt[e]) if timely else expiry,entry_ns=None,exit_ns=None,net_cny=0.)
    if not filled:return q
    sign=1 if side=='long' else -1;opening=int(ask[e] if sign==1 else bid[e])
    nominal=t+int(policy['horizon']*1e9);deadline=min(nominal,int(row.close_ns)-2_000_000_000)
    trigger=deadline;reason='时段结束' if deadline<nominal else '到期'
    end=int(np.searchsorted(qt,deadline,side='left'))
    marks=bid[e:end] if sign==1 else ask[e:end]
    net_cash=sign*(marks-opening)*TICK_VALUE-cost.fee-cost.slippage
    stops=net_cash<=-policy['stop']*TICK_VALUE
    takes=net_cash>=policy['take']*TICK_VALUE if policy['take'] is not None else np.zeros(len(marks),bool)
    trails=np.zeros(len(marks),bool)
    if policy['arm'] is not None and len(marks):
        peak=np.maximum.accumulate(net_cash)
        trails=(peak>=policy['arm']*TICK_VALUE)&(peak-net_cash>=policy['back']*TICK_VALUE)
    hits=np.flatnonzero(stops|takes|trails)
    if len(hits):
        k=int(hits[0]);trigger=int(qt[e+k]);reason='止损' if stops[k] else '止盈' if takes[k] else '移动止盈'
    hit=None
    if policy['reverse']:
        assert obs is not None
        hit=prediction_trigger(arrays,obs,int(qt[e]),trigger,side,policy['confirm'])
        if hit is not None:
            trigger=hit['ts_ns'];reason='预测反向' if policy['confirm']==0 else '预测反向确认'
    x=int(np.searchsorted(qt,trigger+delay,side='left' if delay else 'right'))
    q.update(entry_ns=int(qt[e]),entry_price=opening*TICK,trigger_ns=trigger,reason=reason,
        fee_cny=cost.fee,slippage_cny=cost.slippage,session_clipped=deadline<nominal,net_cny=np.nan,
        prediction_ns=hit['ts_ns'] if hit else None,exit_opposite_probability=hit['opposite_probability'] if hit else np.nan,
        confirmation_start_ns=hit['start_ns'] if hit else None)
    if x>=len(qt):return q
    closing=int(bid[x] if sign==1 else ask[x]);gross=sign*(closing-opening)*TICK_VALUE
    path_marks=bid[e:x+1] if sign==1 else ask[e:x+1]
    path=np.r_[0.,sign*(path_marks-opening)*TICK_VALUE-cost.slippage-cost.fee]
    q.update(exit_ns=int(qt[x]),exit_price=closing*TICK,gross_cny=float(gross),net_cny=float(path[-1]),
        effective_entry_price=(opening+sign*cost.slip_ticks)*TICK,
        effective_exit_price=(closing-sign*cost.slip_ticks)*TICK,
        open_fee_cny=cost.open_cny,close_fee_cny=cost.close_cny,open_slippage_cny=cost.slippage/2,
        close_slippage_cny=cost.slippage/2,path_min=float(path.min()),path_max=float(path.max()),
        path_drawdown=float((np.maximum.accumulate(path)-path).max()),
        max_quote_gap=float(np.diff(qt[e:x+1]).max()/1e9) if x>e else 0.)
    return q


def simulate(scores,policy,books,obs=None,ex=EX,cost=COST,resolver=resolve):
    cache={};by_session={} if obs is None else {sid:g for sid,g in obs.groupby('session_id',sort=False)}
    assert scores.ts_ns.is_unique and np.isfinite(scores[['pred_long','pred_short']]).all().all()
    if obs is not None:
        assert obs.ts_ns.is_unique and obs.ts_ns.is_monotonic_increasing
        probs=obs[['p_down','p_flat','p_up']].to_numpy()
        assert np.isfinite(probs).all() and (probs>=0).all() and (probs<=1).all()
        np.testing.assert_allclose(probs.sum(axis=1),1.,atol=1e-10)
    rows=[];pnl={};counts={};stopped=set();occupied=-1
    audit=dict(signals=0,entry_timeout=0,entry_spread_cancel=0,late_exits=0,unresolved_positions=0,daily_blocks=0)
    for r in scores.sort_values('ts_ns').itertuples(index=False):
        t=int(r.ts_ns);day=r.trade_date
        if max(r.pred_long,r.pred_short)<=0 or t<=occupied or r.spread>ex.max_spread+1e-6 or r.close_ns-t<=20_000_000_000:continue
        if day in stopped or pnl.get(day,0)<=-ex.daily_loss or counts.get(day,0)>=ex.daily_limit:
            audit['daily_blocks']+=1;continue
        audit['signals']+=1;side='long' if r.pred_long>=r.pred_short else 'short'
        if r.session_id not in cache:cache[r.session_id]=book_arrays(books[r.session_id])
        q=resolver(r,cache[r.session_id],side,policy,by_session.get(r.session_id),ex,cost)
        if not q['filled']:
            audit['entry_timeout' if q['entry_state']=='timeout' else 'entry_spread_cancel']+=1
            occupied=int(q['occupied_ns']);continue
        if q['exit_ns'] is None:audit['unresolved_positions']+=1;break
        if pnl.get(day,0)+q['path_min']<=-ex.daily_loss:stopped.add(day)
        late=q['exit_ns']-q['trigger_ns']-int(ex.latency*1e9)>2_000_000_000;audit['late_exits']+=int(late)
        item={col:q[col] for col in COLUMNS if col in q}
        item.update(trade_date=day,session_id=r.session_id,decision_ns=t,direction=1 if side=='long' else -1,
            holding_seconds=(q['exit_ns']-q['entry_ns'])/1e9,late_exit=bool(late),exit_reason=q['reason'],
            horizon=policy['horizon'],entry_score=max(r.pred_long,r.pred_short))
        rows.append(item);pnl[day]=pnl.get(day,0)+q['net_cny'];counts[day]=counts.get(day,0)+1
        occupied=q['exit_ns']+int(ex.cooldown*1e9)
    result=pd.DataFrame(rows,columns=COLUMNS)
    for col in ['prediction_ns','confirmation_start_ns']:result[col]=pd.array([r[col] for r in rows],dtype='Int64')
    return result,audit
