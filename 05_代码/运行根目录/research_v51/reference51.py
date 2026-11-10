"""Independent ordered-event implementation. Does not call the primary resolver."""
from common51 import *

def one(row, quotes, observations, side, p, ex, cost):
    times=quotes.ts_ns.to_numpy(np.int64)
    bid=np.rint(quotes.bid_price1.to_numpy()/old.TICK).astype(int)
    ask=np.rint(quotes.ask_price1.to_numpy()/old.TICK).astype(int)
    t=int(row.ts_ns);delay=int(ex.latency*NS);expiry=t+delay+int(ex.entry_timeout*NS)
    candidates=np.flatnonzero(times>=t+delay) if delay else np.flatnonzero(times>t)
    timely=len(candidates)>0 and int(times[candidates[0]])<=expiry
    q=dict(filled=False,entry_state='cancelled' if timely else 'timeout',occupied_ns=int(times[candidates[0]]) if timely else expiry)
    if not timely:return q
    e=int(candidates[0]);sign=1 if side=='long' else -1
    if row.spread>ex.max_spread+1e-6 or row.close_ns-t<=20*NS:return q
    if ask[e]-bid[e]>ex.max_spread or min(quotes.bid_volume1.iloc[e],quotes.ask_volume1.iloc[e])<1:return q
    opening=int(ask[e] if sign==1 else bid[e]);total=cost.open_cny+cost.close_cny+2*cost.slip_ticks*100
    initial=sign*(int(bid[e] if sign==1 else ask[e])-opening)*100-total
    nominal=t+int(p['horizon']*NS);deadline=min(nominal,int(row.close_ns)-2*NS)
    trigger=deadline;reason='时段结束' if deadline<nominal else '到期'
    prediction=None;confirmation=None;opposite=np.nan;current=initial;peak=initial;quote_stamp=None
    start=None;last=None;count=0
    events=[(int(times[k]),0,k) for k in range(e,int(np.searchsorted(times,deadline)))]
    if p['reverse']:
        ob=observations[(observations.ts_ns>times[e])&(observations.ts_ns<deadline)]
        events.extend((int(r.ts_ns),1,r) for r in ob[OBS_COLS].itertuples(index=False))
    events.sort(key=lambda v:(v[0],v[1]))
    for now,kind,value in events:
        if kind==0:
            mark=int(bid[value] if sign==1 else ask[value]);current=sign*(mark-opening)*100-total
            peak=max(peak,current);quote_stamp=now
            if current<=-p['stop']*100:trigger=now;reason='止损';break
            if p['take'] is not None and current>=p['take']*100:trigger=now;reason='止盈';break
            if p['arm'] is not None and peak>=p['arm']*100 and peak-current>=p['back']*100:trigger=now;reason='移动止盈';break
        else:
            if quote_stamp is None or now-quote_stamp>int(p['quote_fresh']*NS):start=None;last=None;count=0;continue
            if last is not None and now-last>int(p['max_gap']*NS):start=None;count=0
            prob=float(value.p_down if sign==1 else value.p_up)
            if prob<=p['probability']:start=None;last=None;count=0;continue
            if start is None:start=now
            last=now;count+=1
            if count<p['min_count'] or now-start<int(p['confirm']*NS):continue
            loss=profit=False
            if p['state']:
                loss=current<=-p['loss_cny'] and initial-current>=p['deterioration_cny']
                profit=peak>=p['profit_arm_cny'] and peak-current>=p['giveback_cny']
                if not (loss or profit):continue
                if p['require_book']:
                    adverse=[value.rule_weighted_imbalance<-.1 if sign==1 else value.rule_weighted_imbalance>.1,
                             value.rule_ofi_1s<0 if sign==1 else value.rule_ofi_1s>0,
                             value.rule_momentum_1s<0 if sign==1 else value.rule_momentum_1s>0]
                    if sum(adverse)<p['book_votes']:continue
            trigger=now;prediction=now;confirmation=start;opposite=prob
            reason='连续反向减亏' if loss else '连续反向护盈' if profit else '连续反向确认';break
    exits=np.flatnonzero(times>=trigger+delay) if delay else np.flatnonzero(times>trigger)
    q.update(filled=True,entry_state='filled',entry_ns=int(times[e]),entry_price=opening*.1,
        exit_ns=None,trigger_ns=trigger,reason=reason,prediction_ns=prediction,
        confirmation_start_ns=confirmation,exit_opposite_probability=opposite,session_clipped=deadline<nominal)
    if not len(exits):return q
    x=int(exits[0]);closing=int(bid[x] if sign==1 else ask[x]);path=[0.]
    for k in range(e,x+1):path.append(sign*(int(bid[k] if sign==1 else ask[k])-opening)*100-total)
    running=0.;dd=0.
    for cash in path:running=max(running,cash);dd=max(dd,running-cash)
    q.update(exit_ns=int(times[x]),exit_price=closing*.1,gross_cny=sign*(closing-opening)*100,
        fee_cny=cost.fee,slippage_cny=cost.slippage,net_cny=path[-1],path_min=min(path),path_max=max(path),
        path_drawdown=dd,max_quote_gap=float(np.diff(times[e:x+1]).max()/NS) if x>e else 0.)
    return q

def replay(scores, books, obs, policy, ex, cost):
    by_session={sid:g for sid,g in obs.groupby('session_id')}
    rows=[];occupied=-1;pnl={};counts={};stopped=set()
    audit=dict(signals=0,entry_timeout=0,entry_spread_cancel=0,late_exits=0,unresolved_positions=0,daily_blocks=0)
    for r in scores.sort_values('ts_ns').itertuples(index=False):
        t=int(r.ts_ns);day=r.trade_date
        if t<=occupied or max(r.pred_long,r.pred_short)<=0 or r.spread>ex.max_spread+1e-6 or r.close_ns-t<=20*NS:continue
        if day in stopped or pnl.get(day,0)<=-ex.daily_loss or counts.get(day,0)>=ex.daily_limit:audit['daily_blocks']+=1;continue
        audit['signals']+=1;side='long' if r.pred_long>=r.pred_short else 'short'
        q=one(r,books[r.session_id],by_session[r.session_id],side,policy,ex,cost)
        if not q['filled']:
            audit['entry_timeout' if q['entry_state']=='timeout' else 'entry_spread_cancel']+=1
            occupied=q['occupied_ns'];continue
        if q['exit_ns'] is None:audit['unresolved_positions']+=1;break
        if pnl.get(day,0)+q['path_min']<=-ex.daily_loss:stopped.add(day)
        late=q['exit_ns']-q['trigger_ns']-int(ex.latency*NS)>2*NS;audit['late_exits']+=int(late)
        rows.append(dict(q,decision_ns=t,direction=1 if side=='long' else -1,trade_date=day,
                         session_id=r.session_id,exit_reason=q['reason'],late_exit=late))
        pnl[day]=pnl.get(day,0)+q['net_cny'];counts[day]=counts.get(day,0)+1
        occupied=q['exit_ns']+int(ex.cooldown*NS)
    result=pd.DataFrame(rows)
    for col in ['prediction_ns','confirmation_start_ns']:
        if len(result):result[col]=pd.array([r[col] for r in rows],dtype='Int64')
    return result,audit
