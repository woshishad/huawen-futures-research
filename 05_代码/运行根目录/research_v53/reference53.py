"""Independent open-ended resolver used by the audit."""
from common53 import *

def one_open(row,quotes,observations,side,p,ex,cost):
    times=quotes.ts_ns.to_numpy(np.int64);bid=np.rint(quotes.bid_price1.to_numpy()/old.TICK).astype(int);ask=np.rint(quotes.ask_price1.to_numpy()/old.TICK).astype(int)
    bv=quotes.bid_volume1.to_numpy(float);av=quotes.ask_volume1.to_numpy(float);t=int(row.ts_ns);delay=int(ex.latency*NS);expiry=t+delay+int(ex.entry_timeout*NS)
    inds=np.flatnonzero(times>=t+delay) if delay else np.flatnonzero(times>t);timely=len(inds)>0 and times[inds[0]]<=expiry
    q=dict(filled=False,entry_state='cancelled' if timely else 'timeout',occupied_ns=int(times[inds[0]]) if timely else expiry)
    if not timely:return q
    e=int(inds[0]);sign=1 if side=='long' else -1
    if row.spread>ex.max_spread+1e-6 or row.close_ns-t<=20*NS or ask[e]-bid[e]>ex.max_spread or min(bv[e],av[e])<1:return q
    opening=int(ask[e] if sign==1 else bid[e]);mark=bid if sign==1 else ask;total=cost.fee+cost.slippage
    deadline=min(int(row.close_ns)-2*NS,int(times[-1]));end=int(np.searchsorted(times,deadline,side='left'));end=max(end,min(len(times),e+1))
    cash=sign*(mark[e:end]-opening)*100-total;initial=float(cash[0]);peak=np.maximum.accumulate(cash)
    hit_stop=np.flatnonzero(cash<=-p['stop']*100);trigger=int(times[e+int(hit_stop[0])]) if len(hit_stop) else deadline;reason='止损' if len(hit_stop) else '交易时段结束'
    prediction=None;confirmation=None;opposite=np.nan
    if p.get('reverse'):
        ot=observations.ts_ns.to_numpy(np.int64);a=int(np.searchsorted(ot,times[e],side='right'));b=int(np.searchsorted(ot,trigger));start=None;last=None;count=0
        for r in observations.iloc[a:b][OBS_COLS].itertuples(index=False):
            now=int(r.ts_ns);k=int(np.searchsorted(times,now,side='right'))-1
            if k<e or k>=end or now-int(times[k])>int(p['quote_fresh']*NS):start=None;last=None;count=0;continue
            if last is not None and now-last>int(p['max_gap']*NS):start=None;last=None;count=0
            prob=float(r.p_down if sign==1 else r.p_up)
            if prob<=p['probability']:start=None;last=None;count=0;continue
            if start is None:start=now
            last=now;count+=1;cur=float(cash[k-e]);pk=float(peak[k-e])
            loss=p.get('state',False) and cur<=-p['loss_cny'] and initial-cur>=p['deterioration_cny']
            profit=p.get('state',False) and pk>=p['profit_arm_cny'] and pk-cur>=p['giveback_cny']
            if count<p['min_count'] or now-start<int(p['confirm']*NS) or not (not p.get('state',False) or loss or profit):continue
            prediction=now;confirmation=start;opposite=prob;trigger=now;reason='连续反向减亏' if loss else '连续反向护盈' if profit else '连续反向确认';break
    exits=np.flatnonzero(times>=trigger+delay) if delay else np.flatnonzero(times>trigger)
    q.update(filled=True,entry_state='filled',entry_ns=int(times[e]),entry_price=opening*old.TICK,trigger_ns=trigger,reason=reason,
        prediction_ns=prediction,confirmation_start_ns=confirmation,exit_opposite_probability=opposite,session_clipped=True)
    if not len(exits):return q
    x=int(exits[0]);closing=int(mark[x]);path=[0.]
    for k in range(e,x+1):path.append(sign*(int(mark[k])-opening)*100-total)
    running=0.;dd=0.
    for value in path:running=max(running,value);dd=max(dd,running-value)
    q.update(exit_ns=int(times[x]),exit_price=closing*old.TICK,gross_cny=sign*(closing-opening)*100,
        fee_cny=cost.fee,slippage_cny=cost.slippage,net_cny=path[-1],path_min=min(path),path_max=max(path),path_drawdown=dd,
        max_quote_gap=float(np.diff(times[e:x+1]).max()/NS) if x>e else 0.)
    return q
