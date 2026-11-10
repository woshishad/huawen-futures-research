"""Event-time factor exits: observed evidence then delayed opposing-quote fills."""
from common24 import *
from execution20 import TRADE_COLUMNS

def factor_trigger(row,arrays,side,policy,observations,entry,opening,fee,deadline):
    if policy['mode']=='base':return None
    qt,bid,ask,_,_=arrays;sign=1 if side=='long' else -1
    f=observations
    times=f.ts_ns.to_numpy(np.int64)
    lo,hi=np.searchsorted(times,[qt[entry],deadline],side='right')
    starts={};last=None
    for r in f.iloc[lo:hi].itertuples(index=False):
        t=int(r.ts_ns)
        if t>=deadline:break
        q=int(np.searchsorted(qt,t,side='right')-1)
        if q<entry or t-int(qt[q])>1_000_000_000:
            starts={};last=None;continue
        if last is None or t-last>1_000_000_000:starts={}
        last=t
        own=r.p_up if sign==1 else r.p_down;other=r.p_down if sign==1 else r.p_up
        pressure=sign*r.ofi1_3s<0 and sign*r.weighted_imbalance<-.1 and sign*r.micro_offset<0
        adverse={'方向衰减':own<.33 or other-own>=.1,'盘口反转':pressure,
                 '动量停滞':t-int(qt[entry])>=15_000_000_000 and sign*r.momentum_3s<=0 and own<.4}
        for name,hit in adverse.items():
            if not hit:starts.pop(name,None)
            else:
                starts.setdefault(name,t)
                if t-starts[name]>=int(policy['confirm']*1e9):return t,name,t
        marks=(bid[entry:q+1]-EX.slip_ticks if sign==1 else ask[entry:q+1]+EX.slip_ticks)
        net=sign*(marks-opening)-fee/TICK_VALUE
        if net.max()>=.2 and net.max()-net[-1]>=1. and (other>own or pressure):
            return t,'盈利回撤保护',t
    return None

def resolve(row,arrays,side,policy,observations,ex=EX,extra_fee=0.):
    qt,bid,ask,bv,av=arrays;t=int(row.ts_ns);delay=int(ex.latency*1e9)
    e=int(np.searchsorted(qt,t+delay,side='left' if delay else 'right'));expires=t+delay+int(ex.entry_timeout*1e9)
    timely=e<len(qt) and qt[e]<=expires
    filled=timely and row.spread<=ex.max_spread+1e-6 and row.close_ns-t>20_000_000_000 and ask[e]-bid[e]<=ex.max_spread and min(bv[e],av[e])>=1
    result=dict(filled=bool(filled),entry_state='filled' if filled else 'cancelled' if timely else 'timeout',
        occupied_ns=int(qt[e]) if timely else expires,entry_ns=None,exit_ns=None,trigger_ns=None,net_cny=0.,reason='cancelled',factor_ns=None)
    if not filled:return result
    sign=1 if side=='long' else -1;opening=ask[e]+ex.slip_ticks if sign==1 else bid[e]-ex.slip_ticks
    fee=sum(FEES.round_trip(row.trade_date,row.trade_date))+extra_fee
    nominal=t+int(policy['horizon']*1e9);deadline=min(nominal,int(row.close_ns)-2_000_000_000)
    trigger=deadline;reason='时段结束' if deadline<nominal else '到期'
    end=int(np.searchsorted(qt,deadline))
    marks=bid[e:end]-ex.slip_ticks if sign==1 else ask[e:end]+ex.slip_ticks
    net=sign*(marks-opening)-fee/TICK_VALUE
    hits=np.flatnonzero((net<=-policy['stop'])|(net>=policy['take']))
    if len(hits):
        k=int(hits[0]);trigger=int(qt[e+k]);reason='止损' if net[k]<=-policy['stop'] else '止盈'
    # Pass execution slippage explicitly for stress scenarios; factor marks use same quotes.
    factor=factor_trigger_with_execution(row,arrays,side,policy,observations,e,opening,fee,trigger,ex)
    if factor is not None and factor[0]<trigger:trigger,reason,result['factor_ns']=factor
    x=int(np.searchsorted(qt,trigger+delay,side='left' if delay else 'right'))
    result.update(entry_ns=int(qt[e]),entry_price=float(opening*TICK),trigger_ns=trigger,fee_cny=fee,
        reason=reason,session_clipped=bool(deadline<nominal),net_cny=np.nan)
    if x>=len(qt):return result
    closing=bid[x]-ex.slip_ticks if sign==1 else ask[x]+ex.slip_ticks
    heldmarks=bid[e:x+1]-ex.slip_ticks if sign==1 else ask[e:x+1]+ex.slip_ticks
    path=np.r_[0.,sign*(heldmarks-opening)*TICK_VALUE-fee]
    result.update(exit_ns=int(qt[x]),exit_price=float(closing*TICK),net_cny=float(path[-1]),path_min=float(path.min()),
        path_max=float(path.max()),path_drawdown=float((np.maximum.accumulate(path)-path).max()),
        max_quote_gap=float(np.diff(qt[e:x+1]).max()/1e9) if x>e else 0.)
    return result

def factor_trigger_with_execution(row,arrays,side,policy,observations,entry,opening,fee,deadline,ex):
    # factor_trigger's marks include the standard one-tick close cost. Shift the quote
    # arrays by the additional stress cost, preserving timestamps and spread metadata.
    if ex.slip_ticks==EX.slip_ticks:return factor_trigger(row,arrays,side,policy,observations,entry,opening,fee,deadline)
    qt,bid,ask,bv,av=arrays;extra=ex.slip_ticks-EX.slip_ticks
    return factor_trigger(row,(qt,bid-extra,ask+extra,bv,av),side,policy,observations,entry,opening,fee,deadline)

def simulate(scores,policy,books,observations,ex=EX,extra_fee=0.):
    cache={};obs={sid:g for sid,g in observations.groupby('session_id',sort=False)}
    rows=[];pnl={};counts={};stopped=set();occupied=-1
    audit=dict(signals=0,entry_timeout=0,entry_spread_cancel=0,late_exits=0,unresolved_positions=0,daily_blocks=0)
    assert scores.ts_ns.is_unique and np.isfinite(scores[['pred_long','pred_short']]).all().all()
    for r in scores.sort_values('ts_ns').itertuples(index=False):
        t=int(r.ts_ns);day=r.trade_date
        if max(r.pred_long,r.pred_short)<=0 or t<=occupied or r.spread>ex.max_spread+1e-6 or r.close_ns-t<=20_000_000_000:continue
        if day in stopped or pnl.get(day,0)<=-ex.daily_loss or counts.get(day,0)>=ex.daily_limit:
            audit['daily_blocks']+=1;continue
        audit['signals']+=1;side='long' if r.pred_long>=r.pred_short else 'short'
        if r.session_id not in cache:cache[r.session_id]=book_arrays(books[r.session_id])
        q=resolve(r,cache[r.session_id],side,policy,obs[r.session_id],ex,extra_fee)
        if not q['filled']:
            audit['entry_timeout' if q['entry_state']=='timeout' else 'entry_spread_cancel']+=1;occupied=int(q['occupied_ns']);continue
        if q['exit_ns'] is None:audit['unresolved_positions']+=1;break
        if pnl.get(day,0)+q['path_min']<=-ex.daily_loss:stopped.add(day)
        late=q['exit_ns']-q['trigger_ns']-int(ex.latency*1e9)>2_000_000_000;audit['late_exits']+=int(late)
        rows.append(dict(trade_date=day,session_id=r.session_id,decision_ns=t,entry_ns=q['entry_ns'],exit_ns=q['exit_ns'],trigger_ns=q['trigger_ns'],
            direction=1 if side=='long' else -1,entry_price=q['entry_price'],exit_price=q['exit_price'],gross_cny=q['net_cny']+q['fee_cny'],fee_cny=q['fee_cny'],
            net_cny=q['net_cny'],holding_seconds=(q['exit_ns']-q['entry_ns'])/1e9,decision_to_exit_seconds=(q['exit_ns']-t)/1e9,
            path_min=q['path_min'],path_max=q['path_max'],path_drawdown=q['path_drawdown'],late_exit=bool(late),exit_reason=q['reason'],
            horizon=policy['horizon'],entry_score=max(r.pred_long,r.pred_short),session_clipped=q['session_clipped'],max_quote_gap=q['max_quote_gap'],
            account_fee_confirmed=FEES.account_confirmed,factor_ns=q['factor_ns']))
        pnl[day]=pnl.get(day,0)+q['net_cny'];counts[day]=counts.get(day,0)+1;occupied=q['exit_ns']+int(ex.cooldown*1e9)
    result=pd.DataFrame(rows,columns=TRADE_COLUMNS+['factor_ns'])
    result['factor_ns']=pd.array([r['factor_ns'] for r in rows],dtype='Int64')
    return result,audit
