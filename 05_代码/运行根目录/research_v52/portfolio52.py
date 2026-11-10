"""Ten-lot causal portfolio replay and an independent quote-level ledger."""
from common52 import *

TRADE_META=['trade_date','session_id','decision_ns','entry_ns','exit_ns','trigger_ns','direction',
    'entry_price','exit_price','gross_cny','fee_cny','slippage_cny','net_cny','holding_seconds',
    'path_min','path_max','path_drawdown','max_quote_gap','late_exit','exit_reason','horizon',
    'entry_score','session_clipped','prediction_ns','exit_opposite_probability','confirmation_start_ns']

def _side(row):
    return 'long' if row.pred_long>=row.pred_short else 'short'

def _mark(q, arrays, stamp):
    if q.get('entry_ns') is None:return 0.
    qt,bid,ask,_,_=arrays; k=int(np.searchsorted(qt,int(stamp),side='right'))-1
    e=int(np.searchsorted(qt,int(q['entry_ns'])))
    if k<e or k>=len(qt) or int(stamp)>=int(q['exit_ns']):return 0.
    sign=int(q['_direction']);opening=int(q['_opening']);mark=int(bid[k] if sign==1 else ask[k])
    return float(sign*(mark-opening)*old.TICK_VALUE-cost_for_q(q))

def cost_for_q(q):
    return float(q['_fee']+q['_slippage'])

def _counts(accepted,t):
    active=[];pending=[]
    for rec in accepted:
        q=rec['q']
        if not q.get('filled'):continue
        if int(q['entry_ns'])>t:pending.append(rec)
        elif int(q['exit_ns'])>t:active.append(rec)
    return active,pending

def _day_equity(accepted,books,day,t,cache):
    value=0.
    for rec in accepted:
        if rec['day']!=day or not rec['q'].get('filled'):continue
        q=rec['q'];
        if int(q['exit_ns'])<=t:value+=float(q['net_cny'])
        elif int(q['entry_ns'])<=t:
            sid=rec['sid'];
            if sid not in cache:cache[sid]=old.book_arrays(books[sid])
            value+=_mark(q,cache[sid],t)
    return float(value)

def _record(rec):
    q=rec['q'];row=rec['row'];t=int(row.ts_ns);delay=int(rec['ex'].latency*NS)
    out={c:q.get(c,np.nan) for c in TRADE_META}
    out.update(trade_date=rec['day'],session_id=rec['sid'],decision_ns=t,
        direction=rec['direction'],holding_seconds=(int(q['exit_ns'])-int(q['entry_ns']))/NS,
        late_exit=bool(int(q['exit_ns'])-int(q['trigger_ns'])-delay>2*NS),
        exit_reason=q.get('reason',''),horizon=rec['policy']['horizon'],entry_score=max(row.pred_long,row.pred_short))
    return out

def replay(scores,books,obs,policy,ex,cost,resolver,reference=False):
    """Admission is causal: capacity is checked before a new pending order is accepted."""
    bysid={sid:g for sid,g in obs.groupby('session_id',sort=False)} if obs is not None else {}
    cache={};accepted=[];rows=[];pnl_stopped=set();last_close=-1;daily_entries={}
    audit=dict(signals=0,entry_timeout=0,entry_spread_cancel=0,entry_capacity_block=0,
               entry_cooldown_block=0,daily_blocks=0,late_exits=0,unresolved_positions=0,
               max_positions=0,max_pending=0,max_total=0)
    for row in scores.sort_values('ts_ns').itertuples(index=False):
        t=int(row.ts_ns);day=row.trade_date
        if max(row.pred_long,row.pred_short)<=0 or row.spread>ex.max_spread+1e-6 or row.close_ns-t<=20*NS:continue
        # A close can enter cooldown only after its timestamp has actually arrived.
        closed_before=[int(rec['q']['exit_ns']) for rec in accepted if rec['q'].get('filled') and rec['q'].get('exit_ns') is not None and int(rec['q']['exit_ns'])<=t]
        if closed_before:last_close=max(last_close,max(closed_before))
        active,pending=_counts(accepted,t)
        audit['max_positions']=max(audit['max_positions'],len(active));audit['max_pending']=max(audit['max_pending'],len(pending));audit['max_total']=max(audit['max_total'],len(active)+len(pending))
        if len(active)+len(pending)>=MAX_POSITIONS:
            audit['entry_capacity_block']+=1;continue
        if t<=last_close+int(ex.cooldown*NS):
            audit['entry_cooldown_block']+=1;continue
        if day in pnl_stopped or daily_entries.get(day,0)>=DAILY_LIMIT:
            audit['daily_blocks']+=1;continue
        if _day_equity(accepted,books,day,t,cache)<=-ex.daily_loss:
            pnl_stopped.add(day);audit['daily_blocks']+=1;continue
        audit['signals']+=1;sid=row.session_id;side=_side(row)
        if sid not in cache:cache[sid]=old.book_arrays(books[sid])
        q=resolver(row,cache[sid],side,policy,bysid.get(sid),ex,cost)
        if not q.get('filled'):
            audit['entry_timeout' if q.get('entry_state')=='timeout' else 'entry_spread_cancel']+=1;continue
        # Reserve the slot at decision time; it remains pending until the delayed quote fill.
        q['_direction']=1 if side=='long' else -1;q['_opening']=int(cache[sid][2][np.searchsorted(cache[sid][0],q['entry_ns'])] if q['_direction']==1 else cache[sid][1][np.searchsorted(cache[sid][0],q['entry_ns'])])
        q['_fee']=cost.fee;q['_slippage']=cost.slippage
        rec=dict(q=q,row=row,day=day,sid=sid,direction=q['_direction'],policy=policy,ex=ex,cost=cost)
        accepted.append(rec);daily_entries[day]=daily_entries.get(day,0)+1
        if q.get('exit_ns') is None:audit['unresolved_positions']+=1;continue
        audit['late_exits']+=int(int(q['exit_ns'])-int(q['trigger_ns'])-int(ex.latency*NS)>2*NS)
        rows.append(_record(rec))
        # The daily stop is latched by realized/mark equity after this admitted trade's path.
        if _day_equity(accepted,books,day,int(q['exit_ns']),cache)<=-ex.daily_loss:pnl_stopped.add(day)
    result=typed(pd.DataFrame(rows))
    return result,audit,accepted

def primary_replay(scores,books,obs,policy,ex,cost):
    monitors=[];events=[]
    def resolver(row,arrays,side,p,observations,ex,cost):
        q=resolve(row,arrays,side,p,observations,ex,cost)
        if q.get('filled'):
            monitors.append(dict(decision_ns=int(row.ts_ns),**q.get('monitor',{})))
            events.extend(dict(decision_ns=int(row.ts_ns),**e) for e in q.get('events',[]))
        return q
    t,a,accepted=replay(scores,books,obs,policy,ex,cost,resolver)
    return t,a,accepted,pd.DataFrame(monitors),pd.DataFrame(events)

def independent_replay(scores,books,obs,policy,ex,cost):
    # The reference resolver has no access to the primary resolver or its event monitor.
    def resolver(row,arrays,side,p,observations,ex,cost):
        return reference_one(row,books[row.session_id],observations,side,p,ex,cost)
    return replay(scores,books,obs,policy,ex,cost,resolver,reference=True)

def typed(frame):
    for c in frame.columns:
        if c.endswith('_ns'):frame[c]=pd.array(frame[c],dtype='Int64')
    return frame

def ledger52(trades,books,dates,scenario):
    slip=1. if scenario=='slip1' else .5;delay=.5 if scenario=='latency500' else .1
    fee=20.;slipcash=2*slip*old.TICK_VALUE;cache={};all_curves=[];daily=[];cash=0.;peak=0.;full_dd=0.
    trades=trades.copy();
    if len(trades):
        trades['entry_ns']=pd.array(trades.entry_ns,dtype='Int64');trades['exit_ns']=pd.array(trades.exit_ns,dtype='Int64')
    for day in dates:
        start_cash=cash;day_peak=0.;day_dd=0.;day_entries=0
        sessions=sorted([sid for sid in books if sid.startswith(day)],key=lambda sid:int(books[sid].ts_ns.iloc[0]))
        for sid in sessions:
            book=books[sid];qt,bid,ask,bv,av=old.book_arrays(book);session=trades[trades.session_id.eq(sid)];session_start=float(cash)
            equity=np.full(len(qt),cash,dtype=float);positions=np.zeros(len(qt),dtype=int)
            for tr in session.itertuples(index=False):
                e=int(np.searchsorted(qt,int(tr.entry_ns)));x=int(np.searchsorted(qt,int(tr.exit_ns)))
                assert e<len(qt) and x<len(qt) and qt[e]==int(tr.entry_ns) and qt[x]==int(tr.exit_ns)
                assert int(tr.entry_ns)>=int(tr.decision_ns)+int(delay*NS) and int(tr.exit_ns)>=int(tr.trigger_ns)+int(delay*NS)
                sign=int(tr.direction);opening=int(ask[e] if sign==1 else bid[e]);mark=bid if sign==1 else ask
                np.testing.assert_allclose([tr.entry_price,tr.exit_price],[opening*old.TICK,mark[x]*old.TICK],atol=1e-7,rtol=0)
                np.testing.assert_allclose(tr.net_cny,sign*(mark[x]-opening)*old.TICK_VALUE-(fee+slipcash),atol=1e-7)
                assert np.isclose(tr.gross_cny-tr.fee_cny-tr.slippage_cny,tr.net_cny)
                # Mark-to-market includes both sides of fixed cost; realized after exit is the same value.
                path=sign*(mark[e:x+1]-opening)*old.TICK_VALUE-(fee+slipcash)
                equity[e:x]+=path[:-1];equity[x:]+=tr.net_cny
                positions[e:x]+=1;day_entries+=1
            assert positions.max(initial=0)<=MAX_POSITIONS
            cash=float(equity[-1]);assert np.isclose(cash,session.net_cny.sum()+session_start,atol=1e-7)
            dpeaks=np.maximum.accumulate(np.r_[day_peak,equity]);day_dd=max(day_dd,float((dpeaks[1:]-equity).max()));day_peak=float(dpeaks[-1])
            fpeaks=np.maximum.accumulate(np.r_[peak,equity]);full_dd=max(full_dd,float((fpeaks[1:]-equity).max()));peak=float(fpeaks[-1])
            all_curves.append(pd.DataFrame(dict(ts_ns=qt,trade_date=day,session_id=sid,equity_cny=equity,positions=positions)))
        daily.append(dict(day=day,entries=day_entries,net_cny=cash-start_cash,net_per_lot=(cash-start_cash)/day_entries if day_entries else None,mtm_drawdown=day_dd))
    if len(trades):assert np.isclose(cash,trades.net_cny.sum(),atol=1e-7)
    return pd.DataFrame(daily),pd.concat(all_curves,ignore_index=True),float(full_dd)

def stats52(t):
    n=len(t);net=t.net_cny.to_numpy(float) if n else np.array([]);win=net[net>0];loss=-net[net<0]
    return dict(trades=n,net_cny=float(net.sum()),net_per_lot=float(net.mean()) if n else None,wins=len(win),losses=len(loss),
        win_rate=len(win)/n if n else None,average_win=float(win.mean()) if len(win) else None,average_loss=float(loss.mean()) if len(loss) else None,
        profit_factor=float(win.sum()/loss.sum()) if len(loss) else None,break_even_win_rate=float(loss.mean()/(win.mean()+loss.mean())) if len(win) and len(loss) else None,
        max_loss=float(-net.min()) if n and net.min()<0 else 0.,mean_hold_s=float(t.holding_seconds.mean()) if n else None,
        gapped_trades=int(t.max_quote_gap.gt(2).sum()) if n else 0,late_exits=int(t.late_exit.sum()) if n else 0)
