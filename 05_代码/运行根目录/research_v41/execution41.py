"""One-lot orders, shared quote depth, daily budget and rolling value exits."""
import heapq
from common41 import np, pd, COST, EX, TICK_VALUE, book_arrays, NS
from execution37 import TRADE_COLS, CURVE_COLS


def prepare(pred, books):
    assert pred.ts_ns.is_unique and pred.ts_ns.is_monotonic_increasing
    p=pred[['p10_down','p10_flat','p10_up']].to_numpy(float)
    assert np.isfinite(p).all() and (p>=0).all()
    np.testing.assert_allclose(p.sum(1),1.,atol=1e-6)
    sessions=[]
    for sid,g in pred.groupby('session_id',sort=False):
        qt,bid,ask,bv,av=book_arrays(books[sid])
        sessions.append(dict(sid=sid,day=str(g.trade_date.iloc[0]),close=int(g.close_ns.iloc[0]),
            qt=qt,bid=bid,ask=ask,bv=bv.astype(int),av=av.astype(int),pt=g.ts_ns.to_numpy(np.int64),
            probs=g[['p10_down','p10_flat','p10_up']].to_numpy(float),spread=g.spread.to_numpy(float),
            entry_sign=g.entry_sign.to_numpy(int),
            carry=g[['carry10_long_bps','carry10_short_bps']].to_numpy(float)))
    return sessions


def simulate(sessions,policy,cap=10,cost=COST,latency=.1,trace=False):
    delay=int(round(latency*NS));opening=cost.open_cny+cost.slip_ticks*TICK_VALUE
    closing=cost.close_cny+cost.slip_ticks*TICK_VALUE;total=opening+closing
    trades=[];curve=[];daily=[];cash=0.;peak=0.;max_dd=0.;next_id=0
    counters=dict(qualified_signals=0,submitted_entries=0,filled_entries=0,capacity_blocks=0,
        stale_blocks=0,budget_blocks=0,spacing_blocks=0,entry_timeout=0,entry_spread_cancel=0,
        entry_depth_cancel=0,exit_depth_waits=0,reverse_triggers=0,failure_triggers=0,
        unresolved_positions=0,max_gross_lots=0,max_reserved_lots=0,hedged_quote_events=0)
    day=None;day_start=0.;day_peak=0.;day_dd=0.;day_trade_start=0;day_fills=0;last_order=-2**63
    for s in sessions:
        if s['day']!=day:
            if day is not None:
                daily.append(dict(day=day,net_cny=cash-day_start,mtm_drawdown=day_dd,trades=len(trades)-day_trade_start,entries=day_fills))
            day=s['day'];day_start=cash;day_peak=cash;day_dd=0.;day_trade_start=len(trades);day_fills=0;last_order=-2**63
        qt,bid,ask,bv,av=[s[k] for k in ['qt','bid','ask','bv','av']]
        pt,probs=s['pt'],s['probs'];signs=s['entry_sign']
        qualifies=(signs!=0)&(s['spread']<=EX.max_spread+1e-6)&(s['close']-pt>70*NS)
        if not qualifies.any():continue
        lots={};pending={};timers=[];qi=0;pi=0;last_q=-1
        def trigger(lot,now,reason,p=None,start=None):
            lot.update(trigger_ns=int(now),ready=int(now)+delay,exit_reason=reason,
                       prediction_ns=int(now) if p is not None else None,
                       opposite_probability=p,confirmation_start_ns=start)
            if reason=='reverse_confirm':counters['reverse_triggers']+=1
            if reason=='forecast_failed':counters['failure_triggers']+=1
        while qi<len(qt) or pi<len(pt) or timers:
            event=min((int(qt[qi]) if qi<len(qt) else 2**63-1,1,-1),
                      (int(pt[pi]) if pi<len(pt) else 2**63-1,2,-1),
                      timers[0] if timers else (2**63-1,9,-1))
            now,kind,ident=event
            if kind in [0,3]:
                heapq.heappop(timers)
                if kind==0:
                    lot=lots.get(ident)
                    if lot is not None and 'trigger_ns' not in lot:trigger(lot,now,'session_end' if lot['clipped'] else 'deadline')
                elif ident in pending:
                    del pending[ident];counters['entry_timeout']+=1
                continue
            if kind==1:
                last_q=qi;qi+=1
                if not lots and not pending and not trace:continue
                available={1:int(av[last_q]),-1:int(bv[last_q])}
                due=sorted((l for l in lots.values() if 'ready' in l and now>=l['ready'] and now>l['trigger_ns']),
                           key=lambda l:(l['trigger_ns'],l['lot_id']))
                for lot in due:
                    order_side=-lot['direction']
                    if available[order_side]<1:counters['exit_depth_waits']+=1;continue
                    available[order_side]-=1
                    price=int(bid[last_q] if lot['direction']==1 else ask[last_q])
                    gross=lot['direction']*(price-lot['entry_ticks'])*TICK_VALUE;cash+=gross-closing
                    row={k:lot.get(k) for k in TRADE_COLS}
                    row.update(exit_ns=now,exit_ticks=price,gross_cny=gross,open_fee_cny=cost.open_cny,
                        close_fee_cny=cost.close_cny,open_slippage_cny=cost.slip_ticks*TICK_VALUE,
                        close_slippage_cny=cost.slip_ticks*TICK_VALUE,fee_cny=cost.fee,slippage_cny=cost.slippage,
                        net_cny=gross-total,holding_seconds=(now-lot['entry_ns'])/NS,
                        decision_to_exit_seconds=(now-lot['decision_ns'])/NS,exit_delay_seconds=(now-lot['trigger_ns'])/NS)
                    trades.append(row);del lots[lot['lot_id']]
                for ident,order in list(pending.items()):
                    if now<order['ready'] or now<=order['decision_ns']:continue
                    del pending[ident]
                    if now>order['expiry']:counters['entry_timeout']+=1
                    elif ask[last_q]-bid[last_q]>EX.max_spread:counters['entry_spread_cancel']+=1
                    elif available[order['direction']]<1:counters['entry_depth_cancel']+=1
                    else:
                        available[order['direction']]-=1
                        order.update(entry_ns=now,entry_ticks=int(ask[last_q] if order['direction']==1 else bid[last_q]),
                                     peak=-float('inf'),reverse_start=None,failure_start=None,last_pred=None)
                        del order['ready'];lots[ident]=order;cash-=opening;day_fills+=1
                        counters['filled_entries']+=1;heapq.heappush(timers,(order['deadline_ns'],0,ident))
                for lot in lots.values():
                    mark=bid[last_q] if lot['direction']==1 else ask[last_q]
                    net=lot['direction']*(mark-lot['entry_ticks'])*TICK_VALUE-total;lot['peak']=max(lot['peak'],net)
                    if 'trigger_ns' in lot:continue
                    if policy['stop'] is not None and net<=-policy['stop']:trigger(lot,now,'stop_loss')
                    elif (lot.get('target_net') if policy.get('take_multiple') is not None else policy['take']) is not None and net>=(lot.get('target_net') if policy.get('take_multiple') is not None else policy['take']):trigger(lot,now,'take_profit')
                    elif policy.get('arm') is not None and lot['peak']>=policy['arm'] and lot['peak']-net>=policy['back']:trigger(lot,now,'trailing_stop')
                equity=cash;longs=sum(l['direction']==1 for l in lots.values());shorts=len(lots)-longs
                for lot in lots.values():
                    mark=bid[last_q] if lot['direction']==1 else ask[last_q]
                    equity+=lot['direction']*(mark-lot['entry_ticks'])*TICK_VALUE-closing
                peak=max(peak,equity);max_dd=max(max_dd,peak-equity)
                day_peak=max(day_peak,equity);day_dd=max(day_dd,day_peak-equity)
                counters['max_gross_lots']=max(counters['max_gross_lots'],len(lots))
                counters['hedged_quote_events']+=int(longs>0 and shorts>0)
                if trace:curve.append((now,day,equity,cash,longs,shorts,len(pending)))
            else:
                p=probs[pi];eligible=bool(qualifies[pi]);k=pi;pi+=1
                stale=last_q<0 or now-int(qt[last_q])>NS
                if policy['manage']!='price':
                    for lot in lots.values():
                        if 'trigger_ns' in lot or now<=lot['entry_ns']:continue
                        opposite=float(p[0] if lot['direction']==1 else p[2])
                        if stale or lot['last_pred'] is None or now-lot['last_pred']>NS:
                            lot['reverse_start']=None;lot['failure_start']=None
                        lot['last_pred']=now
                        reverse=not stale and opposite>.5
                        if reverse and lot['reverse_start'] is None:lot['reverse_start']=now
                        if not reverse:lot['reverse_start']=None
                        if reverse and now-lot['reverse_start']>=NS:
                            trigger(lot,now,'reverse_confirm',opposite,lot['reverse_start']);continue
                        if policy['manage']=='value':
                            mark=bid[last_q] if lot['direction']==1 else ask[last_q]
                            actual=lot['direction']*(mark-lot['entry_ticks'])
                            carry=s['carry'][k,0 if lot['direction']==1 else 1]
                            failed=not stale and now-lot['entry_ns']>=10*NS and actual<=0 and carry<=0
                            if failed and lot['failure_start'] is None:lot['failure_start']=now
                            if not failed:lot['failure_start']=None
                            if failed and now-lot['failure_start']>=NS:trigger(lot,now,'forecast_failed',opposite,lot['failure_start'])
                if eligible:
                    counters['qualified_signals']+=1
                    if stale:counters['stale_blocks']+=1
                    elif len(lots)+len(pending)>=cap:counters['capacity_blocks']+=1
                    elif day_fills+len(pending)>=policy['daily_limit']:counters['budget_blocks']+=1
                    elif now-last_order<int(policy['spacing']*NS):counters['spacing_blocks']+=1
                    else:
                        sign=int(signs[k]);nominal=now+int(policy['horizon']*NS);deadline=min(nominal,s['close']-10*NS)
                        order=dict(lot_id=next_id,trade_date=day,session_id=s['sid'],decision_ns=now,direction=sign,
                            entry_probability=float(p[2] if sign==1 else p[0]),deadline_ns=deadline,clipped=deadline<nominal,
                            ready=now+delay,expiry=now+delay+int(EX.entry_timeout*NS),
                            target_net=policy.get('take_multiple',0.)*(s['spread'][k]*TICK_VALUE+total))
                        pending[next_id]=order;heapq.heappush(timers,(order['expiry'],3,next_id));next_id+=1
                        counters['submitted_entries']+=1;last_order=now
            counters['max_reserved_lots']=max(counters['max_reserved_lots'],len(lots)+len(pending))
            assert len(lots)+len(pending)<=cap and day_fills+len(pending)<=policy['daily_limit']
        if lots:counters['unresolved_positions']+=len(lots);break
    if day is not None:daily.append(dict(day=day,net_cny=cash-day_start,mtm_drawdown=day_dd,trades=len(trades)-day_trade_start,entries=day_fills))
    frame=pd.DataFrame(trades,columns=TRADE_COLS)
    for c in ['prediction_ns','confirmation_start_ns']:frame[c]=pd.array([r[c] for r in trades],dtype='Int64')
    result=dict(**counters,trades=len(frame),gross_cny=float(frame.gross_cny.sum()),fee_cny=float(frame.fee_cny.sum()),
        slippage_cny=float(frame.slippage_cny.sum()),net_cny=float(frame.net_cny.sum()),ending_cash_cny=float(cash),
        mtm_drawdown=float(max_dd),win_rate=float((frame.net_cny>0).mean()) if len(frame) else None,
        mean_holding_seconds=float(frame.holding_seconds.mean()) if len(frame) else None,
        model_exits=int(frame.exit_reason.isin(['reverse_confirm','forecast_failed']).sum()))
    return frame,result,pd.DataFrame(daily),pd.DataFrame(curve,columns=CURVE_COLS)
