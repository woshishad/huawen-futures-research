"""v44 execution mechanics adapted for external channel direction and shared price-only exits.

All edits are isolated here; historical v44 is unchanged. Journal preserves each one-lot order.
"""
from common46 import *

POLICIES={
    'matched60':dict(horizon=60,risk='matched',reverse=True,confirm=0.,trail=False),
    'reverse60':dict(horizon=60,risk='fixed',reverse=True,confirm=0.,trail=False),
    'vol_reverse120':dict(horizon=120,risk='vol',reverse=True,confirm=0.,trail=False),
    'trail_reverse300':dict(horizon=300,risk='vol',reverse=True,confirm=1.,trail=True),
}
TRADE_COLUMNS=['lot_id','entry_lots','exit_lots','trade_date','session_id','decision_ns','entry_ns','entry_ticks','direction','entry_probability','cost_probability','expected_move_cny','known_cost_cny','rv_forecast_cny','stop_cny','take_cny','deadline_ns','trigger_ns','exit_ns','exit_ticks','exit_reason','exit_prediction_ns','opposite_probability','gross_cny','fee_cny','slippage_cny','net_cny','holding_seconds']

def prepare_sessions(pred,books):
    out=[]
    for sid,g in pred.groupby('session_id',sort=False):
        qt,bid,ask,bv,av=book_arrays(books[sid]);pt=g.ts_ns.to_numpy(np.int64);ix=np.searchsorted(qt,pt)
        assert np.array_equal(qt[ix],pt)
        mapping=np.full(len(qt),-1,int);mapping[ix]=np.arange(len(g))
        out.append(dict(sid=sid,day=str(g.trade_date.iloc[0]),close=int(g.close_ns.iloc[0]),qt=qt,bid=bid,ask=ask,bv=bv,av=av,
            mapping=mapping,pt=pt,p=g[PRED_COLS].to_numpy(float),notional=g.notional_cny.to_numpy(),
            event_sign=g.event_sign.to_numpy(int),ev=np.ones((len(g),2))))
    return out

def simulate(sessions,recipe,slip=.5,latency=.1,trace=False,policy_override=None,cap=10):
    policy=dict(POLICIES[recipe['policy']],reverse=False) if policy_override is None else dict(policy_override)
    delay=int(latency*NS);fixed=20+2*slip*TICK_VALUE;open_cost=20+slip*TICK_VALUE;close_cost=slip*TICK_VALUE
    cash=0.;peak=0.;dd=0.;day=None;day_start=0.;day_peak=0.;day_dd=0.;day_entries=0;day_trades=0;day_stopped=False
    last_order=-2**63;trades=[];daily=[];curve=[];orders=[];next_lot=0
    def journal(now,ident,kind,direction):
        orders.append(dict(sequence=len(orders),ts_ns=int(now),lot_id=int(ident),kind=kind,direction=int(direction),lots=1))
    stats=dict(qualified_signals=0,submitted=0,cancelled=0,unresolved=0,filled=0,prediction_points=0,
        max_open_lots=0,max_reserved_lots=0,capacity_blocks=0,liquidity_waits=0,hedged_quote_events=0)
    for s in sessions:
        if s['day']!=day:
            if day is not None:daily.append(dict(day=day,net_cny=cash-day_start,trades=len(trades)-day_trades,entries=day_entries,mtm_drawdown=day_dd))
            day=s['day'];day_start=cash;day_peak=cash;day_dd=0.;day_entries=0;day_trades=len(trades);day_stopped=False
        qt,bid,ask,bv,av=[s[k] for k in ['qt','bid','ask','bv','av']]
        lots={};pending={};last_pred=None;last_event_sign=0;last_event_q=0.;event_reset=True
        forecasts=s['p'];winners=forecasts[:,:3].argmax(1);signs=s['event_sign']
        opportunity=np.where(signs==1,forecasts[:,4],forecasts[:,3])
        magnitude=np.where(signs==1,forecasts[:,6],forecasts[:,7])*s['notional']/10000
        pi=np.searchsorted(qt,s['pt']);costs=(ask[pi]-bid[pi])*TICK_VALUE+fixed
        qualified=signs!=0
        if recipe['group'] in ['G2','G3']:
            qualified &= (opportunity>=recipe['cost_p']) & (magnitude>recipe['amplitude_multiple']*costs)
        if recipe['group']=='G3':
            desired=np.where(signs==1,2,0)
            qualified &= (winners==desired)&(forecasts[np.arange(len(forecasts)),desired]>=recipe['direction_p'])
        signals=np.where(qualified,signs,0)
        can_open=qualified&(ask[pi]-bid[pi]<=3)&(s['close']-s['pt']>30*NS)
        if not can_open.any():
            stats['qualified_signals']+=int(qualified.sum());stats['prediction_points']+=len(forecasts)
            if trace:curve.extend((int(t),day,cash,cash,0,0,0,0) for t in qt)
            continue
        def trigger(lot,now,reason,predtime=None,opposite=None):
            lot.update(trigger_ns=int(now),exit_reason=reason,exit_prediction_ns=predtime,opposite_probability=opposite)
            journal(now,lot['lot_id'],'exit_submit',-lot['direction'])
        for k,ts in enumerate(qt):
            now=int(ts);ip=int(s['mapping'][k]);available={1:int(av[k]),-1:int(bv[k])}
            for pos in lots.values():
                if 'trigger_ns' not in pos and now>=pos['deadline_ns']:
                    trigger(pos,pos['deadline_ns'],'session_end' if pos['session_clipped'] else 'safety_timeout')
            # Each close is a one-lot order. All share this snapshot's remaining depth.
            due=sorted((pos for pos in lots.values() if 'trigger_ns' in pos and now>=pos['trigger_ns']+delay and now>pos['trigger_ns']),key=lambda p:(p['trigger_ns'],p['lot_id']))
            for pos in due:
                side=-pos['direction']
                if available[side]<1:stats['liquidity_waits']+=1;continue
                available[side]-=1
                price=int(bid[k] if pos['direction']==1 else ask[k]);gross=pos['direction']*(price-pos['entry_ticks'])*TICK_VALUE
                cash+=gross-close_cost
                row={c:pos.get(c) for c in TRADE_COLUMNS};row.update(entry_lots=1,exit_lots=1,exit_ns=now,exit_ticks=price,gross_cny=float(gross),fee_cny=20.,slippage_cny=2*slip*TICK_VALUE,
                    net_cny=float(gross-fixed),holding_seconds=(now-pos['entry_ns'])/NS)
                journal(now,pos['lot_id'],'exit_fill',-pos['direction'])
                trades.append(row);del lots[pos['lot_id']]
            for ident,order in list(pending.items()):
                if now>order['expiry']:
                    journal(now,ident,'entry_cancel_timeout',order['direction'])
                    del pending[ident];stats['cancelled']+=1;continue
                if now<order['decision_ns']+delay or now<=order['decision_ns']:continue
                del pending[ident]
                if ask[k]-bid[k]>3 or available[order['direction']]<1:
                    journal(now,ident,'entry_cancel_quote',order['direction']);stats['cancelled']+=1
                else:
                    available[order['direction']]-=1
                    lots[ident]=dict(order,entry_ns=now,entry_ticks=int(ask[k] if order['direction']==1 else bid[k]),best_net=-float('inf'),reverse_start=None)
                    if policy['risk']=='matched':
                        initial=-(ask[k]-bid[k])*TICK_VALUE-fixed
                        lots[ident]['stop_cny']=-initial+recipe.get('adverse',.5)*order['known_cost_cny']
                    cash-=open_cost;stats['filled']+=1;day_entries+=1
                    journal(now,ident,'entry_fill',order['direction'])
            for pos in lots.values():
                mark=bid[k] if pos['direction']==1 else ask[k]
                net=pos['direction']*(mark-pos['entry_ticks'])*TICK_VALUE-fixed
                pos['best_net']=max(pos['best_net'],net)
                if 'trigger_ns' not in pos:
                    if net<=-pos['stop_cny']:trigger(pos,now,'stop_loss')
                    elif not policy['trail'] and net>=pos['take_cny']:trigger(pos,now,'take_profit')
                    elif policy['trail'] and pos['best_net']>=pos['take_cny'] and pos['best_net']-net>=pos['stop_cny']*.5:trigger(pos,now,'trailing_stop')
                    elif last_pred is not None and now-last_pred>2*NS:trigger(pos,now,'stale_prediction')
            equity=cash
            for pos in lots.values():
                mark=bid[k] if pos['direction']==1 else ask[k]
                equity+=pos['direction']*(mark-pos['entry_ticks'])*TICK_VALUE-close_cost
            if equity-day_start<=-2000:
                day_stopped=True
                for ident,order in pending.items():journal(now,ident,'entry_cancel_daystop',order['direction'])
                stats['cancelled']+=len(pending);pending.clear()
            if ip>=0:
                stats['prediction_points']+=1;p=s['p'][ip];previous=last_pred;last_pred=now
                # All groups share price-only exits. Forecast values affect entries only.
                cost=float((ask[k]-bid[k])*TICK_VALUE+fixed);notional=s['notional'][ip]
                sign,q,move=int(signals[ip]),float(opportunity[ip]),float(magnitude[ip])
                if not sign:event_reset=True
                fresh=event_reset or sign!=last_event_sign or q>=last_event_q+.05
                opposing=any(v['direction']==-sign for v in [*lots.values(),*pending.values()])
                if sign:stats['qualified_signals']+=1
                if sign and len(lots)+len(pending)>=cap:stats['capacity_blocks']+=1
                if (sign and (fresh or not recipe.get('dedup',True)) and not opposing and len(lots)+len(pending)<cap and now-last_order>=recipe.get('spacing',20)*NS
                    and day_entries+len(pending)<recipe.get('daily_cap',15) and not day_stopped and s['close']-now>30*NS and ask[k]-bid[k]<=3):
                    rv=max(0.,float(p[8]*notional/10000));stop=400. if policy['risk']=='fixed' else min(1200.,max(2*cost,1.25*rv))
                    take=600. if policy['risk']=='fixed' else min(2000.,max(3*cost,2*rv))
                    if policy['risk']=='matched':stop=(1+recipe.get('adverse',.5))*cost;take=recipe.get('take_multiple',.5)*cost
                    nominal=now+int(policy['horizon']*NS);deadline=min(nominal,s['close']-10*NS)
                    pending[next_lot]=dict(lot_id=next_lot,trade_date=day,session_id=s['sid'],decision_ns=now,direction=sign,entry_probability=float(p[2] if sign==1 else p[0]),
                        cost_probability=q,expected_move_cny=move,known_cost_cny=cost,rv_forecast_cny=rv,stop_cny=stop,take_cny=take,
                        deadline_ns=deadline,session_clipped=deadline<nominal,expiry=now+delay+2*NS)
                    journal(now,next_lot,'entry_submit',sign)
                    next_lot+=1;stats['submitted']+=1;last_order=now;last_event_sign=sign;last_event_q=q;event_reset=False
            peak=max(peak,equity);dd=max(dd,peak-equity);day_peak=max(day_peak,equity);day_dd=max(day_dd,day_peak-equity)
            stats['max_open_lots']=max(stats['max_open_lots'],len(lots));stats['max_reserved_lots']=max(stats['max_reserved_lots'],len(lots)+len(pending))
            longs=sum(p['direction']==1 for p in lots.values());shorts=len(lots)-longs
            stats['hedged_quote_events']+=int(longs>0 and shorts>0)
            assert len(lots)+len(pending)<=cap and day_entries+len(pending)<=recipe.get('daily_cap',15)
            if trace:curve.append((now,day,float(equity),float(cash),len(lots),len(pending),longs,shorts))
        for ident,order in pending.items():journal(int(qt[-1]),ident,'entry_cancel_session',order['direction'])
        stats['cancelled']+=len(pending)
        if lots:stats['unresolved']+=len(lots);break
    if day is not None:daily.append(dict(day=day,net_cny=cash-day_start,trades=len(trades)-day_trades,entries=day_entries,mtm_drawdown=day_dd))
    t=pd.DataFrame(trades,columns=TRADE_COLUMNS)
    t['exit_prediction_ns']=pd.array([row['exit_prediction_ns'] for row in trades],dtype='Int64')
    wins=t.net_cny[t.net_cny>0].sum();loss=-t.net_cny[t.net_cny<0].sum()
    stats.update(trades=len(t),net_cny=float(t.net_cny.sum()),ending_cash=float(cash),gross_cny=float(t.gross_cny.sum()),fee_cny=float(t.fee_cny.sum()),
        slippage_cny=float(t.slippage_cny.sum()),max_drawdown=float(dd),win_rate=float((t.net_cny>0).mean()) if len(t) else None,
        profit_factor=float(wins/loss) if loss>0 else None,mean_holding_seconds=float(t.holding_seconds.mean()) if len(t) else None,
        over10s=int(t.holding_seconds.gt(10).sum()),reverse_exits=int(t.exit_reason.eq('reverse_prediction').sum()))
    return t,stats,pd.DataFrame(daily),pd.DataFrame(curve,columns=['ts_ns','day','equity_cny','cash_cny','positions','pending','long_lots','short_lots']),pd.DataFrame(orders,columns=['sequence','ts_ns','lot_id','kind','direction','lots'])
