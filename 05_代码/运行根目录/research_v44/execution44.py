"""Ten gross lots, each order exactly one lot; independent exits and shared depth."""
from common44 import *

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
            ev=g[['ev_short','ev_long']].to_numpy(float) if 'ev_short' in g else np.ones((len(g),2))))
    return out

def entry_signal(p,notional,cost,recipe):
    winner=int(np.argmax(p[:3]));sign=1 if winner==2 else -1 if winner==0 else 0
    q=p[4] if sign==1 else p[3]
    move=(p[6] if sign==1 else p[7])*notional/10000
    ok=sign!=0 and p[winner]>=recipe['direction_p']
    if recipe['gate']=='classifier':ok=ok and q>=recipe['cost_p']
    else:ok=ok and move>1.5*cost
    return sign if ok else 0,float(q),float(move)

def simulate(sessions,recipe,slip=.5,latency=.1,trace=False,policy_override=None,cap=10):
    policy=dict(POLICIES[recipe['policy']]) if policy_override is None else dict(policy_override)
    delay=int(latency*NS);fixed=20+2*slip*TICK_VALUE;open_cost=20+slip*TICK_VALUE;close_cost=slip*TICK_VALUE
    cash=0.;peak=0.;dd=0.;day=None;day_start=0.;day_peak=0.;day_dd=0.;day_entries=0;day_trades=0;day_stopped=False
    last_order=-2**63;trades=[];daily=[];curve=[];next_lot=0
    stats=dict(qualified_signals=0,submitted=0,cancelled=0,unresolved=0,filled=0,prediction_points=0,
        max_open_lots=0,max_reserved_lots=0,capacity_blocks=0,liquidity_waits=0,hedged_quote_events=0)
    for s in sessions:
        if s['day']!=day:
            if day is not None:daily.append(dict(day=day,net_cny=cash-day_start,trades=len(trades)-day_trades,entries=day_entries,mtm_drawdown=day_dd))
            day=s['day'];day_start=cash;day_peak=cash;day_dd=0.;day_entries=0;day_trades=len(trades);day_stopped=False
        qt,bid,ask,bv,av=[s[k] for k in ['qt','bid','ask','bv','av']]
        lots={};pending={};last_pred=None;last_event_sign=0;last_event_q=0.;event_reset=True
        forecasts=s['p'];winners=forecasts[:,:3].argmax(1);signs=np.where(winners==2,1,np.where(winners==0,-1,0))
        opportunity=np.where(signs==1,forecasts[:,4],forecasts[:,3])
        magnitude=np.where(signs==1,forecasts[:,6],forecasts[:,7])*s['notional']/10000
        pi=np.searchsorted(qt,s['pt']);costs=(ask[pi]-bid[pi])*TICK_VALUE+fixed
        qualified=(signs!=0)&(forecasts[np.arange(len(forecasts)),winners]>=recipe['direction_p'])
        qualified &= opportunity>=recipe['cost_p'] if recipe['gate']=='classifier' else magnitude>1.5*costs
        edge=np.where(signs==1,s.get('ev',np.ones((len(forecasts),2)))[:,1],s.get('ev',np.ones((len(forecasts),2)))[:,0])
        if recipe.get('require_ev',True):qualified &= edge>0
        signals=np.where(qualified,signs,0)
        can_open=qualified&(ask[pi]-bid[pi]<=3)&(s['close']-s['pt']>30*NS)
        if not can_open.any():
            stats['qualified_signals']+=int(qualified.sum());stats['prediction_points']+=len(forecasts)
            if trace:curve.extend((int(t),day,cash,cash,0,0,0,0) for t in qt)
            continue
        def trigger(lot,now,reason,predtime=None,opposite=None):
            lot.update(trigger_ns=int(now),exit_reason=reason,exit_prediction_ns=predtime,opposite_probability=opposite)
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
                trades.append(row);del lots[pos['lot_id']]
            for ident,order in list(pending.items()):
                if now>order['expiry']:
                    del pending[ident];stats['cancelled']+=1;continue
                if now<order['decision_ns']+delay or now<=order['decision_ns']:continue
                del pending[ident]
                if ask[k]-bid[k]>3 or available[order['direction']]<1:stats['cancelled']+=1
                else:
                    available[order['direction']]-=1
                    lots[ident]=dict(order,entry_ns=now,entry_ticks=int(ask[k] if order['direction']==1 else bid[k]),best_net=-float('inf'),reverse_start=None)
                    if policy['risk']=='matched':
                        initial=-(ask[k]-bid[k])*TICK_VALUE-fixed
                        lots[ident]['stop_cny']=-initial+recipe.get('adverse',.5)*order['known_cost_cny']
                    cash-=open_cost;stats['filled']+=1;day_entries+=1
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
            if equity-day_start<=-2000:day_stopped=True
            if ip>=0:
                stats['prediction_points']+=1;p=s['p'][ip];previous=last_pred;last_pred=now
                # Opposite forecasts manage every lot, independent of new-entry gates.
                for pos in lots.values():
                    if 'trigger_ns' in pos or now<=pos['entry_ns'] or not policy['reverse']:continue
                    opposite=float(p[0] if pos['direction']==1 else p[2])
                    if previous is None or now-previous>NS:pos['reverse_start']=None
                    reverse=opposite>=.55 and np.argmax(p[:3])==(0 if pos['direction']==1 else 2)
                    if reverse and pos['reverse_start'] is None:pos['reverse_start']=now
                    if not reverse:pos['reverse_start']=None
                    if reverse and now-pos['reverse_start']>=policy['confirm']*NS:trigger(pos,now,'reverse_prediction',now,opposite)
                    if recipe.get('weak_exit',True) and now-pos['entry_ns']>=10*NS and 'trigger_ns' not in pos:
                        # Entry costs are sunk for an existing lot. This is a
                        # marginal-liquidation proxy, not a trained holding-state value.
                        current_edge=s.get('ev',np.ones((len(forecasts),2)))[ip,1 if pos['direction']==1 else 0]+(ask[k]-bid[k])*TICK_VALUE+fixed
                        if current_edge<=0 and pos.get('weak_since') is None:pos['weak_since']=now
                        if current_edge>0:pos['weak_since']=None
                        if pos.get('weak_since') is not None and now-pos['weak_since']>=NS:trigger(pos,now,'weak_edge',now,opposite)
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
                    next_lot+=1;stats['submitted']+=1;last_order=now;last_event_sign=sign;last_event_q=q;event_reset=False
            peak=max(peak,equity);dd=max(dd,peak-equity);day_peak=max(day_peak,equity);day_dd=max(day_dd,day_peak-equity)
            stats['max_open_lots']=max(stats['max_open_lots'],len(lots));stats['max_reserved_lots']=max(stats['max_reserved_lots'],len(lots)+len(pending))
            longs=sum(p['direction']==1 for p in lots.values());shorts=len(lots)-longs
            stats['hedged_quote_events']+=int(longs>0 and shorts>0)
            assert len(lots)+len(pending)<=cap and day_entries+len(pending)<=recipe.get('daily_cap',15)
            if trace:curve.append((now,day,float(equity),float(cash),len(lots),len(pending),longs,shorts))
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
    return t,stats,pd.DataFrame(daily),pd.DataFrame(curve,columns=['ts_ns','day','equity_cny','cash_cny','positions','pending','long_lots','short_lots'])
