"""One-lot execution simulator for v47 rule-confirmation policies."""
from common47 import *

TRADE_COLUMNS = ['lot_id','trade_date','session_id','decision_ns','entry_ns','exit_ns',
                 'direction','entry_ticks','exit_ticks','entry_probability','cost_probability',
                 'rule_mode','rule_votes','gross_cny','fee_cny','slippage_cny','net_cny',
                 'holding_seconds','exit_reason']

def prepare_sessions(frame, books):
    out=[]
    for sid,g in frame.groupby('session_id', sort=False):
        qt,bid,ask,bv,av = book_arrays(books[sid])
        pt = g.ts_ns.to_numpy(np.int64)
        ix = np.searchsorted(qt, pt)
        assert np.array_equal(qt[ix], pt)
        mapping = np.full(len(qt), -1, int); mapping[ix] = np.arange(len(g))
        out.append(dict(sid=sid, day=str(g.trade_date.iloc[0]), close=int(g.close_ns.iloc[0]),
                        qt=qt, bid=bid, ask=ask, bv=bv, av=av, mapping=mapping,
                        pt=pt, p=g[PRED].to_numpy(float),
                        sign=g.model_sign.to_numpy(np.int8),
                        rule_hard=g.rule_hard.to_numpy(np.int8),
                        rule_vote3=g.rule_vote3.to_numpy(np.int8),
                        votes=g.rule_votes.to_numpy(np.int8)))
    return out

def _entry_ok(s, i, cfg, spread_ticks):
    sign=int(s['sign'][i])
    p=s['p'][i]; winner=int(np.argmax(p[:3]))
    if sign == 0 or winner != (2 if sign == 1 else 0): return False
    q=float(p[4] if sign == 1 else p[3])
    if float(p[winner]) < cfg['direction_p'] or q < cfg['cost_p']: return False
    if cfg['rule_mode']=='hard' and not bool(s['rule_hard'][i]): return False
    if cfg['rule_mode']=='vote3' and not bool(s['rule_vote3'][i]): return False
    return spread_ticks <= 3

def simulate(sessions, cfg, slip=.5, latency=.1, trace=False):
    delay=int(latency*NS)
    fixed=20. + 2*slip*TICK_VALUE
    open_cost=20. + slip*TICK_VALUE
    close_cost=slip*TICK_VALUE
    cash=0.; peak=0.; maxdd=0.; day=None; day_start=0.; day_peak=0.; day_dd=0.; day_entries=0; day_trades=0; stopped=False
    last_order=-2**63; next_lot=0; lots={}; pending={}; trades=[]; daily=[]; curve=[]; orders=[]
    stats=dict(qualified_signals=0, submitted=0, cancelled=0, filled=0, unresolved=0,
               prediction_points=0, max_open_lots=0, max_reserved_lots=0, capacity_blocks=0,
               rule_rejections=0)

    def journal(now, lot, kind, direction):
        orders.append(dict(sequence=len(orders), ts_ns=int(now), lot_id=int(lot), kind=kind,
                           direction=int(direction), lots=1))

    def add_daily():
        if day is not None:
            daily.append(dict(day=day, net_cny=cash-day_start,
                              trades=len(trades)-day_trades, entries=day_entries,
                              mtm_drawdown=day_dd))

    for s in sessions:
        if s['day'] != day:
            add_daily(); day=s['day']; day_start=cash; day_peak=cash; day_dd=0.; day_entries=0; day_trades=len(trades); stopped=False
            lots={}; pending={}
        qt,bid,ask,bv,av=[s[k] for k in ['qt','bid','ask','bv','av']]
        for k,ts in enumerate(qt):
            now=int(ts); ip=int(s['mapping'][k]); available={1:int(av[k]),-1:int(bv[k])}
            # Deadline first, then closes, then fills. A trigger is never filled
            # on the same quote, preserving the execution delay.
            for pos in list(lots.values()):
                if 'trigger_ns' not in pos and now >= pos['deadline_ns']:
                    pos['trigger_ns']=pos['deadline_ns']; pos['exit_reason']='timeout'; journal(pos['trigger_ns'],pos['lot_id'],'exit_submit',-pos['direction'])
            due=sorted([p for p in lots.values() if 'trigger_ns' in p and now >= p['trigger_ns']+delay and now > p['trigger_ns']], key=lambda p:(p['trigger_ns'],p['lot_id']))
            for pos in due:
                side=-pos['direction']
                if available[side] < 1: continue
                available[side]-=1
                exit_ticks=int(bid[k] if pos['direction']==1 else ask[k])
                gross=pos['direction']*(exit_ticks-pos['entry_ticks'])*TICK_VALUE
                cash += gross-close_cost
                trades.append(dict(lot_id=pos['lot_id'],trade_date=pos['trade_date'],session_id=pos['session_id'],
                    decision_ns=pos['decision_ns'],entry_ns=pos['entry_ns'],exit_ns=now,direction=pos['direction'],
                    entry_ticks=pos['entry_ticks'],exit_ticks=exit_ticks,entry_probability=pos['entry_probability'],
                    cost_probability=pos['cost_probability'],rule_mode=cfg['rule_mode'],rule_votes=pos['rule_votes'],
                    gross_cny=float(gross),fee_cny=20.,slippage_cny=2*slip*TICK_VALUE,
                    net_cny=float(gross-fixed),holding_seconds=(now-pos['entry_ns'])/NS,exit_reason=pos['exit_reason']))
                journal(now,pos['lot_id'],'exit_fill',-pos['direction']); del lots[pos['lot_id']]
            for ident,o in list(pending.items()):
                if now > o['expiry']:
                    journal(now,ident,'entry_cancel_timeout',o['direction']); del pending[ident]; stats['cancelled']+=1; continue
                if now < o['decision_ns']+delay or now <= o['decision_ns']: continue
                del pending[ident]
                if ask[k]-bid[k] > 3 or available[o['direction']] < 1:
                    journal(now,ident,'entry_cancel_quote',o['direction']); stats['cancelled']+=1; continue
                available[o['direction']]-=1
                lots[ident]=dict(o,entry_ns=now,entry_ticks=int(ask[k] if o['direction']==1 else bid[k]))
                cash -= open_cost; stats['filled']+=1; day_entries+=1; journal(now,ident,'entry_fill',o['direction'])
            # Mark each open lot using the executable opposite quote. Price-only
            # exits are intentionally independent of future labels.
            for pos in list(lots.values()):
                mark=bid[k] if pos['direction']==1 else ask[k]
                net=pos['direction']*(mark-pos['entry_ticks'])*TICK_VALUE-fixed
                if 'trigger_ns' in pos: continue
                if cfg['exit_mode']=='historical60':
                    take=cfg['fixed_take_cny']; stop=cfg['fixed_stop_cny']
                else:
                    cost=(ask[k]-bid[k])*TICK_VALUE+fixed
                    take=cfg['take_multiple']*cost; stop=(1+cfg['adverse'])*cost
                if net >= take:
                    pos['trigger_ns']=now; pos['exit_reason']='take_profit'; journal(now,pos['lot_id'],'exit_submit',-pos['direction'])
                elif net <= -stop:
                    pos['trigger_ns']=now; pos['exit_reason']='stop_loss'; journal(now,pos['lot_id'],'exit_submit',-pos['direction'])
            # A prediction timestamp is only used to submit new entries.
            if ip >= 0:
                stats['prediction_points']+=1
                valid=_entry_ok(s,ip,cfg,int(ask[k]-bid[k]))
                sign=int(s['sign'][ip]); p=s['p'][ip]; q=float(p[4] if sign==1 else p[3]) if sign else 0.
                if sign and not valid: stats['rule_rejections']+=1
                if valid: stats['qualified_signals']+=1
                if valid and len(lots)+len(pending) < cfg['cap'] and not stopped and day_entries+len(pending)<cfg['daily_cap'] and now-last_order>=cfg['spacing']*NS and s['close']-now>30*NS:
                    pending[next_lot]=dict(lot_id=next_lot,trade_date=day,session_id=s['sid'],decision_ns=now,
                        direction=sign,entry_probability=float(p[2] if sign==1 else p[0]),cost_probability=q,
                        rule_votes=int(s['votes'][ip]),deadline_ns=min(now+cfg['horizon']*NS,s['close']-10*NS),
                        expiry=now+delay+2*NS)
                    journal(now,next_lot,'entry_submit',sign); next_lot+=1; stats['submitted']+=1; last_order=now
                elif valid and len(lots)+len(pending)>=cfg['cap']: stats['capacity_blocks']+=1
            equity=cash
            for pos in lots.values():
                mark=bid[k] if pos['direction']==1 else ask[k]
                equity += pos['direction']*(mark-pos['entry_ticks'])*TICK_VALUE-close_cost
            if equity-day_start <= -2000:
                stopped=True
                for ident,o in pending.items(): journal(now,ident,'entry_cancel_daystop',o['direction'])
                stats['cancelled']+=len(pending); pending.clear()
            peak=max(peak,equity); maxdd=max(maxdd,peak-equity); day_peak=max(day_peak,equity); day_dd=max(day_dd,day_peak-equity)
            stats['max_open_lots']=max(stats['max_open_lots'],len(lots)); stats['max_reserved_lots']=max(stats['max_reserved_lots'],len(lots)+len(pending))
            assert len(lots)+len(pending) <= cfg['cap']
            if trace: curve.append((now,day,float(equity),float(cash),len(lots),len(pending)))
        for ident,o in pending.items(): journal(int(qt[-1]),ident,'entry_cancel_session',o['direction'])
        stats['cancelled'] += len(pending)
        if lots:
            stats['unresolved'] += len(lots); break
    add_daily()
    t=pd.DataFrame(trades,columns=TRADE_COLUMNS)
    wins=t.loc[t.net_cny>0,'net_cny'].sum() if len(t) else 0.; loss=-t.loc[t.net_cny<0,'net_cny'].sum() if len(t) else 0.
    stats.update(trades=len(t),net_cny=float(t.net_cny.sum()) if len(t) else 0.,ending_cash=float(cash),
        gross_cny=float(t.gross_cny.sum()) if len(t) else 0.,fee_cny=float(t.fee_cny.sum()) if len(t) else 0.,
        slippage_cny=float(t.slippage_cny.sum()) if len(t) else 0.,max_drawdown=float(maxdd),
        win_rate=float((t.net_cny>0).mean()) if len(t) else None,
        profit_factor=float(wins/loss) if loss>0 else None,
        mean_holding_seconds=float(t.holding_seconds.mean()) if len(t) else None,
        net_per_lot=float(t.net_cny.mean()) if len(t) else None)
    return t,stats,pd.DataFrame(daily),pd.DataFrame(curve,columns=['ts_ns','day','equity_cny','cash_cny','positions','pending']),pd.DataFrame(orders)
