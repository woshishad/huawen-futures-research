"""Independent event-heap replay; prediction confirmations use visible prefixes."""
from common41 import *
import heapq


def confirmation(s,pi,lot,mode):
    times=s['pt'];now=int(times[pi]);start=None
    for k in range(pi,-1,-1):
        t=int(times[k]);qi=int(np.searchsorted(s['qt'],t,side='right'))-1
        if t<=lot['entry'] or (k<pi and int(times[k+1])-t>NS) or qi<0 or t-int(s['qt'][qi])>NS:break
        if mode=='reverse':good=s['probs'][k,0 if lot['side']==1 else 2]>.5
        else:
            mark=s['bid'][qi] if lot['side']==1 else s['ask'][qi]
            good=(t-lot['entry']>=10*NS and lot['side']*(mark-lot['price'])<=0 and s['carry'][k,0 if lot['side']==1 else 1]<=0)
        if not good:break
        start=t
    return start if start is not None and now-start>=NS else None


def replay(sessions,policy,cap=10,cost=COST,latency=.1):
    records=[];counter=0;day=None;fills=0;last_order=-2**63;delay=int(round(latency*NS));unresolved=0
    for s in sessions:
        if s['day']!=day:day=s['day'];fills=0;last_order=-2**63
        incoming=[(int(t),1,i) for i,t in enumerate(s['qt'])]+[(int(t),2,i) for i,t in enumerate(s['pt'])]
        heapq.heapify(incoming);orders={};positions={};quote=-1
        while incoming:
            now,kind,index=heapq.heappop(incoming)
            if kind==0:
                if index in positions and 'trigger' not in positions[index]:
                    lot=positions[index];lot.update(trigger=now,reason='session_end' if lot['deadline']<lot['decision']+policy['horizon']*NS else 'deadline')
            elif kind==3:orders.pop(index,None)
            elif kind==1:
                quote=index;buy=int(s['av'][index]);sell=int(s['bv'][index])
                due=sorted([v for v in positions.values() if 'trigger' in v and now>=v['trigger']+delay and now>v['trigger']],key=lambda v:(v['trigger'],v['id']))
                for lot in due:
                    if (sell if lot['side']==1 else buy)<1:continue
                    if lot['side']==1:sell-=1
                    else:buy-=1
                    close=int(s['bid'][index] if lot['side']==1 else s['ask'][index])
                    gross=lot['side']*(close-lot['price'])*TICK_VALUE
                    records.append(dict(lot_id=lot['id'],decision_ns=lot['decision'],entry_ns=lot['entry'],direction=lot['side'],
                        entry_ticks=lot['price'],trigger_ns=lot['trigger'],exit_ns=now,exit_ticks=close,exit_reason=lot['reason'],
                        gross_cny=gross,net_cny=gross-cost.fee-cost.slippage))
                    del positions[lot['id']]
                for oid in list(orders):
                    order=orders[oid]
                    if now<order['decision']+delay or now<=order['decision']:continue
                    del orders[oid]
                    available=buy if order['side']==1 else sell
                    if now>order['expiry'] or s['ask'][index]-s['bid'][index]>EX.max_spread or available<1:continue
                    if order['side']==1:buy-=1
                    else:sell-=1
                    order.update(entry=now,price=int(s['ask'][index] if order['side']==1 else s['bid'][index]))
                    order['peak']=-float('inf')
                    positions[oid]=order;fills+=1;heapq.heappush(incoming,(order['deadline'],0,oid))
                for lot in positions.values():
                    if 'trigger' in lot:continue
                    mark=s['bid'][index] if lot['side']==1 else s['ask'][index]
                    value=lot['side']*(mark-lot['price'])*TICK_VALUE-cost.fee-cost.slippage
                    lot['peak']=max(lot['peak'],value)
                    take=lot['target'] if policy.get('take_multiple') is not None else policy['take']
                    reason=None
                    if policy['stop'] is not None and value<=-policy['stop']:reason='stop_loss'
                    elif take is not None and value>=take:reason='take_profit'
                    elif policy.get('arm') is not None and lot['peak']>=policy['arm'] and lot['peak']-value>=policy['back']:reason='trailing_stop'
                    if reason:lot.update(trigger=now,reason=reason)
            else:
                if policy['manage']!='price':
                    for lot in positions.values():
                        if 'trigger' in lot or lot['entry']>=now:continue
                        reverse=confirmation(s,index,lot,'reverse')
                        failed=confirmation(s,index,lot,'failure') if policy['manage']=='value' else None
                        if reverse is not None:lot.update(trigger=now,reason='reverse_confirm')
                        elif failed is not None:lot.update(trigger=now,reason='forecast_failed')
                intent=int(s['entry_sign'][index])
                eligible=(intent!=0 and s['spread'][index]<=EX.max_spread+1e-6 and s['close']-now>70*NS and quote>=0 and now-int(s['qt'][max(quote,0)])<=NS)
                if eligible and len(orders)+len(positions)<cap and fills+len(orders)<policy['daily_limit'] and now-last_order>=int(policy['spacing']*NS):
                    deadline=min(now+int(policy['horizon']*NS),s['close']-10*NS)
                    orders[counter]=dict(id=counter,decision=now,side=intent,deadline=deadline,expiry=now+delay+int(EX.entry_timeout*NS),
                        target=policy.get('take_multiple',0.)*(s['spread'][index]*TICK_VALUE+cost.fee+cost.slippage))
                    heapq.heappush(incoming,(orders[counter]['expiry'],3,counter));counter+=1;last_order=now
        if positions:unresolved+=len(positions);break
    frame=pd.DataFrame(records);frame.attrs['unresolved']=unresolved
    return frame
