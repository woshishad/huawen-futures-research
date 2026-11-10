"""Independent scalar replay; confirmation is recomputed from visible prefixes."""
import heapq
from common37 import np, pd, COST, EX, TICK_VALUE, CLOSE_BUFFER, ENTRY_REMAINING

NS = 1_000_000_000


def confirmed(s, pi, entry, side, seconds):
    times, probs = s['pt'], s['probs']
    now = int(times[pi]); start = now
    for j in range(pi, -1, -1):
        t = int(times[j])
        if t <= entry or (j < pi and int(times[j+1])-t > NS):
            break
        k = int(np.searchsorted(s['qt'], t, side='right'))-1
        if k < 0 or t-int(s['qt'][k]) > NS or probs[j, 0 if side == 1 else 2] <= .5:
            break
        start = t
        if now-start >= int(seconds*NS):
            # Continue to find the actual beginning, as reported by the engine.
            continue
    k = int(np.searchsorted(s['qt'], now, side='right'))-1
    valid = (now > entry and k >= 0 and now-int(s['qt'][k]) <= NS and
             probs[pi, 0 if side == 1 else 2] > .5 and now-start >= int(seconds*NS))
    return start if valid else None


def replay(sessions, policy, threshold, cap=10, allow_unresolved=False, cost=COST, latency=.1):
    records = []; counter = 0; unresolved = []
    delay = int(latency*NS)
    for s in sessions:
        qtimes = s['qt']; times = s['pt']; probs = s['probs']
        incoming = [(int(t), 1, i) for i, t in enumerate(qtimes)]
        incoming += [(int(t), 2, i) for i, t in enumerate(times)]
        heapq.heapify(incoming)
        orders, positions = {}, {}
        quote = -1
        while incoming:
            now, kind, index = heapq.heappop(incoming)
            if kind == 0:
                if index in positions and 'trigger' not in positions[index]:
                    lot = positions[index]; lot['trigger'] = now
                    lot['reason'] = 'session_end' if lot['deadline'] < lot['decision']+policy['horizon']*NS else 'deadline'
            elif kind == 3:
                orders.pop(index, None)
            elif kind == 1:
                quote = index
                remaining_buy, remaining_sell = int(s['av'][index]), int(s['bv'][index])
                closes = sorted([v for v in positions.values() if 'trigger' in v and
                                 now >= v['trigger']+delay and now > v['trigger']],
                                key=lambda v: (v['trigger'], v['id']))
                for lot in closes:
                    available = remaining_sell if lot['side'] == 1 else remaining_buy
                    if available < 1:
                        continue
                    if lot['side'] == 1:
                        remaining_sell -= 1
                    else:
                        remaining_buy -= 1
                    close = int(s['bid'][index] if lot['side'] == 1 else s['ask'][index])
                    gross = lot['side']*(close-lot['price'])*TICK_VALUE
                    records.append(dict(lot_id=lot['id'], decision_ns=lot['decision'], entry_ns=lot['entry'],
                        direction=lot['side'], entry_ticks=lot['price'], trigger_ns=lot['trigger'], exit_ns=now,
                        exit_ticks=close, exit_reason=lot['reason'], gross_cny=gross,
                        net_cny=gross-cost.fee-cost.slippage))
                    del positions[lot['id']]
                for oid in list(orders):
                    order = orders[oid]
                    if now < order['decision']+delay or now <= order['decision']:
                        continue
                    del orders[oid]
                    available = remaining_buy if order['side'] == 1 else remaining_sell
                    if now > order['expiry'] or s['ask'][index]-s['bid'][index] > EX.max_spread or available < 1:
                        continue
                    if order['side'] == 1:
                        remaining_buy -= 1
                    else:
                        remaining_sell -= 1
                    order.update(entry=now, price=int(s['ask'][index] if order['side'] == 1 else s['bid'][index]))
                    positions[oid] = order
                    heapq.heappush(incoming, (order['deadline'], 0, oid))
                for lot in positions.values():
                    if 'trigger' in lot:
                        continue
                    mark = s['bid'][index] if lot['side'] == 1 else s['ask'][index]
                    value = lot['side']*(mark-lot['price'])*TICK_VALUE-cost.fee-cost.slippage
                    lot['maximum'] = max(lot.get('maximum', value), value)
                    reason = None
                    if policy['stop'] is not None and value <= -policy['stop']:
                        reason = 'stop_loss'
                    elif policy['take'] is not None and value >= policy['take']:
                        reason = 'take_profit'
                    elif policy['arm'] is not None and lot['maximum'] >= policy['arm'] and lot['maximum']-value >= policy['back']:
                        reason = 'trailing'
                    if reason:
                        lot.update(trigger=now, reason=reason)
            else:
                p = probs[index]
                opposite = []
                if policy['scope'] != 'none':
                    for lot in positions.values():
                        if 'trigger' in lot or lot['entry'] >= now:
                            continue
                        start = confirmed(s, index, lot['entry'], lot['side'], policy['confirm'])
                        if start is not None:
                            opposite.append(lot)
                if opposite and policy['scope'] == 'latest':
                    opposite = [max(opposite, key=lambda lot: (lot['entry'], lot['id']))]
                for lot in opposite:
                    lot.update(trigger=now, reason='reverse' if policy['confirm'] == 0 else 'reverse_confirm')
                direction = int(p.argmax())
                intent = int(s['entry_sign'][index]) if s.get('entry_sign') is not None else (1 if direction == 2 else -1)
                active = intent != 0 if s.get('entry_sign') is not None else (direction != 1 and p[direction] > threshold)
                valid = (active and
                         s['spread'][index] <= EX.max_spread+1e-6 and s['close']-now > ENTRY_REMAINING*NS)
                valid &= quote >= 0 and now-int(qtimes[max(quote, 0)]) <= NS
                if valid and len(orders)+len(positions) < cap:
                    deadline = min(now+int(policy['horizon']*NS), s['close']-CLOSE_BUFFER*NS)
                    orders[counter] = dict(id=counter, decision=now, side=intent,
                                           deadline=deadline, expiry=now+delay+int(EX.entry_timeout*NS))
                    heapq.heappush(incoming, (orders[counter]['expiry'], 3, counter))
                    counter += 1
        if positions:
            assert allow_unresolved, 'Reference replay left open positions'
            for lot in positions.values():
                mark = int(s['bid'][-1] if lot['side'] == 1 else s['ask'][-1])
                unresolved.append(dict(lot_id=lot['id'], session_id=s['sid'], trade_date=s['day'],
                    direction=lot['side'], decision_ns=lot['decision'], entry_ns=lot['entry'],
                    entry_ticks=lot['price'], deadline_ns=lot['deadline'],
                    trigger_ns=lot.get('trigger'), exit_reason=lot.get('reason'),
                    last_quote_ns=int(qtimes[-1]), last_mark_ticks=mark,
                    last_liquidation_net_cny=lot['side']*(mark-lot['price'])*TICK_VALUE-cost.fee-cost.slippage))
            break
    frame = pd.DataFrame(records)
    frame.attrs['unresolved'] = unresolved
    return frame

