"""Causal event execution with shared depth and independently tracked lots."""
import heapq
from common37 import np, pd, COST, EX, TICK, TICK_VALUE, book_arrays, CLOSE_BUFFER, ENTRY_REMAINING

NS = 1_000_000_000
TRADE_COLS = ['lot_id', 'trade_date', 'session_id', 'decision_ns', 'direction',
    'entry_ns', 'entry_ticks', 'deadline_ns', 'trigger_ns', 'exit_ns', 'exit_ticks',
    'exit_reason', 'prediction_ns', 'opposite_probability', 'confirmation_start_ns',
    'entry_probability', 'gross_cny', 'open_fee_cny', 'close_fee_cny',
    'open_slippage_cny', 'close_slippage_cny', 'fee_cny', 'slippage_cny',
    'net_cny', 'holding_seconds', 'decision_to_exit_seconds', 'exit_delay_seconds']
CURVE_COLS = ['ts_ns', 'trade_date', 'equity_cny', 'cash_cny', 'long_lots', 'short_lots', 'pending_entries']


def prepare(pred, books):
    assert pred.ts_ns.is_unique and pred.ts_ns.is_monotonic_increasing
    p = pred[['p_down', 'p_flat', 'p_up']].to_numpy(float)
    assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
    np.testing.assert_allclose(p.sum(1), 1., atol=1e-6)
    sessions = []
    for sid, g in pred.groupby('session_id', sort=False):
        qt, bid, ask, bv, av = book_arrays(books[sid])
        probs = g[['p_down', 'p_flat', 'p_up']].to_numpy(float)
        probs /= probs.sum(1, keepdims=True)
        sessions.append(dict(sid=sid, day=str(g.trade_date.iloc[0]),
            close=int(g.close_ns.iloc[0]), qt=qt, bid=bid, ask=ask,
            bv=bv.astype(int), av=av.astype(int), pt=g.ts_ns.to_numpy(np.int64),
            probs=probs, spread=g.spread.to_numpy(float),
            entry_sign=g.entry_sign.to_numpy(int) if 'entry_sign' in g else None))
    return sessions


def simulate(sessions, policy, probability=.5, cap=10, cost=COST, latency=.1, trace=False):
    assert isinstance(cap, int) and cap > 0 and latency >= 0
    delay = int(round(latency * NS))
    opening_cost = cost.open_cny + cost.slip_ticks * TICK_VALUE
    closing_cost = cost.close_cny + cost.slip_ticks * TICK_VALUE
    total_cost = opening_cost + closing_cost
    trades, curve, daily = [], [], []
    cash = 0.; peak_equity = 0.; max_dd = 0.; next_id = 0
    counters = dict(qualified_signals=0, submitted_entries=0, filled_entries=0,
        capacity_blocks=0, stale_blocks=0, entry_timeout=0, entry_spread_cancel=0,
        entry_depth_cancel=0, exit_depth_waits=0, reverse_triggers=0,
        unresolved_positions=0, max_gross_lots=0, max_reserved_lots=0,
        hedged_quote_events=0)
    day = None; day_start = 0.; day_peak = 0.; day_dd = 0.; day_trade_start = 0
    for s in sessions:
        if day != s['day']:
            if day is not None:
                daily.append(dict(day=day, net_cny=cash-day_start, mtm_drawdown=day_dd,
                                  trades=len(trades)-day_trade_start))
            day = s['day']; day_start = cash; day_peak = cash; day_dd = 0.; day_trade_start = len(trades)
        qt, bid, ask, bv, av = [s[k] for k in ['qt', 'bid', 'ask', 'bv', 'av']]
        pt, probs = s['pt'], s['probs']
        signs = s.get('entry_sign')
        qualifies = signs != 0 if signs is not None else ((probs[:, [0, 2]].max(1) > probability) & (probs.argmax(1) != 1))
        qualifies &= (s['spread'] <= EX.max_spread + 1e-6) & (s['close'] - pt > ENTRY_REMAINING*NS)
        if not qualifies.any():
            continue
        lots, pending = {}, {}
        timers = []
        qi = 0; pi = 0; last_q = -1

        def trigger(lot, now, reason, p=None, start=None):
            lot.update(trigger_ns=int(now), ready=int(now)+delay, exit_reason=reason,
                       prediction_ns=int(now) if p is not None else None,
                       opposite_probability=p, confirmation_start_ns=start)
            if p is not None:
                counters['reverse_triggers'] += 1

        # Quotes and predictions are advanced in chronological order. Timers
        # represent already-submitted orders and known per-lot deadlines only.
        while qi < len(qt) or pi < len(pt) or timers:
            qtime = int(qt[qi]) if qi < len(qt) else 2**63-1
            ptime = int(pt[pi]) if pi < len(pt) else 2**63-1
            timer = timers[0] if timers else (2**63-1, 9, -1)
            event = min((qtime, 1, -1), (ptime, 2, -1), timer)
            now, kind, ident = event
            if kind in [0, 3]:
                heapq.heappop(timers)
                if kind == 0:
                    lot = lots.get(ident)
                    if lot is not None and 'trigger_ns' not in lot:
                        reason = 'session_end' if lot['clipped'] else 'deadline'
                        trigger(lot, now, reason)
                elif ident in pending:
                    pending.pop(ident); counters['entry_timeout'] += 1
                continue
            if kind == 1:
                last_q = qi; qi += 1
                if not lots and not pending and not trace:
                    continue
                available = {1: int(av[last_q]), -1: int(bv[last_q])}
                due = sorted((l for l in lots.values() if 'ready' in l and
                              now >= l['ready'] and now > l['trigger_ns']),
                             key=lambda l: (l['trigger_ns'], l['lot_id']))
                for lot in due:
                    order_side = -lot['direction']
                    if available[order_side] < 1:
                        counters['exit_depth_waits'] += 1
                        continue
                    available[order_side] -= 1
                    closing = int(bid[last_q] if lot['direction'] == 1 else ask[last_q])
                    gross = lot['direction']*(closing-lot['entry_ticks'])*TICK_VALUE
                    cash += gross-closing_cost
                    row = {k: lot.get(k) for k in TRADE_COLS}
                    row.update(exit_ns=now, exit_ticks=closing, gross_cny=gross,
                        open_fee_cny=cost.open_cny, close_fee_cny=cost.close_cny,
                        open_slippage_cny=cost.slip_ticks*TICK_VALUE,
                        close_slippage_cny=cost.slip_ticks*TICK_VALUE,
                        fee_cny=cost.fee, slippage_cny=cost.slippage, net_cny=gross-total_cost,
                        holding_seconds=(now-lot['entry_ns'])/NS,
                        decision_to_exit_seconds=(now-lot['decision_ns'])/NS,
                        exit_delay_seconds=(now-lot['trigger_ns'])/NS)
                    trades.append(row); del lots[lot['lot_id']]
                for ident, order in list(pending.items()):
                    if now < order['ready'] or now <= order['decision_ns']:
                        continue
                    del pending[ident]
                    if now > order['expiry']:
                        counters['entry_timeout'] += 1
                    elif ask[last_q]-bid[last_q] > EX.max_spread:
                        counters['entry_spread_cancel'] += 1
                    elif available[order['direction']] < 1:
                        counters['entry_depth_cancel'] += 1
                    else:
                        available[order['direction']] -= 1
                        order.update(entry_ns=now, entry_ticks=int(ask[last_q] if order['direction'] == 1 else bid[last_q]),
                                     peak=-float('inf'), confirm_start=None, last_pred=None)
                        del order['ready']
                        lots[ident] = order; cash -= opening_cost
                        counters['filled_entries'] += 1
                        heapq.heappush(timers, (order['deadline_ns'], 0, ident))
                for lot in lots.values():
                    mark = bid[last_q] if lot['direction'] == 1 else ask[last_q]
                    net = lot['direction']*(mark-lot['entry_ticks'])*TICK_VALUE-total_cost
                    lot['peak'] = max(lot['peak'], net)
                    if 'trigger_ns' in lot:
                        continue
                    if policy['stop'] is not None and net <= -policy['stop']:
                        trigger(lot, now, 'stop_loss')
                    elif policy['take'] is not None and net >= policy['take']:
                        trigger(lot, now, 'take_profit')
                    elif policy['arm'] is not None and lot['peak'] >= policy['arm'] and lot['peak']-net >= policy['back']:
                        trigger(lot, now, 'trailing')
                equity = cash
                longs = sum(l['direction'] == 1 for l in lots.values()); shorts = len(lots)-longs
                for lot in lots.values():
                    mark = bid[last_q] if lot['direction'] == 1 else ask[last_q]
                    equity += lot['direction']*(mark-lot['entry_ticks'])*TICK_VALUE-closing_cost
                peak_equity = max(peak_equity, equity); max_dd = max(max_dd, peak_equity-equity)
                day_peak = max(day_peak, equity); day_dd = max(day_dd, day_peak-equity)
                counters['max_gross_lots'] = max(counters['max_gross_lots'], len(lots))
                counters['hedged_quote_events'] += int(longs > 0 and shorts > 0)
                if trace:
                    curve.append((now, day, equity, cash, longs, shorts, len(pending)))
            else:
                p = probs[pi]; eligible = bool(qualifies[pi]); pi += 1
                stale = last_q < 0 or now-int(qt[last_q]) > NS
                if policy['scope'] != 'none':
                    candidates = []
                    for lot in lots.values():
                        if 'trigger_ns' in lot or now <= lot['entry_ns']:
                            continue
                        opposite = float(p[0] if lot['direction'] == 1 else p[2])
                        if stale or lot['last_pred'] is None or now-lot['last_pred'] > NS:
                            lot['confirm_start'] = None
                        lot['last_pred'] = now
                        if stale or opposite <= .5:
                            lot['confirm_start'] = None
                            continue
                        if lot['confirm_start'] is None:
                            lot['confirm_start'] = now
                        if now-lot['confirm_start'] >= int(policy['confirm']*NS):
                            candidates.append((lot, opposite))
                    if candidates and policy['scope'] == 'latest':
                        candidates = [max(candidates, key=lambda item: (item[0]['entry_ns'], item[0]['lot_id']))]
                    for lot, opposite in candidates:
                        trigger(lot, now, 'reverse' if policy['confirm'] == 0 else 'reverse_confirm',
                                opposite, lot['confirm_start'])
                if eligible:
                    counters['qualified_signals'] += 1
                    if stale:
                        counters['stale_blocks'] += 1
                    elif len(lots)+len(pending) >= cap:
                        counters['capacity_blocks'] += 1
                    else:
                        sign = int(signs[pi-1]) if signs is not None else (1 if p[2] > p[0] else -1)
                        nominal = now+int(policy['horizon']*NS)
                        deadline = min(nominal, s['close']-CLOSE_BUFFER*NS)
                        order = dict(lot_id=next_id, trade_date=day, session_id=s['sid'],
                            decision_ns=now, direction=sign, entry_probability=float(p[2] if sign == 1 else p[0]),
                            deadline_ns=deadline, clipped=deadline < nominal,
                            ready=now+delay, expiry=now+delay+int(EX.entry_timeout*NS))
                        pending[next_id] = order
                        heapq.heappush(timers, (order['expiry'], 3, next_id))
                        next_id += 1; counters['submitted_entries'] += 1
            counters['max_reserved_lots'] = max(counters['max_reserved_lots'], len(lots)+len(pending))
            assert len(lots)+len(pending) <= cap
        if lots:
            counters['unresolved_positions'] += len(lots)
            break
    if day is not None:
        daily.append(dict(day=day, net_cny=cash-day_start, mtm_drawdown=day_dd, trades=len(trades)-day_trade_start))
    frame = pd.DataFrame(trades, columns=TRADE_COLS)
    for c in ['prediction_ns', 'confirmation_start_ns']:
        frame[c] = pd.array([r[c] for r in trades], dtype='Int64')
    result = dict(**counters, trades=len(frame), gross_cny=float(frame.gross_cny.sum()),
        fee_cny=float(frame.fee_cny.sum()), slippage_cny=float(frame.slippage_cny.sum()),
        net_cny=float(frame.net_cny.sum()), ending_cash_cny=float(cash), mtm_drawdown=float(max_dd),
        win_rate=float((frame.net_cny > 0).mean()) if len(frame) else None,
        mean_holding_seconds=float(frame.holding_seconds.mean()) if len(frame) else None,
        model_exits=int(frame.exit_reason.isin(['reverse', 'reverse_confirm']).sum()))
    return frame, result, pd.DataFrame(daily), pd.DataFrame(curve, columns=CURVE_COLS)

