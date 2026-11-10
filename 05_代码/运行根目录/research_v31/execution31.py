"""Causal factor exits using the same fractional-slippage cash ledger."""
from common31 import *


def close_at(base, arrays, side, trigger, reason, ex=EX, cost=COST):
    qt, bid, ask, _, _ = arrays
    delay = int(ex.latency * 1e9)
    j = int(np.searchsorted(qt, trigger + delay, side='left' if delay else 'right'))
    q = dict(base, trigger_ns=trigger, prediction_ns=trigger, reason=reason)
    if j >= len(qt):
        q.update(exit_ns=None, net_cny=np.nan)
        return q
    e = int(np.searchsorted(qt, base['entry_ns']))
    sign = 1 if side == 'long' else -1
    opening = int(round(base['entry_price']/TICK))
    closing = int(bid[j] if sign == 1 else ask[j])
    marks = bid[e:j+1] if sign == 1 else ask[e:j+1]
    path = np.r_[0., sign*(marks-opening)*TICK_VALUE-cost.fee-cost.slippage]
    q.update(exit_ns=int(qt[j]), exit_price=closing*TICK,
        effective_exit_price=(closing-sign*cost.slip_ticks)*TICK,
        gross_cny=float(sign*(closing-opening)*TICK_VALUE), net_cny=float(path[-1]),
        path_min=float(path.min()), path_max=float(path.max()),
        path_drawdown=float((np.maximum.accumulate(path)-path).max()),
        max_quote_gap=float(np.diff(qt[e:j+1]).max()/1e9) if j > e else 0.)
    return q


def factor_resolve(row, arrays, side, pol, obs=None, ex=EX, cost=COST):
    base = resolve(row, arrays, side, pol, None, ex, cost)
    if not base['filled'] or base['exit_ns'] is None:
        return base
    assert obs is not None
    qt, bid, ask, _, _ = arrays
    sign = 1 if side == 'long' else -1
    e = int(np.searchsorted(qt, base['entry_ns']))
    opening = int(round(base['entry_price']/TICK))
    candidates = obs[(obs.ts_ns > base['entry_ns']) & (obs.ts_ns < base['trigger_ns'])]
    starts, last = {}, None
    for r in candidates.itertuples(index=False):
        t = int(r.ts_ns)
        k = int(np.searchsorted(qt, t, side='right')-1)
        if k < e or t-int(qt[k]) > 1_000_000_000:
            starts, last = {}, None
            continue
        if last is None or t-last > 1_000_000_000:
            starts = {}
        last = t
        own, other = (r.p_up, r.p_down) if sign == 1 else (r.p_down, r.p_up)
        pressure = sign*r.ofi1_3s < 0 and sign*r.weighted_imbalance < -.1 and sign*r.micro_offset < 0
        conditions = {'direction_decay': own < .33 or other-own >= .1,
                      'book_reversal': pressure,
                      'momentum_stall': t-base['entry_ns'] >= 15_000_000_000 and sign*r.momentum_3s <= 0 and own < .4}
        for name, hit in conditions.items():
            if not hit:
                starts.pop(name, None)
            else:
                starts.setdefault(name, t)
                if t-starts[name] >= 2_000_000_000:
                    return close_at(base, arrays, side, t, name, ex, cost)
        marks = bid[e:k+1] if sign == 1 else ask[e:k+1]
        net = sign*(marks-opening)*TICK_VALUE-cost.fee-cost.slippage
        if net.max() >= .2*TICK_VALUE and net.max()-net[-1] >= TICK_VALUE and (other > own or pressure):
            return close_at(base, arrays, side, t, 'profit_pullback', ex, cost)
    return base
