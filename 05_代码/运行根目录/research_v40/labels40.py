"""Net-profitable liquidation quotes between delayed entry and decision + 10s.

This is a path opportunity label, not a realized exit-policy payoff. Prices in
the array interface are in ticks, while all reported payoffs are in CNY/lot.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

NS = 1_000_000_000
BINARY = ['opportunity10_long', 'opportunity10_short', 'opportunity10_either']


@dataclass(frozen=True)
class OpportunitySpec:
    horizon_seconds: float = 10.
    latency_seconds: float = .1
    entry_timeout_seconds: float = 2.
    max_spread_ticks: float = 3.
    tick_value_cny: float = 100.
    open_fee_cny: float = 20.
    close_fee_cny: float = 0.
    slip_ticks_per_side: float = .5
    max_gap_seconds: float = 2.
    endpoint_stale_seconds: float = 1.
    witness_wait_seconds: float = 2.

    @property
    def roundtrip_cost_cny(self):
        return self.open_fee_cny + self.close_fee_cny + 2 * self.slip_ticks_per_side * self.tick_value_cny


def session_labels(meta, arrays, spec=OpportunitySpec()):
    """Preserve every decision row; missing future paths remain NaN targets.

    arrays = (timestamp_ns, bid_ticks, ask_ticks, bid_depth, ask_depth).
    Entry follows v39: first snapshot >= t+100ms, canceled if late, too wide,
    or opening depth < 1. A successful entry is fixed for the entire path;
    the label cannot choose another future entry to improve its outcome.
    """
    qt, bid, ask, bv, av = [np.asarray(a) for a in arrays]
    if not len(qt) or any(len(a) != len(qt) for a in (bid, ask, bv, av)):
        raise ValueError('Empty or mismatched book arrays')
    if qt.dtype.kind not in 'iu' or np.any(np.diff(qt) <= 0):
        raise ValueError('Quote timestamps must be strictly increasing integer nanoseconds')
    if not all(np.isfinite(a).all() for a in (bid, ask, bv, av)):
        raise ValueError('Nonfinite book values')
    if np.any(bid <= 0) or np.any(ask < bid) or np.any(bv < 0) or np.any(av < 0):
        raise ValueError('Invalid prices or depths')
    t = meta.ts_ns.to_numpy(np.int64)
    current = np.searchsorted(qt, t)
    if np.any(current >= len(qt)) or not np.array_equal(qt[current], t):
        raise ValueError('Every decision must match a quote in this session')
    notional = meta.notional_cny.to_numpy(float)
    if np.any(~np.isfinite(notional)) or np.any(notional <= 0):
        raise ValueError('Decision-time notional must be positive and finite')

    deadline = t + round(spec.horizon_seconds * NS)
    end = np.searchsorted(qt, deadline, side='right') - 1
    witness = np.searchsorted(qt, deadline)
    ws = np.minimum(witness, len(qt) - 1)
    gaps = np.r_[0, np.cumsum(np.diff(qt) > round(spec.max_gap_seconds * NS))]
    complete = (witness < len(qt)) & (deadline < meta.close_ns.to_numpy(np.int64))
    complete &= deadline - qt[end] <= round(spec.endpoint_stale_seconds * NS)
    complete &= qt[ws] - deadline <= round(spec.witness_wait_seconds * NS)
    complete &= qt[ws] < meta.close_ns.to_numpy(np.int64)
    complete &= gaps[ws] == gaps[current]

    entry = np.searchsorted(qt, t + round(spec.latency_seconds * NS))
    es = np.minimum(entry, len(qt) - 1)
    timely = (entry < len(qt)) & (qt[es] <= deadline)
    timely &= qt[es] <= t + round((spec.latency_seconds + spec.entry_timeout_seconds) * NS)
    timely &= ask[es] - bid[es] <= spec.max_spread_ticks
    result = meta[['ts_ns', 'trade_date', 'session_id']].copy()
    result['path_complete10'] = complete
    # Even a positive hit uses the full observation window for validity and max
    # diagnostics. Never purge at first_hit; that would understate future use.
    result['last_ns'] = np.where(complete, qt[ws], deadline + round(spec.witness_wait_seconds * NS))
    for side, sign, opening, closing, opening_depth, closing_depth in [
        ('long', 1, ask, bid, av, bv), ('short', -1, bid, ask, bv, av)
    ]:
        filled = timely & (opening_depth[es] >= 1)
        peak = np.full(len(meta), np.nan)
        first = np.full(len(meta), -1, dtype=np.int64)
        peak_time = first.copy()
        status = np.full(len(meta), 'incomplete_path', dtype=object)
        for j in np.flatnonzero(complete):
            if not filled[j]:
                peak[j] = 0.
                status[j] = 'not_filled'
                continue
            ix = np.arange(entry[j], end[j] + 1)
            ix = ix[closing_depth[ix] >= 1]
            if not len(ix):
                status[j] = 'no_exit_depth'
                continue
            net = sign * (closing[ix] - opening[entry[j]]) * spec.tick_value_cny - spec.roundtrip_cost_cny
            k = int(np.argmax(net))
            peak[j], peak_time[j] = net[k], qt[ix[k]]
            hits = ix[net > 0]
            if len(hits):
                first[j] = qt[hits[0]]
            status[j] = 'observed'
        result[f'opportunity10_{side}'] = np.where(np.isfinite(peak), (peak > 0).astype(float), np.nan)
        result[f'max_net_within10_{side}_cny'] = peak
        result[f'max_net_within10_{side}_bps'] = peak / notional * 10000
        result[f'filled_{side}'] = filled
        result[f'status_{side}'] = status
        for name, stamps in [('entry', np.where(filled, qt[es], -1)),
                             ('first_profit', first), ('max_net', peak_time)]:
            # Preserve nanosecond precision: do not pass through float64 NaNs.
            s = pd.Series(stamps, index=meta.index, dtype='Int64')
            result[f'{name}_{side}_ns'] = s.mask(s < 0)
        result[f'first_profit_{side}_seconds'] = np.where(first >= 0, (first - t) / NS, np.nan)

    long, short = [result[f'opportunity10_{s}'].to_numpy() for s in ['long', 'short']]
    paired = np.isfinite(long) & np.isfinite(short)
    # Conservative common domain: either/state is unknown if either side is
    # unknown, keeping long/short/either statistics on an explicit denominator.
    result['opportunity10_either'] = np.where(paired, np.maximum(long, short), np.nan)
    state = np.full(len(meta), 'unknown', dtype=object)
    state[paired & (long == 0) & (short == 0)] = 'none'
    state[paired & (long == 1) & (short == 0)] = 'long_only'
    state[paired & (long == 0) & (short == 1)] = 'short_only'
    state[paired & (long == 1) & (short == 1)] = 'both'
    result['opportunity10_state'] = state
    return result
