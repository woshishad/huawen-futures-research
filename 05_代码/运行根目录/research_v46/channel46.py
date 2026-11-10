"""Causal completed-bin channels, raw-event generation and nested entry masks."""
from common46 import *


def channel(qt, bid, ask, window=30):
    mid2 = np.asarray(bid, dtype=np.int64) + np.asarray(ask, dtype=np.int64)
    qt = np.asarray(qt, dtype=np.int64)
    secs = qt // NS
    blocks = np.r_[0, np.cumsum(np.diff(qt) > 2*NS)]
    hi = np.full(len(qt), np.nan); lo = hi.copy()
    for block in np.unique(blocks):
        idx = np.flatnonzero(blocks == block)
        bars = pd.DataFrame({'sec': secs[idx], 'p': mid2[idx]}).groupby('sec').p.agg(['max', 'min'])
        bars = bars.reindex(np.arange(secs[idx[0]], secs[idx[-1]]+1))
        upper = bars['max'].rolling(window, min_periods=window).max().shift(1)
        lower = bars['min'].rolling(window, min_periods=window).min().shift(1)
        hi[idx] = upper.reindex(secs[idx]).to_numpy()
        lo[idx] = lower.reindex(secs[idx]).to_numpy()
    ready = np.isfinite(hi) & np.isfinite(lo)
    region = np.where(ready & (mid2 >= hi+2), 1, np.where(ready & (mid2 <= lo-2), -1, 0))
    previous_region = np.r_[0, region[:-1]]
    price_change = np.r_[0, np.diff(mid2)]
    event = np.where((region != 0) & (region != previous_region) & (region*price_change > 0), region, 0)
    return pd.DataFrame(dict(ts_ns=qt, channel_high_ticks=hi/2, channel_low_ticks=lo/2,
                             channel_ready=ready, raw_region=region, event_sign=event))


def attach(frame, books):
    parts=[];coverage=[]
    for sid,g in frame.groupby('session_id',sort=False):
        qt,bid,ask,bv,av=book_arrays(books[sid]);c=channel(qt,bid,ask)
        c=c.set_index('ts_ns');g=g.copy()
        assert g.ts_ns.is_unique and g.ts_ns.is_monotonic_increasing
        g=g.join(c,on='ts_ns',validate='one_to_one');assert g.channel_ready.notna().all()
        parts.append(g)
        coverage.append(dict(day=str(g.trade_date.iloc[0]),session_id=sid,quotes=len(qt),
                             ready_quotes=int(c.channel_ready.sum()),raw_events=int(c.event_sign.ne(0).sum()),
                             prediction_points=len(g),common_events=int(g.event_sign.ne(0).sum())))
    return pd.concat(parts,ignore_index=True),pd.DataFrame(coverage)


def masks(frame, config, slip=.5):
    sign=frame.event_sign.to_numpy(int)
    q=np.where(sign==1,frame.p_cost_long,frame.p_cost_short)
    magnitude=np.where(sign==1,frame.max_up10_bps,frame.max_down10_bps)*frame.notional_cny.to_numpy()/10000
    cost=frame.spread.to_numpy()*100+20+2*slip*100
    opportunity=q>=config['cost_p'];amplitude=magnitude>config['amplitude_multiple']*cost
    p=frame[['p_down','p_flat','p_up']].to_numpy()
    winner=np.argmax(p,axis=1);desired=np.where(sign==1,2,0)
    direction=(winner==desired)&(p[np.arange(len(p)),desired]>=config['direction_p'])
    g1=sign!=0;g2=g1&opportunity&amplitude;g3=g2&direction
    return dict(G1=g1,G2=g2,G3=g3,opportunity=opportunity,amplitude=amplitude,direction=direction)
