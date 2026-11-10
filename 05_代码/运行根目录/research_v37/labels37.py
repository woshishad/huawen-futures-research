"""Single-lot executable policy targets; independent account tests check timing."""
from common37 import *
import time


def resolve_label(row, arrays, side, policy):
    qt, bid, ask, bv, av = arrays
    now = int(row.ts_ns); delay = int(EX.latency*NS); n = len(qt)
    e = int(np.searchsorted(qt, now+delay))
    expiry = now+delay+int(EX.entry_timeout*NS)
    timely = e < n and qt[e] <= expiry
    occupied = int(qt[e]) if timely else expiry
    known = row.spread <= EX.max_spread+1e-6 and row.close_ns-now > ENTRY_REMAINING*NS
    filled = timely and known and ask[e]-bid[e] <= EX.max_spread and (av[e] if side == 1 else bv[e]) >= 1
    result = dict(net=0., filled=bool(filled), valid=True, last_ns=occupied, entry_ns=-1, exit_ns=-1)
    if not filled:
        return result
    opening = int(ask[e] if side == 1 else bid[e])
    deadline = min(now+policy['horizon']*NS, int(row.close_ns)-CLOSE_BUFFER*NS)
    end = int(np.searchsorted(qt, deadline))
    mark = bid[e:end] if side == 1 else ask[e:end]
    values = side*(mark-opening)*TICK_VALUE-COST.fee-COST.slippage
    hits = values <= -policy['stop']
    if policy['take'] is not None:
        hits |= values >= policy['take']
    if policy['arm'] is not None and len(values):
        peak = np.maximum.accumulate(values)
        hits |= (peak >= policy['arm']) & (peak-values >= policy['back'])
    first = np.flatnonzero(hits)
    trigger = int(qt[e+first[0]]) if len(first) else deadline
    x = int(np.searchsorted(qt, trigger+delay))
    while x < n and (bv[x] if side == 1 else av[x]) < 1:
        x += 1
    result.update(entry_ns=int(qt[e]), last_ns=int(qt[x]) if x < n else trigger+delay)
    if x >= n:
        result.update(net=np.nan, valid=False)
        return result
    closing = int(bid[x] if side == 1 else ask[x])
    current = int(np.searchsorted(qt, now))
    gap = np.diff(qt[current:x+1]).max(initial=0)
    valid = gap <= 2*NS and qt[x]-trigger-delay <= 2*NS
    result.update(net=float(side*(closing-opening)*TICK_VALUE-COST.fee-COST.slippage) if valid else np.nan,
                  valid=bool(valid), exit_ns=int(qt[x]))
    return result


def main():
    freeze(); started = time.monotonic()
    for n, h in read(OUT / 'features_ready.json')['files'].items():
        assert digest(OUT / n) == h
    meta = pd.read_parquet(OUT / 'metadata.parquet')
    anchors = meta.assign(bucket=meta.ts_ns//(2*NS)).drop_duplicates(['session_id', 'bucket']).index
    books = joblib.load(ROOT / OLD['books_path']); records = []
    for sid, g in meta.loc[anchors].groupby('session_id', sort=False):
        arrays = book_arrays(books[sid])
        for r in g.itertuples():
            item = dict(row_id=r.Index, ts_ns=int(r.ts_ns), trade_date=r.trade_date, last_ns=0, valid=True)
            for name, policy in POLICIES.items():
                for side, sign in [('long', 1), ('short', -1)]:
                    q = resolve_label(r, arrays, sign, policy)
                    target = f'{name}_{side}'
                    item[target] = q['net']
                    item[f'filled_{target}'] = q['filled']
                    item[f'end_{target}'] = q['last_ns']
                    item['last_ns'] = max(item['last_ns'], q['last_ns'])
                    item['valid'] &= q['valid']
            records.append(item)
        print('LABELS', sid, len(records), round(time.monotonic()-started, 1), flush=True)
    labels = pd.DataFrame(records)
    labels.to_parquet(OUT / 'labels.parquet', index=False)
    stats = []
    for day, g in labels.groupby('trade_date'):
        for target in TARGETS:
            y = g.loc[g.valid, target]
            gains = y[y > 0]; losses = -y[y <= 0]
            gain = gains.mean(); loss = losses.mean()
            stats.append(dict(day=day, target=target, samples=len(y), positive_rate=(y > 0).mean(),
                              mean_net=y.mean(), mean_gain=gain, mean_loss=loss,
                              breakeven_win_rate=loss/(gain+loss), invalid=int((~g.valid).sum())))
    csv(OUT / 'label_distribution.csv', pd.DataFrame(stats))
    dump(OUT / 'labels_ready.json', dict(anchors=len(labels), valid=int(labels.valid.sum()),
         seconds=time.monotonic()-started, sha256=digest(OUT / 'labels.parquet')))


if __name__ == '__main__':
    main()
