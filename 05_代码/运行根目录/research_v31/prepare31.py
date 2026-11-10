"""Rebuild fixed-horizon targets and verify existing exact-cost policy targets."""
from common31 import *


def main():
    freeze()
    if (OUT / 'prepared.json').exists():
        print('PREPARED CACHE', read(OUT / 'prepared.json'), flush=True)
        return
    meta = pd.read_parquet(V30 / 'metadata.parquet')
    original = pd.read_parquet(ROOT / 'output_v15/metadata.parquet')
    indexes = pd.Index(original.ts_ns).get_indexer(meta.ts_ns)
    assert (indexes >= 0).all()
    raw = np.load(ROOT / 'output_v15/factors.npy', mmap_mode='r')
    x, changed = cost_factors(raw[indexes])
    np.testing.assert_array_equal(x, np.load(V30 / 'factors.npy', mmap_mode='r'))
    meta['factor_row'] = indexes
    old_labels = pd.read_parquet(V30 / 'labels.parquet')
    np.testing.assert_array_equal(old_labels.ts_ns, meta.ts_ns)
    labels = old_labels.copy()
    for h in [5, 8, 10, 30, 60, 120]:
        for s in SIDES:
            labels[f'fixed{h}_{s}'] = np.nan
    books = joblib.load(ROOT / OLD['books_path'])
    for sid, g in meta.groupby('session_id', sort=False):
        qt, bid, ask, bv, av = book_arrays(books[sid])
        t = g.ts_ns.to_numpy(np.int64)
        entry = np.searchsorted(qt, t + int(EX.latency * 1e9))
        safe = np.minimum(entry, len(qt) - 1)
        filled = ((entry < len(qt)) & (qt[safe] <= t + int((EX.latency + EX.entry_timeout) * 1e9)) &
                  (ask[safe] - bid[safe] <= EX.max_spread) & (np.minimum(bv[safe], av[safe]) >= 1))
        for h in [5, 8, 10, 30, 60, 120]:
            deadline = np.minimum(t + int(h * 1e9), g.close_ns.to_numpy(np.int64) - 2_000_000_000)
            exit_idx = np.searchsorted(qt, deadline + int(EX.latency * 1e9))
            resolved = (exit_idx < len(qt)) & filled
            xs = np.minimum(exit_idx, len(qt) - 1)
            for s in SIDES:
                y = np.full(len(g), np.nan)
                y[~filled] = 0.
                gross = bid[xs] - ask[safe] if s == 'long' else bid[safe] - ask[xs]
                y[resolved] = gross[resolved] - 1.2
                labels.loc[g.index, f'fixed{h}_{s}'] = y
            labels.loc[g.index, 'last_ns'] = np.maximum(labels.last_ns.iloc[g.index],
                np.where(resolved, qt[xs], t + int((EX.latency + EX.entry_timeout) * 1e9)))
    v21 = WORKSPACE / '04_实验结果/v21_方向波动联合过滤/方向振幅标签.parquet'
    direction = pd.read_parquet(v21).set_index('ts_ns').loc[meta.ts_ns]
    for c in direction.columns:
        if c not in labels and c not in META:
            labels[c] = direction[c].to_numpy()
    # The former excursion targets used 480 CNY cost. These fixed-window extrema
    # have unchanged fills, so the exact 360 CNY cost difference is additive.
    ex_path = WORKSPACE / '04_实验结果/v22_多空空间风险过滤/多空净空间标签.parquet'
    excursions = pd.read_parquet(ex_path).set_index('ts_ns').loc[meta.ts_ns]
    for s in SIDES:
        labels[f'mfe_{s}'] = excursions[f'mfe_net_{s}'].to_numpy() + 3.6
        # Clipped MAE cannot be inverted. Recompute minima directly below.
        labels[f'mae_{s}'] = np.nan
    for sid, g in meta.groupby('session_id', sort=False):
        qt, bid, ask, bv, av = book_arrays(books[sid])
        for r in g.itertuples():
            if not bool(excursions.loc[r.ts_ns, 'resolved']):
                continue
            e = int(np.searchsorted(qt, r.ts_ns + int(EX.latency * 1e9)))
            end = int(np.searchsorted(qt, r.ts_ns + 8_000_000_000, side='right'))
            exits = np.searchsorted(qt, qt[e:end] + int(EX.latency * 1e9))
            exits = exits[(exits < end) & (exits > e)]
            if not len(exits):
                continue
            for s in SIDES:
                net = (bid[exits] - ask[e] if s == 'long' else bid[e] - ask[exits]) - 1.2
                np.testing.assert_allclose(net.max(), labels.loc[r.Index, f'mfe_{s}'], atol=1e-9)
                labels.loc[r.Index, f'mae_{s}'] = max(0., -net.min())
    checks = []
    for i in np.unique(np.linspace(0, len(meta) - 1, 151).astype(int)):
        row = meta.iloc[i]
        arrays = book_arrays(books[row.session_id])
        for h in [8, 30, 60, 120]:
            for s in SIDES:
                q = resolve(row, arrays, s, policy(h))
                y = q['net_cny'] / TICK_VALUE if q['filled'] else 0.
                np.testing.assert_allclose(y, labels.loc[i, f'h{h}_{s}'], equal_nan=True)
                checks.append(dict(row=int(i), horizon=h, side=s, checked=True))
    meta.to_parquet(OUT / 'metadata.parquet', index=False)
    labels.to_parquet(OUT / 'labels.parquet', index=False)
    np.save(OUT / 'factors.npy', x)
    csv(OUT / 'label_checks.csv', pd.DataFrame(checks))
    summary = []
    targets = [c for c in labels if re.match(r'^(h\d+|fixed\d+|mfe|mae)_(long|short)$', c)]
    for day in DATES:
        for c in targets:
            y = labels.loc[meta.trade_date.eq(day), c].dropna()
            summary.append(dict(day=day, target=c, samples=len(y), positive_rate=float((y > 0).mean()),
                                mean_ticks=float(y.mean()), q95=float(y.quantile(.95))))
    csv(OUT / 'label_distribution.csv', pd.DataFrame(summary))
    dump(OUT / 'prepared.json', dict(rows=len(meta), factors=len(FEATURES), changed_factors=changed,
         policy_scalar_checks=len(checks), inputs={str(p.relative_to(WORKSPACE)): digest(p)
         for p in [V30 / 'labels.parquet', ROOT / 'output_v15/factors.npy', v21, ex_path]}))
    print('PREPARED', len(meta), len(checks), 'direction columns', list(direction.columns), flush=True)


if __name__ == '__main__':
    main()
