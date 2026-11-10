"""New threshold targets from immutable v40 maxima; no raw-label rebuild."""
from common42 import *


def main():
    folders()
    source = pd.read_parquet(V40/'labels.parquet')
    assert digest(V40/'labels.parquet') == read(V40/'labels_ready.json')['labels_sha256']
    meta = pd.read_parquet(V38/'metadata.parquet')
    old = pd.read_parquet(V39/'labels.parquet')
    pd.testing.assert_frame_equal(source[['ts_ns', 'trade_date', 'session_id']],
                                  meta[['ts_ns', 'trade_date', 'session_id']])
    # v39 auxiliary labels are stored by row, without identity columns.
    # Bind that row order to the metadata hash frozen by its producer.
    key = str((V38/'metadata.parquet').relative_to(WORKSPACE))
    assert read(V39/'plan.json')['input_hashes'][key] == digest(V38/'metadata.parquet')
    pd.testing.assert_index_equal(old.index, meta.index)
    labels = threshold_labels(source, MIN_NET_CNY)
    # All auxiliary heads, including one-minute volatility, must end before
    # fitting/calibration boundaries, not only the ten-second binary targets.
    labels['last_ns'] = np.maximum(source.last_ns, old.last_ns)
    path = OUT/'labels.parquet'
    if path.exists():
        pd.testing.assert_frame_equal(pd.read_parquet(path), labels)
    else:
        labels.to_parquet(path, index=False)
    ready = dict(binary_targets=BINARY, labels_sha256=digest(path), rows=len(labels),
                 min_net_cny=MIN_NET_CNY, cost_basis='fixed roundtrip fee20+slippage100',
                 source_hashes={str(p.relative_to(WORKSPACE)):digest(p) for p in
                                [V40/'labels.parquet', V39/'labels.parquet', V38/'metadata.parquet']})
    if (OUT/'labels_ready.json').exists():
        assert read(OUT/'labels_ready.json') == ready
    else:
        dump(OUT/'labels_ready.json', ready)
    rows = []
    peak = source[['max_net_within10_long_cny', 'max_net_within10_short_cny']].to_numpy(float)
    for day in ['all', 'final', *meta.trade_date.unique()]:
        scope = np.ones(len(meta), bool) if day == 'all' else meta.trade_date.isin(
            FOLDS['final'][1] if day == 'final' else [day]).to_numpy()
        valid = scope & np.isfinite(peak).all(1)
        for floor in [0., 60., 120., 180., 240.]:
            hits = (peak > 0).any(1) if floor == 0 else (peak >= floor).any(1)
            rows.append(dict(day=day, min_net_cny=floor, total=int(scope.sum()),
                             valid=int(valid.sum()), opportunities=int((hits & valid).sum()),
                             rate=float(hits[valid].mean())))
    csv(OUT/'label_rates.csv', pd.DataFrame(rows))
    print(pd.DataFrame(rows).query("day == 'final'").to_string(index=False))


if __name__ == '__main__':
    main()
