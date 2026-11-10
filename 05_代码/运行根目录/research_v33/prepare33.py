"""Update full-history cost factors, then construct eight-second return labels."""
from common33 import *
from labels32 import session_labels
from sequence33 import indices


def main():
    freeze()
    full=pd.read_parquet(ROOT/'output_v15/metadata.parquet')
    raw=np.load(ROOT/'output_v15/factors.npy',mmap_mode='r')
    factors,changed=cost_factors(raw)
    assert factors.shape==(len(full),438) and len(changed)==36
    np.testing.assert_array_equal(cost_factors(raw[:100])[0],factors[:100])
    full.to_parquet(OUT/'full_metadata.parquet',index=False)
    np.save(OUT/'full_factors.npy',factors)
    ts=full.ts_ns.to_numpy(np.int64)
    eligible=(full.spread<=EX.max_spread)&(full.close_ns-ts>20_000_000_000)
    common=eligible&(ts-full.factor_start_ns.to_numpy()>=120_000_000_000)
    cover=[]
    for sec,capacity in CAPACITY.items():
        begin=np.searchsorted(ts,np.maximum(ts-sec*10**9,full.factor_start_ns.to_numpy()))
        length=np.arange(len(full))-begin+1
        ready=(ts-full.factor_start_ns.to_numpy()>=sec*10**9)&eligible
        common&=length<=capacity
        for day in DATES:
            active=ready&full.trade_date.eq(day)
            cover.append(dict(day=day,seconds=sec,eligible_rows=int(eligible[full.trade_date.eq(day)].sum()),
                full_window_rows=int(active.sum()),max_snapshots=int(length[active].max()),
                capacity=capacity,overflow=int((active&(length>capacity)).sum())))
    csv(OUT/'window_coverage.csv',pd.DataFrame(cover))
    meta=full.loc[common].copy();meta['factor_row']=np.flatnonzero(common)
    meta=meta.reset_index(drop=True)
    books=joblib.load(ROOT/OLD['books_path'])
    notional=np.empty(len(meta))
    for sid,g in meta.groupby('session_id',sort=False):
        q=books[sid].set_index('ts_ns').loc[g.ts_ns]
        notional[g.index]=(q.bid_price1.to_numpy()+q.ask_price1.to_numpy())/2*1000
    meta['notional_cny']=notional
    assert np.isfinite(notional).all() and (notional>0).all()
    meta.to_parquet(OUT/'metadata.parquet',index=False)
    feature_hash=digest(OUT/'full_factors.npy')
    catalog=pd.DataFrame([dict(index=i,feature=n,group=group(n),cost_recomputed=n in changed)
                          for i,n in enumerate(FEATURES)])
    csv(OUT/'438_factor_catalog.csv',catalog)
    # Features are complete before future labels are read or calculated.
    labels=pd.concat([session_labels(g,books[sid],[8]) for sid,g in meta.groupby('session_id',sort=False)]).sort_index()
    for side in SIDES:
        labels[f'return_{side}']=labels[f'net_8_{side}']/notional
        labels[f'return_{side}_bps']=labels[f'return_{side}']*10000
    labels.to_parquet(OUT/'labels.parquet',index=False)
    assert digest(OUT/'full_factors.npy')==feature_hash
    rows=[]
    for day in DATES:
        mask=meta.trade_date.eq(day)
        d=labels.loc[mask&labels.direction_valid_8,'direction_8']
        for side in SIDES:
            y=labels.loc[mask,f'return_{side}_bps'].dropna()
            rows.append(dict(day=day,side=side,decisions=int(mask.sum()),valid_direction=len(d),
                up_rate=float(d.eq(2).mean()),flat_rate=float(d.eq(1).mean()),down_rate=float(d.eq(0).mean()),
                valid_net=len(y),positive_rate=float(y.gt(0).mean()),mean_bps=float(y.mean()),
                q05_bps=float(y.quantile(.05)),q95_bps=float(y.quantile(.95)),
                cancelled=int((mask&~labels.filled_8).sum())))
    csv(OUT/'label_distribution.csv',pd.DataFrame(rows))
    for sec in CAPACITY:
        ix,extra,lengths=indices(full,meta.factor_row.to_numpy(),sec)
        raw_count=full.raw_index.to_numpy()[meta.factor_row]-full.raw_index.to_numpy()[ix[:,0]]+1
        np.testing.assert_array_equal(raw_count,lengths)
    dump(OUT/'prepared.json',dict(rows=len(meta),full_rows=len(full),factors=438,changed_factors=changed,
        windows=list(CAPACITY),all_windows_same_rows=True,no_missing_snapshots=True,
        feature_files_before_labels=True,
        files={n:digest(OUT/n) for n in ['full_metadata.parquet','full_factors.npy','metadata.parquet','labels.parquet']}))
    print('PREPARED',len(meta),'rows',len(changed),'cost factors',flush=True)


if __name__=='__main__':main()
