"""Causal feature expansion precedes independently masked future targets."""
from common38 import *


def expanded(full, base):
    idx = {n:i for i,n in enumerate(FEATURES)}
    names, values = [], []
    def add(name, value):
        names.append('v38_'+name); values.append(np.asarray(value, dtype=np.float32))
    ts = full.ts_ns.to_numpy(np.int64)
    sessions = full.session_id.str.split('_').str[-1]
    lengths = sessions.map({'夜盘':19800, '早盘一':4500, '早盘二':3600, '午盘':5400}).to_numpy()
    remaining = (full.close_ns.to_numpy()-ts)/NS
    elapsed = lengths-remaining
    assert np.isfinite(lengths).all() and (elapsed>=0).all()
    clock = pd.to_datetime(ts, utc=True).tz_convert('Asia/Shanghai')
    seconds = clock.hour.to_numpy()*3600+clock.minute.to_numpy()*60+clock.second.to_numpy()
    add('minutes_since_scheduled_open', elapsed/60)
    add('minutes_to_scheduled_close', remaining/60)
    add('log_seconds_since_open', np.log1p(elapsed))
    add('log_seconds_to_close', np.log1p(remaining))
    add('clock_sin', np.sin(2*np.pi*seconds/86400))
    add('clock_cos', np.cos(2*np.pi*seconds/86400))
    add('weekday_sin', np.sin(2*np.pi*pd.to_datetime(full.trade_date).dt.dayofweek/7))
    add('weekday_cos', np.cos(2*np.pi*pd.to_datetime(full.trade_date).dt.dayofweek/7))
    for sec in [60, 300, 900]:
        add(f'first_{sec}s', elapsed<=sec); add(f'last_{sec}s', remaining<=sec)
    add('morning', sessions.isin(['早盘一','早盘二']))
    add('afternoon', sessions.eq('午盘')); add('night', sessions.eq('夜盘'))
    spread = base[:,idx['spread']]; cost = spread+1.2
    for h in [3,10,30]:
        mom = base[:,idx[f'momentum_{h}s']]; vol = base[:,idx[f'realized_vol_{h}s']]
        flow = base[:,idx[f'signed_flow_{h}s']]; imbalance = base[:,idx['imbalance_l1']]
        add(f'trend_risk_{h}', mom/(1+vol))
        add(f'flow_trend_{h}', np.tanh(flow)*mom/(1+vol))
        add(f'pressure_trend_{h}', imbalance*mom/cost)
        add(f'close_risk_{h}', vol/(1+remaining/60))
    core = ['imbalance_l1', 'weighted_imbalance', 'micro_offset', 'spread',
            'depth_log', 'momentum_3s', 'momentum_10s', 'signed_flow_3s',
            'signed_flow_10s', 'realized_vol_10s', 'trade_activity', 'volume_acceleration']
    for sec in [15,60]:
        for name in core:
            avg = np.empty(len(full)); sd = np.empty(len(full))
            for _, g in full.groupby(['session_id','factor_block'], sort=False):
                rows=g.index.to_numpy()
                s=pd.Series(base[rows,idx[name]],index=pd.to_datetime(ts[rows]))
                r=s.rolling(f'{sec}s',closed='both',min_periods=1)
                avg[rows]=r.mean();sd[rows]=r.std(ddof=0).fillna(0)
            add(f'{name}_mean_{sec}',avg);add(f'{name}_std_{sec}',sd)
    a=np.column_stack([base,*values]).astype(np.float32)
    assert np.isfinite(a).all() and len(set(FEATURES+names))==a.shape[1]
    return a, FEATURES+names


def window_indices(full, rows, seconds):
    rows=np.asarray(rows,dtype=np.int64);ts=full.ts_ns.to_numpy(np.int64)
    assert (ts[rows]-full.factor_start_ns.to_numpy()[rows]>=seconds*NS).all()
    begin=np.searchsorted(ts,ts[rows]-seconds*NS)
    lengths=rows-begin+1;capacity=int(lengths.max())
    ix=begin[:,None]+np.arange(capacity)[None,:]
    present=ix<=rows[:,None];ix=np.minimum(ix,rows[:,None])
    extra=np.stack([(ts[rows,None]-ts[ix])/(60*NS),full.gap_seconds.to_numpy()[ix]/5.,present],axis=-1).astype(np.float32)
    extra[~present]=0.
    assert (full.factor_block.to_numpy()[ix[:,0]]==full.factor_block.to_numpy()[rows]).all()
    assert (full.session_id.to_numpy()[ix[:,0]]==full.session_id.to_numpy()[rows]).all()
    return ix,extra,lengths


def future_labels(meta, old, books):
    out=pd.DataFrame(index=meta.index)
    out['direction']=old.direction_8.to_numpy(int)
    for side in ['long','short']:
        out[f'net8_{side}_bps']=old[f'return_{side}_bps'].to_numpy()
    for n in TARGETS[2:]:out[n]=np.nan
    out['last_ns']=old.last_ns_8.to_numpy(np.int64)
    for sid,g in meta.groupby('session_id',sort=False):
        qt,bid,ask,bv,av=book_arrays(books[sid]);mid=(bid+ask)/2.;n=len(qt)
        jumps=np.r_[0,np.cumsum(np.diff(qt)>5*NS)]
        squared=np.r_[0,np.cumsum(np.diff(mid)**2)]
        for row in g.itertuples():
            t=int(row.ts_ns);i=int(np.searchsorted(qt,t));den=row.notional_cny
            assert qt[i]==t
            immediate=int(np.searchsorted(qt,t+int(.1*NS)))
            later=int(np.searchsorted(qt,t+int(8.1*NS)))
            if (later<n and immediate<n and qt[immediate]<=t+int(2.1*NS)
                and qt[later]<=t+int(10.1*NS) and qt[later]<row.close_ns
                and jumps[later]==jumps[i]):
                if bv[immediate]>=1 and bv[later]>=1:
                    out.loc[row.Index,'carry8_long_bps']=(bid[later]-bid[immediate])*TICK_VALUE/den*10000
                if av[immediate]>=1 and av[later]>=1:
                    out.loc[row.Index,'carry8_short_bps']=(ask[immediate]-ask[later])*TICK_VALUE/den*10000
            end=int(np.searchsorted(qt,t+60*NS,side='right'))-1
            witness=int(np.searchsorted(qt,t+60*NS))
            if (witness<n and t+60*NS<row.close_ns and t+60*NS-qt[end]<=NS
                and qt[witness]-(t+60*NS)<=2*NS and jumps[witness]==jumps[i]):
                path=mid[i:end+1]
                out.loc[row.Index,'range60_bps']=(path.max()-path.min())*TICK_VALUE/den*10000
                out.loc[row.Index,'rv60_bps']=np.sqrt(squared[end]-squared[i])*TICK_VALUE/den*10000
            # Conservative known horizon for purging, including label observation tolerance.
            out.loc[row.Index,'last_ns']=max(int(out.loc[row.Index,'last_ns']),t+63*NS)
    return out


def main():
    freeze()
    meta=pd.read_parquet(v33.OUT/'metadata.parquet')
    full=pd.read_parquet(v33.OUT/'full_metadata.parquet')
    base=np.load(v33.OUT/'full_factors.npy',mmap_mode='r')
    x,names=expanded(full,base)
    np.save(OUT/'factors.npy',x)
    meta.to_parquet(OUT/'metadata.parquet',index=False)
    full.to_parquet(OUT/'full_metadata.parquet',index=False)
    csv(OUT/'feature_catalog.csv',pd.DataFrame(dict(index=np.arange(len(names)),feature=names,added=np.arange(len(names))>=438)))
    rows=[]
    for sec in WINDOWS:
        ix,_,length=window_indices(full,meta.factor_row.to_numpy(),sec)
        for day in meta.trade_date.unique():
            mask=meta.trade_date.eq(day).to_numpy()
            rows.append(dict(day=day,seconds=sec,rows=int(mask.sum()),min_snapshots=int(length[mask].min()),max_snapshots=int(length[mask].max()),mean_snapshots=float(length[mask].mean())))
    csv(OUT/'window_coverage.csv',pd.DataFrame(rows))
    info=dict(count=len(names),names=names,rows=len(meta),full_rows=len(full),features_before_labels=True,
              files={n:digest(OUT/n) for n in ['factors.npy','metadata.parquet','full_metadata.parquet','feature_catalog.csv']})
    dump(OUT/'features_ready.json',info)
    print('FEATURES_READY',x.shape,flush=True)
    old=pd.read_parquet(v33.OUT/'labels.parquet');books=joblib.load(ROOT/OLD['books_path'])
    labels=future_labels(meta,old,books);labels.to_parquet(OUT/'labels.parquet',index=False)
    summary=[]
    for day in meta.trade_date.unique():
        g=labels[meta.trade_date.eq(day)]
        for name in ['direction',*TARGETS]:
            y=g[name];good=y.ge(0) if name=='direction' else y.notna()
            summary.append(dict(day=day,target=name,total=len(g),valid=int(good.sum()),coverage=float(good.mean()),mean=float(y[good].mean()),positive_rate=float(y[good].gt(0).mean())))
    csv(OUT/'label_coverage.csv',pd.DataFrame(summary))
    assert digest(OUT/'factors.npy')==info['files']['factors.npy']
    dump(OUT/'labels_ready.json',dict(hash=digest(OUT/'labels.parquet'),independent_masks=True))
    print('LABELS_READY',len(labels),flush=True)


if __name__=='__main__':main()
