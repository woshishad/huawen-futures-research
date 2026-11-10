"""Separate midpoint direction from executable, cost-adjusted order returns."""
from common32 import *


def session_labels(meta, quotes, horizons=HORIZONS):
    qt,bid,ask,bv,av=book_arrays(quotes)
    n=len(qt);t=meta.ts_ns.to_numpy(np.int64)
    current=np.searchsorted(qt,t)
    assert np.array_equal(qt[current],t)
    mid=(bid+ask)/2
    gaps=np.r_[0,np.cumsum(np.diff(qt)>2_000_000_000)]
    entry=np.searchsorted(qt,t+int(EX.latency*1e9))
    es=np.minimum(entry,n-1)
    timely=(entry<n)&(qt[es]<=t+int((EX.latency+EX.entry_timeout)*1e9))
    filled=timely&(ask[es]-bid[es]<=EX.max_spread)&(np.minimum(bv[es],av[es])>=1)
    output=dict(ts_ns=t)
    for h in horizons:
        deadline=t+int(h*1e9)
        end=np.searchsorted(qt,deadline,side='right')-1
        confirm=np.searchsorted(qt,deadline)
        cs=np.minimum(confirm,n-1)
        direction_valid=((confirm<n)&(end>current)&(deadline-qt[end]<=1_000_000_000)&
            (qt[cs]-deadline<=2_000_000_000)&(gaps[cs]==gaps[current]))
        delta=mid[end]-mid[current]
        output[f'delta_ticks_{h}']=np.where(direction_valid,delta,np.nan)
        output[f'direction_{h}']=np.where(direction_valid,np.where(delta>=1,2,np.where(delta<=-1,0,1)),-1)
        output[f'direction_valid_{h}']=direction_valid
        trigger=np.minimum(deadline,meta.close_ns.to_numpy(np.int64)-2_000_000_000)
        exit_idx=np.searchsorted(qt,trigger+int(EX.latency*1e9))
        xs=np.minimum(exit_idx,n-1)
        resolved=(exit_idx<n)&(qt[xs]>=qt[es])
        quality=resolved&(qt[xs]-trigger-int(EX.latency*1e9)<=2_000_000_000)&(gaps[xs]==gaps[current])
        net_valid=(~filled)|quality
        output[f'filled_{h}']=filled
        output[f'net_valid_{h}']=net_valid
        output[f'entry_ns_{h}']=np.where(filled,qt[es],-1)
        output[f'exit_ns_{h}']=np.where(filled&resolved,qt[xs],-1)
        occupied=np.where(timely,qt[es],t+int((EX.latency+EX.entry_timeout)*1e9))
        output[f'last_ns_{h}']=np.maximum(qt[cs],np.where(filled,qt[xs],occupied))
        output[f'quote_gap_{h}']=gaps[xs]!=gaps[current]
        for side in SIDES:
            gross=(bid[xs]-ask[es]) if side=='long' else (bid[es]-ask[xs])
            net=gross*TICK_VALUE-COST.fee-COST.slippage
            output[f'net_{h}_{side}']=np.where(~filled,0,np.where(quality,net,np.nan))
    return pd.DataFrame(output,index=meta.index)


def main():
    freeze()
    ready=read(OUT/'features_ready.json')
    for name,value in ready['files'].items():assert digest(OUT/name)==value
    meta=pd.read_parquet(OUT/'metadata.parquet')
    books=joblib.load(ROOT/OLD['books_path'])
    labels=pd.concat([session_labels(g,books[sid]) for sid,g in meta.groupby('session_id',sort=False)]).sort_index()
    np.testing.assert_array_equal(labels.ts_ns,meta.ts_ns)
    labels.to_parquet(OUT/'labels.parquet',index=False)
    rows=[]
    for day in DATES:
        for h in HORIZONS:
            g=labels[meta.trade_date.eq(day)]
            directions=g.loc[g[f'direction_valid_{h}'],f'direction_{h}']
            for side in SIDES:
                y=g[f'net_{h}_{side}'].dropna()
                rows.append(dict(day=day,horizon=h,side=side,decisions=len(g),
                    valid_direction=len(directions),up_rate=float(directions.eq(2).mean()),
                    flat_rate=float(directions.eq(1).mean()),down_rate=float(directions.eq(0).mean()),
                    valid_net=len(y),cancelled=int((~g[f'filled_{h}']).sum()),
                    positive_rate=float(y.gt(0).mean()),mean_cny=float(y.mean()),
                    median_cny=float(y.median()),q05_cny=float(y.quantile(.05)),q95_cny=float(y.quantile(.95))))
    csv(OUT/'label_distribution.csv',pd.DataFrame(rows))
    dump(OUT/'labels_ready.json',dict(rows=len(labels),horizons=HORIZONS,
        feature_files_unchanged=True,sha256=digest(OUT/'labels.parquet')))
    print('LABELS',len(labels),HORIZONS,flush=True)


if __name__=='__main__':main()
