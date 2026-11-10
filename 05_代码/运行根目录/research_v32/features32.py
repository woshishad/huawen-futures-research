"""Causal snapshot, rolling microstructure and new-cost feature engineering."""
from common32 import *


def build_block(g):
    g=g.reset_index(drop=True)
    times=g.ts_ns.to_numpy(np.int64)
    index=pd.to_datetime(times)
    bid=np.rint(g.bid_price1.to_numpy()/TICK)
    ask=np.rint(g.ask_price1.to_numpy()/TICK)
    mid=(bid+ask)/2
    last=np.rint(g.last_price.to_numpy()/TICK)
    bv=g.bid_volume1.to_numpy(float)
    av=g.ask_volume1.to_numpy(float)
    bd=g[[f'bid_volume{i}' for i in range(1,6)]].to_numpy(float)
    ad=g[[f'ask_volume{i}' for i in range(1,6)]].to_numpy(float)
    spread=ask-bid
    fields=dict(spread=spread, imbalance1=(bv-av)/(bv+av),
        micro_offset=(ask*bv+bid*av)/(bv+av)-mid,
        log_depth1=np.log1p(bv+av), log_depth5=np.log1p(bd.sum(1)+ad.sum(1)),
        bid_top_share=bv/bd.sum(1), ask_top_share=av/ad.sum(1),
        bid_width=bid-np.rint(g.bid_price5.to_numpy()/TICK),
        ask_width=np.rint(g.ask_price5.to_numpy()/TICK)-ask,
        last_mid_offset=last-mid,
        quote_gap=g.gap_seconds.to_numpy(float),
        history_age=np.minimum((times-g.block_start.to_numpy())/1e9,300))
    for n in [3,5]:
        b,a=bd[:,:n].sum(1),ad[:,:n].sum(1)
        fields[f'imbalance{n}']=(b-a)/(b+a)
    weights=1/np.arange(1,6)
    fields['weighted_imbalance']=(bd@weights-ad@weights)/(bd@weights+ad@weights)
    snapshot=list(fields)
    dmid=np.r_[0,np.diff(mid)]
    dv=np.r_[0,np.diff(g.trade_volume.to_numpy(float))]
    doi=np.r_[0,np.diff(g.open_interest.to_numpy(float))]
    dbid=np.r_[0,np.diff(bid)];dask=np.r_[0,np.diff(ask)]
    pbv=np.r_[bv[0],bv[:-1]];pav=np.r_[av[0],av[:-1]]
    ofi=(dbid>=0)*bv-(dbid<=0)*pbv-(dask<=0)*av+(dask>=0)*pav
    ofi[0]=0
    signed=dv*np.sign(last-mid)
    roll=pd.DataFrame(dict(mid=mid,move=dmid,move2=dmid*dmid,abs_move=abs(dmid),
        volume=dv,signed_volume=signed,oi=doi,ofi=ofi,spread=spread,
        imbalance=fields['imbalance1'],micro=fields['micro_offset'],depth=bv+av,
        updates=np.r_[0,((dbid[1:]!=0)|(dask[1:]!=0)).astype(float)]),index=index)
    for w in WINDOWS:
        rolling=roll.rolling(f'{w}s',closed='right',min_periods=1)
        sums=rolling[['move2','abs_move','volume','signed_volume','oi','ofi','updates']].sum()
        means=rolling[['spread','imbalance','micro','depth']].mean()
        low=rolling.mid.min().to_numpy();high=rolling.mid.max().to_numpy()
        past=np.maximum(0,np.searchsorted(times,times-int(w*1e9),side='right')-1)
        fields[f'momentum_{w}']=mid-mid[past]
        fields[f'rv_{w}']=np.sqrt(sums.move2.to_numpy())
        fields[f'range_{w}']=high-low
        fields[f'location_{w}']=np.divide(mid-low,high-low,out=np.full(len(g),.5),where=high>low)
        fields[f'efficiency_{w}']=fields[f'momentum_{w}']/(sums.abs_move.to_numpy()+1)
        fields[f'log_volume_{w}']=np.log1p(sums.volume.to_numpy())
        fields[f'signed_volume_ratio_{w}']=sums.signed_volume.to_numpy()/(sums.volume.to_numpy()+1)
        fields[f'oi_per_volume_{w}']=sums.oi.to_numpy()/(sums.volume.to_numpy()+1)
        fields[f'ofi_per_depth_{w}']=sums.ofi.to_numpy()/(means.depth.to_numpy()+1)
        fields[f'quote_updates_{w}']=sums.updates.to_numpy()/w
        for name in ['spread','imbalance','micro']:
            fields[f'{name}_mean_{w}']=means[name].to_numpy()
        fields[f'imbalance_shift_{w}']=fields['imbalance1']-means.imbalance.to_numpy()
    dynamic=list(fields)
    roundtrip=spread+(COST.fee+COST.slippage)/TICK_VALUE
    for w in WINDOWS:
        fields[f'momentum_cost_{w}']=fields[f'momentum_{w}']/roundtrip
        fields[f'range_cost_{w}']=fields[f'range_{w}']/roundtrip
        fields[f'rv_cost_{w}']=fields[f'rv_{w}']/roundtrip
        excess=np.maximum(fields[f'range_{w}']-roundtrip,0)
        fields[f'pressure_excess_{w}']=fields['imbalance1']*excess
        fields[f'flow_excess_{w}']=fields[f'signed_volume_ratio_{w}']*excess
    result=pd.DataFrame(fields)
    assert np.isfinite(result.to_numpy()).all()
    return result,dict(snapshot=snapshot,dynamic=dynamic,cost=list(fields))


def make_features(stream):
    frames=[]
    for _,g in stream.groupby('block_id',sort=False):
        f,views=build_block(g)
        f.index=g.index
        frames.append(f)
    result=pd.concat(frames).sort_index()
    return result,views


def main():
    freeze()
    stream=pd.read_parquet(ROOT/'output_v14/stream.parquet')
    features,views=make_features(stream)
    old_meta=pd.read_parquet(ROOT/'output_v15/metadata.parquet')
    close=old_meta.groupby('session_id').close_ns.first()
    meta=stream[['ts_ns','trade_date','session_id','block_id','block_start','gap_seconds']].copy()
    meta['close_ns']=meta.session_id.map(close)
    assert meta.close_ns.notna().all()
    meta['spread']=features.spread
    meta['ready']=(meta.ts_ns-meta.block_start>=30_000_000_000)
    valid=meta.ready & meta.spread.le(EX.max_spread) & (meta.close_ns-meta.ts_ns>20_000_000_000)
    quality=meta.groupby('trade_date').agg(raw_rows=('ts_ns','size'),ready_rows=('ready','sum'))
    quality['decision_rows']=meta[valid].groupby('trade_date').size()
    csv(OUT/'feature_coverage.csv',quality.reset_index())
    names=list(features)
    meta=meta.loc[valid].reset_index(drop=True)
    x=features.loc[valid].to_numpy(np.float32)
    assert np.isfinite(x).all()
    meta.to_parquet(OUT/'metadata.parquet',index=False)
    np.save(OUT/'features.npy',x)
    definitions=[]
    for name in names:
        group='snapshot' if name in views['snapshot'] else 'dynamic' if name in views['dynamic'] else 'cost'
        definitions.append(dict(feature=name,group=group,available='current and past only',
            note='Signed volume is a last-price versus midpoint proxy, not true order-level aggressor flow.' if name.startswith('signed_volume') else ''))
    csv(OUT/'feature_catalog.csv',pd.DataFrame(definitions))
    train=x[meta.trade_date.isin(DATES[:2])]
    csv(OUT/'feature_training_distribution.csv',pd.DataFrame(dict(feature=names,
        mean=train.mean(0),std=train.std(0),q01=np.quantile(train,.01,axis=0),
        median=np.median(train,axis=0),q99=np.quantile(train,.99,axis=0))))
    dump(OUT/'features_ready.json',dict(rows=len(meta),features=len(names),views=views,
        source_rows=len(stream),training_distribution_dates=DATES[:2],
        files={n:digest(OUT/n) for n in ['metadata.parquet','features.npy','feature_catalog.csv']}))
    print('FEATURES',len(meta),len(names),{k:len(v) for k,v in views.items()},flush=True)


if __name__=='__main__':main()
