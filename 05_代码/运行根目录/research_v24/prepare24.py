"""Fixed-eight-second executable labels, input examples, and losing-path attribution."""
from common24 import *

def diagnose():
    folders()
    books = joblib.load(ROOT/OLD['books_path'])
    joined = pd.read_csv(PRIOR/'主策略逐笔方向与持仓.csv')
    records, paths = [], []
    for entry in ('direction_only', 'legacy_rules_direction'):
        trades = pd.read_csv(PRIOR/'trades'/f'{entry}_hold60_final.csv')
        info = joined[joined.entry.eq(entry)].set_index('decision_ns')
        for r in trades.itertuples(index=False):
            qt, bid, ask, _, _ = book_arrays(books[r.session_id])
            opening = round(r.entry_price/TICK)
            lo, hi = np.searchsorted(qt, [r.entry_ns, r.exit_ns])
            ix = np.arange(lo, hi+1)
            mark = r.direction*((bid[ix]-EX.slip_ticks if r.direction==1 else ask[ix]+EX.slip_ticks)-opening)*TICK_VALUE-r.fee_cny
            # Only hypothetical decisions whose delayed fill is available before the actual exit.
            x = np.searchsorted(qt, qt[ix]+int(EX.latency*1e9))
            valid = x<=hi
            delayed = r.direction*((bid[x[valid]]-EX.slip_ticks if r.direction==1 else ask[x[valid]]+EX.slip_ticks)-opening)*TICK_VALUE-r.fee_cny
            lab = info.loc[r.decision_ns]
            peak = float(mark.max())
            records.append(dict(entry=entry, decision_ns=r.decision_ns, local=lab.decision_local,
                direction=r.direction, delta8=lab.actual_delta8, label_valid=lab.label_resolved,
                correct=lab.direction_hit8, final_net=r.net_cny, peak_net=peak,
                peak_delayed_net=float(delayed.max()) if len(delayed) else None,
                seconds_to_peak=(int(qt[ix[np.argmax(mark)]])-r.entry_ns)/1e9,
                reached_take=bool((mark>=200).any()), was_profitable=peak>0, exit_reason=r.exit_reason,
                explanation='never_net_positive' if peak<=0 else 'profit_below_take_then_loss' if r.net_cny<0 and peak<200 else 'other'))
            paths.extend(dict(entry=entry, decision_ns=r.decision_ns, elapsed=(int(qt[j])-r.entry_ns)/1e9, net_cny=float(v)) for j,v in zip(ix,mark))
    csv(OUT/'上轮方向正确亏损归因.csv',pd.DataFrame(records))
    pd.DataFrame(paths).to_parquet(OUT/'上轮实际持仓路径.parquet',index=False)
    losses=pd.DataFrame(records).query("entry=='direction_only' and correct==True and final_net<0")
    print('CORRECT DIRECTION LOSSES\n'+losses.to_string(index=False),flush=True)

def prepare():
    freeze()
    b, _, ready = context()
    source = pd.read_parquet(PRIOR21/'方向振幅标签.parquet')
    np.testing.assert_array_equal(b.times,source.ts_ns)
    books=joblib.load(ROOT/OLD['books_path'])
    y=source.copy()
    y['net8_long']=np.nan; y['net8_short']=np.nan
    y['net_exit_ns']=np.int64(0)
    for sid,g in b.data.groupby('session_id',sort=False):
        qt,bid,ask,bv,av=book_arrays(books[sid]); t=g.ts_ns.to_numpy(np.int64)
        e=np.searchsorted(qt,t+100_000_000); x=np.searchsorted(qt,t+8_100_000_000)
        valid=(e<len(qt))&(x<len(qt))
        ee=np.minimum(e,len(qt)-1); xx=np.minimum(x,len(qt)-1)
        valid &= (qt[ee]<=t+2_100_000_000)&(qt[xx]<=t+10_000_000_000)
        valid &= (ask[ee]-bid[ee]<=EX.max_spread)&(np.minimum(bv[ee],av[ee])>=1)&eligible(g).to_numpy()
        ii=g.index.to_numpy()[valid]; ee=ee[valid]; xx=xx[valid]
        fee=np.array([sum(FEES.round_trip(d,d))/TICK_VALUE for d in g.trade_date.to_numpy()[valid]])
        y.loc[ii,'net8_long']=bid[xx]-EX.slip_ticks-ask[ee]-EX.slip_ticks-fee
        y.loc[ii,'net8_short']=bid[ee]-EX.slip_ticks-ask[xx]-EX.slip_ticks-fee
        y.loc[ii,'net_exit_ns']=qt[xx]
    y.to_parquet(OUT/'labels.parquet',index=False)
    audits=[]
    for day in DATES:
        rows=np.flatnonzero(b.data.trade_date.eq(day).to_numpy()&ready)
        r=int(rows[len(rows)//2])
        for seconds in WINDOWS:
            ix,extra,lens=sequence_index(b,[r],seconds); n=int(lens[0]); actual=ix[0,:n]
            assert np.array_equal(actual,np.arange(b.indices[seconds][0][r],r+1))
            assert (b.times[actual]<=b.times[r]).all() and (b.times[actual]>=b.times[r]-seconds*10**9).all()
            assert np.all(b.data.factor_block.iloc[actual]==b.data.factor_block.iloc[r])
            sample=pd.DataFrame(np.array(b.values[actual]),columns=FEATURES)
            sample.insert(0,'ts_ns',b.times[actual]);sample.insert(1,'age_seconds',(b.times[r]-b.times[actual])/1e9)
            sample['gap_seconds']=b.data.gap_seconds.iloc[actual].to_numpy();sample['present']=1
            sample.to_parquet(OUT/'samples'/f'{day}_{seconds}s.parquet',index=False)
            audits.append(dict(day=day,seconds=seconds,anchor_ns=int(b.times[r]),rows=n,features=438,
                tensor_steps=128 if seconds==60 else 256,complete_anchors=len(rows)))
    csv(OUT/'输入样本与覆盖.csv',pd.DataFrame(audits))
    # Freshly inspect the actual causal matrix, time ordering, raw continuity and price grid.
    q=dict(rows=len(b.data),features=len(FEATURES),finite=bool(np.isfinite(b.values).all()),
        unique_times=bool(b.data.ts_ns.is_unique),strictly_increasing=bool((np.diff(b.times)>0).all()),
        common_ready=int(ready.sum()),historical_raw_quality=read(WORKSPACE/'04_实验结果/v12/基础质量复核.json'),
        resolved_direction=int(y.resolved.sum()),net_both=int(y[['net8_long','net8_short']].notna().all(axis=1).sum()))
    for seconds in WINDOWS:
        start,end,count,ok=b.indices[seconds]
        assert np.array_equal(count[ok],b.data.raw_index.to_numpy()[end[ok]]-b.data.raw_index.to_numpy()[start[ok]]+1)
    assert q['finite'] and q['unique_times'] and q['strictly_increasing']
    dump(OUT/'数据质量与输入核验.json',q)
    print('PREPARED',q,flush=True)

if __name__=='__main__':
    diagnose()
    prepare()
