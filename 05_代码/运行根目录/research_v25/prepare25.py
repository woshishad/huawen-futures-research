"""Observed execution-policy returns, never an oracle price extremum."""
from common25 import *
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from threadpoolctl import threadpool_limits

def label_day(day):
    threadpool_limits(2);b,_,_=context();books=joblib.load(ROOT/OLD['books_path'])
    rows=b.data.loc[domain(b)&b.data.trade_date.eq(day).to_numpy()&eligible(b.data).to_numpy(),META]
    records=[]
    for sid,g in rows.groupby('session_id',sort=False):
        arrays=book_arrays(books[sid])
        for r in g.itertuples(index=False):
            values=dict(ts_ns=int(r.ts_ns))
            for h in (60,120):
                for side in SIDES:
                    key=f'{side}{h}';q=resolve(r,arrays,side,POLICIES[h])
                    good=q['filled'] and q['exit_ns'] is not None and np.isfinite(q['net_cny']) and q['max_quote_gap']<=5.
                    values[f'net_{key}']=q['net_cny']/TICK_VALUE if good else np.nan
                    values[f'exit_{key}']=q['exit_ns'] if good else 0
                    values[f'reason_{key}']=q['reason'];values[f'gap_{key}']=q.get('max_quote_gap',0.)
            records.append(values)
    print('LABEL DAY',day,len(records),flush=True)
    return records

def main():
    freeze();b,_,_=context();ready=domain(b)
    with ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('spawn')) as pool:
        parts=list(pool.map(label_day,DATES))
    records=[r for group in parts for r in group];policy=pd.DataFrame(records)
    for name in TARGETS:policy[f'exit_{name}']=pd.array([r[f'exit_{name}'] for r in records],dtype='Int64')
    original=pd.read_parquet(PRIOR/'labels.parquet')
    labels=original[['ts_ns','direction','resolved','last_label_ns']].merge(policy,on='ts_ns',how='left',validate='one_to_one')
    for name in TARGETS:labels[f'exit_{name}']=labels[f'exit_{name}'].fillna(0).astype(np.int64)
    labels.to_parquet(OUT/'labels.parquet',index=False)
    coverage=[];stats=[]
    for day in DATES:
        daymask=b.data.trade_date.eq(day).to_numpy();rows=np.flatnonzero(daymask&ready)
        good=daymask&ready&eligible(b.data).to_numpy()
        coverage.append(dict(day=day,all_factors=int(daymask.sum()),ready120=int((daymask&indices(b,120)[2]).sum()),
            ready300=len(rows),eligible=int(good.sum()),direction_valid=int((good&labels.resolved.to_numpy()).sum()),
            all_policy_valid=int((good&labels[[f'net_{k}' for k in TARGETS]].notna().all(axis=1).to_numpy()).sum())))
        for key in TARGETS:
            y=labels.loc[good,f'net_{key}'].dropna();stats.append(dict(day=day,target=key,rows=len(y),profit_rate=float(y.gt(0).mean()),
                mean_ticks=float(y.mean()),gain_ticks=float(y[y>0].mean()),loss_ticks=float(y[y<=0].mean())))
        anchor=int(rows[len(rows)//2])
        for seconds in CAPACITY:
            ix,extras,n=sequence(b,[anchor],seconds);ix=ix[0,:n[0]]
            sample=pd.DataFrame(np.asarray(b.values[ix]),columns=FEATURES)
            sample.insert(0,'ts_ns',b.times[ix]);sample['age_seconds']=(b.times[anchor]-b.times[ix])/1e9
            sample['gap_seconds']=b.data.gap_seconds.iloc[ix].to_numpy();sample['present']=1
            sample.to_parquet(OUT/'samples'/f'{day}_{seconds}s.parquet',index=False)
    for seconds in CAPACITY:
        start,count,ok=indices(b,seconds)
        np.testing.assert_array_equal(count[ok],b.data.raw_index.to_numpy()[np.flatnonzero(ok)]-b.data.raw_index.to_numpy()[start[ok]]+1)
    assert np.isfinite(b.values).all() and b.data.ts_ns.is_unique and (np.diff(b.times)>0).all()
    csv(OUT/'窗口和标签覆盖.csv',pd.DataFrame(coverage));csv(OUT/'净收益标签分布.csv',pd.DataFrame(stats))
    dump(OUT/'prepared.json',dict(passed=True,factor_rows=len(b.data),common_ready=int(ready.sum()),features=438,
        previous_raw_quality=read(PRIOR/'数据质量与输入核验.json')['historical_raw_quality'],
        labels_hash=digest(OUT/'labels.parquet'),plan_hash=digest(OUT/'plan.json')))
    print(pd.DataFrame(coverage).to_string(index=False),flush=True)

if __name__=='__main__':main()
