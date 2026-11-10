"""Isolated single-order policy labels exactly matching the execution engine."""
from common49 import *

def build(policy,meta=None,books=None):
    path=OUT/f"labels_{policy['id']}.parquet"
    if path.exists():return pd.read_parquet(path)
    if meta is None:meta=context()[0]
    if books is None:books=joblib.load(ROOT/OLD['books_path'])
    values=np.full((len(meta),4),np.nan);audits=[]
    stamps=np.full((len(meta),5),-1,dtype=np.int64)
    for sid,g in meta.groupby('session_id',sort=False):
        arrays=old.book_arrays(books[sid]);qt=arrays[0];gaps=np.r_[0,np.cumsum(np.diff(qt)>2*NS)]
        for r in g.itertuples():
            i=int(np.searchsorted(qt,r.ts_ns));last=int(r.ts_ns)
            for j,side in enumerate(['long','short']):
                q=execution.resolve(r,arrays,side,policy)
                end=q['exit_ns'] if q['filled'] else q['occupied_ns']
                if end is None:continue
                x=int(np.searchsorted(qt,end))
                if x>=len(qt):continue
                last=max(last,int(qt[x]))
                valid=gaps[x]==gaps[i]
                if q['filled']:valid &= q['exit_ns']-q['trigger_ns']-int(old.EX.latency*NS)<=2*NS
                if valid:
                    values[r.Index,2*j:2*j+2]=[float(q['net_cny']),int(q['filled'])]
                    stamps[r.Index,2*j:2*j+2]=[int(q['entry_ns']) if q['filled'] else -1,int(end)]
            stamps[r.Index,4]=last
        print('LABEL',policy['id'],sid,len(g),flush=True)
    out=pd.DataFrame(values,columns=['net_long','filled_long','net_short','filled_short'])
    for j,c in enumerate(['entry_long','exit_long','entry_short','exit_short','last_ns']):out[c]=stamps[:,j]
    out.insert(0,'ts_ns',meta.ts_ns.to_numpy());out.to_parquet(path,index=False)
    for day,g in meta.groupby('trade_date'):
        for side in ['long','short']:
            a=out.loc[g.index];valid=a['net_'+side].notna();filled=a['filled_'+side].eq(1)&valid
            audits.append(dict(policy=policy['id'],day=day,side=side,valid=int(valid.sum()),filled=int(filled.sum()),
                mean_net=float(a.loc[valid,'net_'+side].mean()),profit_rate=float(a.loc[filled,'net_'+side].gt(0).mean())))
    csv(OUT/f"labels_{policy['id']}_summary.csv",pd.DataFrame(audits));return out

if __name__=='__main__':freeze();build(DEFAULT)
