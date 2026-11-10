"""Rebuild all ten-second targets; causal window summaries preserve all 515 factors."""
from common43 import *

def labels_for_session(g,book):
    qt,bid,ask,bv,av=book_arrays(book);mid=(bid+ask)/2.;n=len(qt)
    t=g.ts_ns.to_numpy(np.int64);i=np.searchsorted(qt,t)
    assert np.array_equal(qt[i],t)
    target=t+10*NS;end=np.searchsorted(qt,target,side='right')-1
    witness=np.searchsorted(qt,target);w=np.minimum(witness,n-1)
    gaps=np.r_[0,np.cumsum(np.diff(qt)>2*NS)]
    good=(witness<n)&(target<g.close_ns.to_numpy())&(target-qt[end]<=NS)&(qt[w]-target<=2*NS)&(gaps[w]==gaps[i])
    logvar=np.r_[0,np.cumsum(np.diff(np.log(mid))**2)]
    delta=mid[end]-mid[i];cost=(ask[i]-bid[i])*TICK_VALUE+COST.fee+COST.slippage
    out=pd.DataFrame(index=g.index)
    out['return10_bps']=(mid[end]/mid[i]-1)*10000
    up=np.array([mid[a:b+1].max()-mid[a] for a,b in zip(i,end)])
    down=np.array([mid[a]-mid[a:b+1].min() for a,b in zip(i,end)])
    out['max_up10_bps']=up/mid[i]*10000
    out['max_down10_bps']=down/mid[i]*10000
    out['rv10_bps']=np.sqrt(np.maximum(logvar[end]-logvar[i],0))*10000
    out['move10_cny']=delta*TICK_VALUE
    out['direction']=np.where(delta>=1,2,np.where(delta<=-1,0,1))
    out['opportunity_long']=(up*TICK_VALUE>1.5*cost).astype(float)
    out['opportunity_short']=(down*TICK_VALUE>1.5*cost).astype(float)
    out.loc[~good,REG_TARGETS+['move10_cny','direction','opportunity_long','opportunity_short']]=np.nan
    out['known_cost_cny']=cost;out['endpoint_ns']=qt[end];out['witness_ns']=qt[w]
    out['last_ns']=np.maximum(target+2*NS,qt[w]);out['valid']=good
    return out

def prepare():
    freeze()
    if (OUT/'data_ready.json').exists():
        for p,h in read(OUT/'data_ready.json')['files'].items():assert digest(OUT/p)==h
        return
    full=pd.read_parquet(V38/'full_metadata.parquet');t=full.ts_ns.to_numpy(np.int64)
    meta=full.loc[t-full.factor_start_ns.to_numpy()>=60*NS].copy()
    meta['factor_row']=meta.index;meta=meta.reset_index(drop=True)
    books=joblib.load(ROOT/OLD['books_path']);ls=[]
    for sid,g in meta.groupby('session_id',sort=False):
        q=books[sid];qt,bid,ask,bv,av=book_arrays(q);i=np.searchsorted(qt,g.ts_ns)
        meta.loc[g.index,'notional_cny']=(bid[i]+ask[i])/2*TICK_VALUE
        meta.loc[g.index,'known_cost_cny']=(ask[i]-bid[i])*TICK_VALUE+COST.fee+COST.slippage
        ls.append(labels_for_session(g,q))
    labels=pd.concat(ls).sort_index()
    meta.to_parquet(OUT/'metadata.parquet',index=False);labels.to_parquet(OUT/'labels.parquet',index=False)
    rows=[]
    for day,g in meta.groupby('trade_date',sort=False):
        y=labels.loc[g.index];valid=y.valid
        rows.append(dict(day=day,points=len(g),valid=int(valid.sum()),opportunities=int(((y.opportunity_long==1)|(y.opportunity_short==1)).sum()),
            opportunity_rate=float(((y.opportunity_long[valid]==1)|(y.opportunity_short[valid]==1)).mean()),both_sides=int(((y.opportunity_long==1)&(y.opportunity_short==1)).sum()),rv10_mean_bps=float(y.rv10_bps.mean())))
    csv(OUT/'data_coverage.csv',pd.DataFrame(rows));csv(OUT/'factor_catalog.csv',pd.read_csv(V38/'feature_catalog.csv'))
    dump(OUT/'data_ready.json',dict(rows=len(meta),features=515,files={p:digest(OUT/p) for p in ['metadata.parquet','labels.parquet']}))
    print('DATA_READY',len(meta),flush=True)

def features(seconds,meta=None):
    """Causal inclusive window; feature blocks never cross resets or sessions."""
    if meta is None:meta,_=load()
    full=pd.read_parquet(V38/'full_metadata.parquet');base=np.load(V38/'factors.npy',mmap_mode='r')
    rows=meta.factor_row.to_numpy(int);now=np.asarray(base[rows],np.float32)
    if seconds==0:return now
    ts=full.ts_ns.to_numpy(np.int64);start=np.searchsorted(ts,ts[rows]-seconds*NS)
    assert (full.factor_block.to_numpy()[start]==full.factor_block.to_numpy()[rows]).all()
    assert (full.session_id.to_numpy()[start]==full.session_id.to_numpy()[rows]).all()
    n=(rows-start+1)[:,None]
    out=np.empty((len(rows),base.shape[1]*4),np.float32);out[:,:515]=now
    # Chunk across features to bound memory; cumsums subtract only causal rows.
    for lo in range(0,515,32):
        hi=min(515,lo+32);a=np.asarray(base[:,lo:hi],np.float64)
        cs=np.vstack([np.zeros((1,hi-lo)),np.cumsum(a,axis=0)])
        mean=(cs[rows+1]-cs[start])/n
        sq=np.vstack([np.zeros((1,hi-lo)),np.cumsum(a*a,axis=0)])
        var=np.maximum((sq[rows+1]-sq[start])/n-mean*mean,0)
        out[:,515+lo:515+hi]=mean;out[:,1030+lo:1030+hi]=np.sqrt(var)
        out[:,1545+lo:1545+hi]=now[:,lo:hi]-base[start,lo:hi]
    assert np.isfinite(out).all()
    return out

if __name__=='__main__':prepare()
