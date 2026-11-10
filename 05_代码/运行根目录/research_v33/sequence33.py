"""Complete snapshot windows, with explicit timing and padding masks."""
from common33 import *


def indices(full,rows,seconds):
    rows=np.asarray(rows,dtype=np.int64)
    times=full.ts_ns.to_numpy(np.int64)
    first=full.factor_start_ns.to_numpy(np.int64)[rows]
    assert ((times[rows]-first)>=seconds*10**9).all(),'Incomplete history'
    begin=np.searchsorted(times,np.maximum(times[rows]-seconds*10**9,first))
    lengths=rows-begin+1
    assert (lengths<=CAPACITY[seconds]).all(),'Window overflow: cannot silently truncate'
    index=begin[:,None]+np.arange(CAPACITY[seconds])[None,:]
    present=index<=rows[:,None]
    index=np.minimum(index,rows[:,None])
    age=(times[rows,None]-times[index])/120e9
    gap=full.gap_seconds.to_numpy()[index]/5.
    extra=np.stack([age,gap,present.astype(float)],axis=-1).astype(np.float32)
    extra[~present]=0
    return index,extra,lengths


def numpy_window(full,factors,rows,seconds):
    index,extra,lengths=indices(full,rows,seconds)
    x=np.concatenate([np.asarray(factors[index]),extra],axis=-1)
    x[extra[:,:,-1]==0]=0
    return x,lengths
