"""Path ordinal labels and delayed executable finite-policy labels."""
from common44 import *

def executable(qt,bid,ask,bv,av,i,close,h,sign):
    """Return status, realized net, TP-before-SL, entry, trigger, exit indices.
    Independent one-lot opportunity label; portfolio volume is enforced in replay.
    """
    now=int(qt[i]);n=len(qt);cost=(ask[i]-bid[i])*100+120
    e=int(np.searchsorted(qt,now+100_000_000))
    if e>=n or qt[e]>now+2.1*NS:return (np.nan,)*6
    depth=av if sign==1 else bv
    if ask[e]-bid[e]>3 or depth[e]<1:return (0,0.,0.,e,-1,-1)
    price=ask[e] if sign==1 else bid[e];marks=bid if sign==1 else ask
    initial=sign*(marks[e]-price)*100-120;stop=initial-.5*cost;take=.5*cost
    deadline=now+h*NS
    if deadline>=close:return (np.nan,)*6
    end=int(np.searchsorted(qt,deadline,side='right'))-1;end=min(end,n-1)
    vals=sign*(marks[e:end+1]-price)*100-120
    hits=np.flatnonzero((vals<=stop)|(vals>=take));tr=e+int(hits[0]) if len(hits) else int(np.searchsorted(qt,deadline))
    reason=1. if len(hits) and vals[int(hits[0])]>=take else 0.
    trigger=int(qt[tr]) if len(hits) else int(deadline)
    ex=int(np.searchsorted(qt,trigger+100_000_000));closing=bv if sign==1 else av
    while ex<n and closing[ex]<1 and qt[ex]-trigger<=2.1*NS:ex+=1
    if ex>=n or qt[ex]>=close or qt[ex]-trigger>2.1*NS or np.any(np.diff(qt[i:ex+1])>2*NS):return (np.nan,)*6
    return (1,float(sign*(marks[ex]-price)*100-120),reason,e,tr,ex)

def session_labels(g,book):
    qt,bid,ask,bv,av=book_arrays(book);mid=(bid+ask)/2.;t=g.ts_ns.to_numpy(np.int64);ix=np.searchsorted(qt,t);n=len(qt)
    assert np.array_equal(qt[ix],t)
    gaps=np.r_[0,np.cumsum(np.diff(qt)>2*NS)];cost=g.known_cost_cny.to_numpy();out=pd.DataFrame(index=g.index)
    last=t+14*NS
    for h in HORIZONS:
        target=t+h*NS;end=np.searchsorted(qt,target,side='right')-1;w=np.searchsorted(qt,target);ws=np.minimum(w,n-1)
        valid=(w<n)&(target<g.close_ns.to_numpy())&(target-qt[end]<=NS)&(qt[ws]-target<=2*NS)&(gaps[ws]==gaps[ix])
        out[f'valid_{h}']=valid
        for side,sign in [('short',-1),('long',1)]:
            tag=key(side,h)
            extreme=np.array([(mid[a:b+1].max()-mid[a]) if sign==1 else (mid[a]-mid[a:b+1].min()) for a,b in zip(ix,end)])*100
            bins=(extreme[:,None]>cost[:,None]*np.array(MULTIPLES)[None,:]).sum(1).astype(float);bins[~valid]=np.nan
            out['path_'+tag]=bins
            arr=np.array([executable(qt,bid,ask,bv,av,int(a),int(cl),h,sign) for a,cl in zip(ix,g.close_ns)],float)
            # Unknown quote paths remain missing; cancellation is recorded separately.
            arr[~valid]=np.nan
            out['status_'+tag]=arr[:,0];out['net_'+tag]=arr[:,1];out['first_tp_'+tag]=arr[:,2]
            out['win_'+tag]=np.where(arr[:,0]==1,(arr[:,1]>0).astype(float),np.nan)
            ok=np.isfinite(arr[:,5])&(arr[:,5]>=0)
            last[ok]=np.maximum(last[ok],qt[arr[ok,5].astype(int)])
    out['last_ns']=last
    return out

def prepare():
    freeze()
    if (OUT/'data_ready.json').exists():return
    meta,y=load43();books=joblib.load(ROOT/OLD['books_path']);parts=[]
    for sid,g in meta.groupby('session_id',sort=False):
        parts.append(session_labels(g,books[sid]));print('LABEL_SESSION',sid,len(g),flush=True)
    z=pd.concat(parts).sort_index();z.to_parquet(OUT/'labels.parquet',index=False)
    rows=[]
    for day,g in meta.groupby('trade_date'):
        for h in HORIZONS:
            for side in ['short','long']:
                s=z.loc[g.index];tag=key(side,h)
                for j,k in enumerate(MULTIPLES):
                    valid=s['path_'+tag].notna();rows.append(dict(day=day,horizon=h,side=side,multiple=k,valid=int(valid.sum()),path_rate=float(s.loc[valid,'path_'+tag].gt(j).mean()),executable_valid=int(s['win_'+tag].notna().sum()),executable_win_rate=float(s['win_'+tag].mean()),mean_executable_net=float(s['net_'+tag].mean()),cancelled=int(s['status_'+tag].eq(0).sum())))
    csv(OUT/'label_coverage.csv',pd.DataFrame(rows));dump(OUT/'data_ready.json',dict(rows=len(z),labels_hash=digest(OUT/'labels.parquet')))

if __name__=='__main__':prepare()
