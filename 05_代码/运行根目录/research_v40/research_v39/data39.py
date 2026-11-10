"""Recompute10s targets and reconcile with the exact prior14percent denominator."""
from common39 import *

def labels10(meta,books):
 out=pd.DataFrame(index=meta.index);out['direction10']=-1
 for c in TARGETS+BINARY:out[c]=np.nan
 out['last_ns']=meta.ts_ns.to_numpy(np.int64)+63*NS
 for sid,g in meta.groupby('session_id',sort=False):
  qt,bid,ask,bv,av=book_arrays(books[sid]);n=len(qt);mid=(bid+ask)/2;t=g.ts_ns.to_numpy(np.int64)
  current=np.searchsorted(qt,t);assert np.array_equal(qt[current],t)
  gaps=np.r_[0,np.cumsum(np.diff(qt)>2*NS)];gap5=np.r_[0,np.cumsum(np.diff(qt)>5*NS)]
  entry=np.searchsorted(qt,t+int(.1*NS));es=np.minimum(entry,n-1)
  timely=(entry<n)&(qt[es]<=t+int(2.1*NS))&(ask[es]-bid[es]<=EX.max_spread)
  end=np.searchsorted(qt,t+10*NS,side='right')-1;witness=np.searchsorted(qt,t+10*NS);ws=np.minimum(witness,n-1)
  good=(witness<n)&(t+10*NS<g.close_ns.to_numpy())&(t+10*NS-qt[end]<=NS)&(qt[ws]-(t+10*NS)<=2*NS)&(gaps[ws]==gaps[current])
  delta=mid[end]-mid[current];out.loc[g.index,'direction10']=np.where(good,np.where(delta>=1,2,np.where(delta<=-1,0,1)),-1)
  for side,sign,opening,closing,od,cd in [('long',1,ask,bid,av,bv),('short',-1,bid,ask,bv,av)]:
   filled=timely&(od[es]>=1);nxt=np.minimum.accumulate(np.where(cd>=1,np.arange(n),n)[::-1])[::-1]
   rawexit=np.searchsorted(qt,t+int(10.1*NS));exitidx=nxt[np.minimum(rawexit,n-1)];xs=np.minimum(exitidx,n-1)
   quality=good&((~filled)|((exitidx<n)&(rawexit<n)&(qt[xs]<=t+int(12.1*NS))&(gaps[xs]==gaps[current])))
   net=np.where(filled,sign*(closing[xs]-opening[es])*TICK_VALUE-COST.fee-COST.slippage,0.).astype(float)
   net[~quality]=np.nan
   out.loc[g.index,f'net10_{side}_bps']=net/g.notional_cny.to_numpy()*10000
   out.loc[g.index,f'opp10_{side}']=np.where(np.isfinite(net),net>0,np.nan)
   later=np.searchsorted(qt,t+int(10.1*NS));ls=np.minimum(later,n-1)
   ok=(entry<n)&(later<n)&(qt[es]<=t+int(2.1*NS))&(qt[ls]<=t+int(12.1*NS))&(qt[ls]<g.close_ns.to_numpy())
   ok&=(gap5[ls]==gap5[current])&(cd[es]>=1)&(cd[ls]>=1)
   carry=sign*(closing[ls]-closing[es])*TICK_VALUE/g.notional_cny.to_numpy()*10000
   out.loc[g.index,f'carry10_{side}_bps']=np.where(ok,carry,np.nan)
  print('LABEL_SESSION',sid,len(g),flush=True)
 out['direction10']=out.direction10.astype(int)
 paired=out[['opp10_long','opp10_short']].notna().all(axis=1)
 out['opp10_either']=np.where(paired,out[['opp10_long','opp10_short']].max(axis=1),np.nan)
 return out

def main():
 freeze()
 for name in ['factors.npy','metadata.parquet','full_metadata.parquet','feature_catalog.csv']:
  src=V38/name;dst=OUT/name
  if not dst.exists():dst.hardlink_to(src)
  assert digest(dst)==digest(src)
 dump(OUT/'features_ready.json',dict(features=515,features_before_labels=True,hash=digest(OUT/'factors.npy')))
 meta=pd.read_parquet(OUT/'metadata.parquet');books=joblib.load(ROOT/OLD['books_path']);labels=labels10(meta,books)
 old=pd.read_parquet(V38/'labels.parquet');labels[['range60_bps','rv60_bps']]=old[['range60_bps','rv60_bps']]
 study=pd.read_parquet(V38/'label_5to10_study/labels_5to10.parquet')
 np.testing.assert_array_equal(study.ts_ns,meta.ts_ns);np.testing.assert_array_equal(labels.direction10,study.direction_10)
 for side in ['long','short']:
  np.testing.assert_allclose(labels[f'net10_{side}_bps'],study[f'h10_{side}_fixed_cny']/meta.notional_cny*10000,equal_nan=True,atol=1e-10)
 labels.to_parquet(OUT/'labels.parquet',index=False)
 rows=[]
 for day in ['all','final',*meta.trade_date.unique()]:
  mask=np.ones(len(meta),bool) if day=='all' else meta.trade_date.isin(FOLDS['final'][1]) if day=='final' else meta.trade_date.eq(day)
  for c in ['direction10',*TARGETS,*BINARY]:
   y=labels.loc[mask,c];valid=y.ge(0) if c=='direction10' else y.notna()
   rows.append(dict(day=day,target=c,total=len(y),valid=int(valid.sum()),coverage=float(valid.mean()),
                    mean=float(y[valid].mean()),positive=int(y[valid].gt(0).sum()),positive_rate=float(y[valid].gt(0).mean())))
 csv(OUT/'label_coverage.csv',pd.DataFrame(rows))
 dump(OUT/'labels_ready.json',dict(hash=digest(OUT/'labels.parquet'),ten_second_study_exactly_reconciled=True,
      targets=TARGETS,binary=BINARY,old8second_targets=0))
 print('PREPARED',len(meta),flush=True)

if __name__=='__main__':main()
