from common30 import *
import time

def main():
 freeze();b,_,ready=context();valid=ready&eligible(b.data).to_numpy()
 meta=b.data.loc[valid,META].reset_index(drop=True);x,names=cost_factors(b.values[valid])
 for stop in [1,len(x)//2,len(x)-1]:np.testing.assert_array_equal(cost_factors(b.values[valid][:stop])[0],x[:stop])
 meta.to_parquet(OUT/'metadata.parquet',index=False);np.save(OUT/'factors.npy',x)
 dump(OUT/'factor_update.json',dict(total=len(FEATURES),updated=len(names),names=names,prefix_checks=3))
 csv(OUT/'factor_groups.csv',pd.DataFrame(dict(name=FEATURES,group=[group(n) for n in FEATURES])))
 books=joblib.load(ROOT/OLD['books_path']);rows=[];start=time.monotonic()
 for sid,g in meta.groupby('session_id',sort=False):
  arrays=book_arrays(books[sid])
  for r in g.itertuples(index=False):
   item=dict(ts_ns=r.ts_ns,resolved=True,last_ns=0)
   for h in HORIZONS:
    for side in SIDES:
     q=resolve(r,arrays,side,policy(h));n=f'h{h}_{side}'
     item[n]=q['net_cny']/TICK_VALUE if q['filled'] else 0.
     item[f'exit_{n}']=q['exit_ns'] if q['filled'] else q['occupied_ns']
     item[f'filled_{n}']=q['filled']
     item['resolved'] &= np.isfinite(item[n]) and item[f'exit_{n}'] is not None
     item['last_ns']=max(item['last_ns'],item[f'exit_{n}'] or 0)
   rows.append(item)
  print('LABELS',sid,len(rows),round(time.monotonic()-start,1),flush=True)
 lab=pd.DataFrame(rows).set_index('ts_ns').loc[meta.ts_ns].reset_index()
 lab.to_parquet(OUT/'labels.parquet',index=False)
 dump(OUT/'prepared.json',dict(rows=len(meta),resolved=int(lab.resolved.sum()),cost_features=len(names),seconds=time.monotonic()-start,
  positive={n:float(lab[n].gt(0).mean()) for n in TARGETS}))
 print(read(OUT/'prepared.json'),flush=True)

if __name__=='__main__':main()
