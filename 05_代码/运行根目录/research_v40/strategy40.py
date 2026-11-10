"""Replay frozen future-path gates with independent lots and dynamic exits."""
from common40 import *
from evaluate40 import prediction
from metrics40 import decisions
from execution40 import prepare, simulate
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import replace
import argparse

def recipes():
 roles=read(OUT/'selection.json')['roles'];configs=[]
 for role in ['directed_f1','directed_f05','event_f1','direction_f1']:
  r=roles[role]
  if r is not None:
   key=(r['model'],r['mode'],r['threshold'],r.get('vol_gate',0.))
   if key not in configs:configs.append(key)
 anchor=roles['directed_f1']
 if anchor is not None:
  configs.append((anchor['model'],'net',0.,anchor.get('vol_gate',0.)))
 out=[]
 for m,mode,threshold,vol_gate in configs:
  for hold in ['fixed10','price60','value120']:
   for spacing in [30,120]:
    out.append(dict(id=f'{m}_{mode}_p{threshold:g}_v{vol_gate:g}_{hold}_s{spacing}',model=m,mode=mode,threshold=threshold,vol_gate=vol_gate,hold=hold,spacing=spacing))
 return out

def policy(r):
 h={'fixed10':10,'price60':60,'value120':120}[r['hold']]
 return dict(horizon=h,take=None if h==10 else 500 if h==60 else 800,stop=None if h==10 else 400 if h==60 else 500,
             manage='value' if h==120 else 'price',spacing=r['spacing'],daily_limit=20)

def signals(pred,r):
 selected,side,_=decisions(pred,r['mode'],r['threshold'],r.get('vol_gate',0.));f=pred.copy();f['entry_sign']=np.where(selected,np.where(side==0,1,-1),0)
 return f

def terms(stress):
 return (replace(COST,slip_ticks=1) if stress=='slip1' else COST,.5 if stress=='latency500' else .1,1 if stress=='cap1' else 10)

def run(r,phase,stress='base',trace=False):
 tag=f"{r['id']}_{phase}_{stress}";cp=OUT/'runs'/f'{tag}.json'
 if cp.exists():
  record=read(cp);assert record['trades_hash']==digest(OUT/'runs'/f'{tag}.parquet');return record['result']
 books=joblib.load(ROOT/OLD['books_path']);sessions=prepare(signals(prediction(r['model'],phase),r),books)
 cost,latency,cap=terms(stress);t,stats,daily,curve=simulate(sessions,policy(r),cap=cap,cost=cost,latency=latency,trace=trace)
 result=dict(**r,phase=phase,stress=stress,tag=tag,cap=cap,**stats,min_day_net=float(daily.net_cny.min()),max_day_dd=float(daily.mtm_drawdown.max()),
             min_daily_entries=int(daily.entries.min()),max_daily_entries=int(daily.entries.max()))
 t.to_parquet(OUT/'runs'/f'{tag}.parquet',index=False);csv(OUT/'runs'/f'{tag}_daily.csv',daily)
 if trace:curve.to_parquet(OUT/'curves'/f'{tag}.parquet',index=False)
 dump(cp,dict(result=result,trades_hash=digest(OUT/'runs'/f'{tag}.parquet'),plan_hash=digest(OUT/'model_plan.json'),pred_hash=digest(OUT/'predictions'/f"{r['model']}_{phase}.parquet")))
 print('BACKTEST',tag,len(t),stats['net_cny'],flush=True);return result

def choose(early,items):
 a=early.groupby('id').agg(trades=('trades','sum'),net=('net_cny','sum'),worst=('min_day_net','min'),dd=('max_day_dd','max'),
      unresolved=('unresolved_positions','sum'),min_entries=('min_daily_entries','min')).reset_index()
 a['score']=a.net-.25*a.dd;a['pass']=(a.worst>0)&a.unresolved.eq(0)&a.min_entries.ge(10)
 a=a.sort_values(['pass','score','id'],ascending=[False,False,True]);active=a[a.trades.ge(10)&a.unresolved.eq(0)]
 official=a[a['pass']].id.iloc[0] if a['pass'].any() else 'cash';diagnostic=active.id.iloc[0] if len(active) else None
 value=dict(official=official,diagnostic=diagnostic,recipes=items,early_hash=digest(OUT/'strategies_early.csv'))
 p=OUT/'strategy_selection.json'
 if p.exists():assert read(p)==value
 else:dump(p,value)
 csv(OUT/'strategy_ranking_early.csv',a);return value

def main(phase):
 freeze();items=recipes();results=[]
 if not items:
  dump(OUT/'strategy_selection.json',dict(official='cash',diagnostic=None,recipes=[],early_hash=digest(OUT/'strategies_early.csv') if (OUT/'strategies_early.csv').exists() else None))
  csv(OUT/f'strategies_{phase}.csv',pd.DataFrame())
  print('STRATEGY_SELECTION cash: no precision-qualified recipe',flush=True);return
 if phase=='final':assert read(OUT/'strategy_selection.json')['recipes']==items
 with ProcessPoolExecutor(max_workers=2) as pool:
  tasks=[pool.submit(run,r,ph,st,phase=='final') for ph in (PHASES[:2] if phase=='early' else ['final']) for r in items for st in (['base'] if phase=='early' else ['base','slip1','latency500','cap1'])]
  for t in as_completed(tasks):results.append(t.result())
 f=pd.DataFrame(results).sort_values('tag');csv(OUT/f'strategies_{phase}.csv',f)
 if phase=='early':print('STRATEGY_SELECTION',choose(f,items),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['early','final']);main(p.parse_args().phase)
