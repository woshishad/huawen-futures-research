from common30 import *
import argparse

def recipes():
 return [dict(id=f'{branch}_{m}_h{h}_e{v}',branch=branch,model=m,horizon=h,threshold=v)
  for branch in ['A','C'] for m in SPECS for h in HORIZONS for v in [0,1]]

def make_signals(recipe,phase,pred=None,direction=None):
 if pred is None:pred=pd.read_parquet(OUT/'predictions'/f"{recipe['model']}_{phase}.parquet")
 s=pred[META].copy();h=recipe['horizon'];threshold=recipe['threshold']
 preferred=pred[f'ev_h{h}_long'].to_numpy()>=pred[f'ev_h{h}_short'].to_numpy()
 if recipe['branch']=='C':
  if direction is None:direction=forecast('d5_lr030_n700',phase).set_index('ts_ns')
  d=direction.reindex(pred.ts_ns)
 for side,mask in [('long',preferred),('short',~preferred)]:
  value=pred[f'ev_h{h}_{side}'].to_numpy()-threshold
  if recipe['branch']=='C':mask=mask&(d['p_up' if side=='long' else 'p_down'].to_numpy()>.5)
  s[f'pred_{side}']=np.where(mask,value,-1.)
 return s

def evaluate(phases,stress=False):
 books=joblib.load(ROOT/OLD['books_path']);records=[];daily=[]
 for phase in phases:
  direction=forecast('d5_lr030_n700',phase).set_index('ts_ns');cache={}
  for r in recipes():
   if r['model'] not in cache:cache[r['model']]=pd.read_parquet(OUT/'predictions'/f"{r['model']}_{phase}.parquet")
   s=make_signals(r,phase,cache[r['model']],direction)
   t,a=simulate(s,policy(r['horizon']),books);tag=f"{r['id']}_{phase}_base"
   csv(OUT/'trades'/f'{tag}.csv',t);dump(OUT/'trades'/f'{tag}.json',a)
   records.append(dict(**r,phase=phase,stress='base',tag=tag,**statistics(t,a)))
   for day in s.trade_date.unique():daily.append(dict(**r,phase=phase,day=day,**statistics(t[t.trade_date.eq(day)],{})))
  print('BACKTEST',phase,len(records),flush=True)
 if stress:
  chosen=read(OUT/'frozen_selection.json')['choices']
  for branch,r in chosen.items():
   s=make_signals(r,'final');s.to_parquet(OUT/'signals'/f'{branch}_selected_final.parquet',index=False)
   for name in ['latency500','extra_half_tick','extra_fee20']:
    ex,cost=scenarios(name);t,a=simulate(s,policy(r['horizon']),books,ex=ex,cost=cost);tag=f"{r['id']}_final_{name}"
    csv(OUT/'trades'/f'{tag}.csv',t);dump(OUT/'trades'/f'{tag}.json',a)
    records.append(dict(**r,phase='final',stress=name,tag=tag,**statistics(t,a)))
 result=pd.DataFrame(records);suffix='final' if stress else 'early'
 csv(OUT/f'strategy_{suffix}.csv',result);csv(OUT/f'daily_{suffix}.csv',pd.DataFrame(daily))
 return result

def select(early):
 ranking=early.groupby(['id','branch','model','horizon','threshold'],as_index=False).agg(net=('net_cny','sum'),
  trades=('trades','sum'),dd=('mtm_drawdown','max'),unresolved=('unresolved_positions','sum'),min_day_net=('net_cny','min'))
 ranking['utility']=ranking.net-.25*ranking.dd
 ranking['features']=ranking.model.map(lambda m:128 if SPECS[m]['view']=='top128' else 64 if SPECS[m]['view']=='top64' else len([n for n in FEATURES if group(n)!=SPECS[m]['view'][3:]]) if SPECS[m]['view'].startswith('no_') else 438)
 ranking['rounds']=ranking.model.map(lambda m:SPECS[m]['iterations']);choices={}
 for branch in ['A','C']:
  r=ranking[(ranking.branch==branch)&(ranking.trades>=3)&(ranking.unresolved==0)].sort_values(['utility','features','rounds','id'],ascending=[False,True,True,True]).iloc[0]
  item=next(x for x in recipes() if x['id']==r.id).copy();item.update(early_net=float(r.net),early_trades=int(r.trades),early_pass=bool(r.net>0))
  choices[branch]=item
 score=pd.read_csv(OUT/'prediction_scores.csv');score=score[score.phase.isin(EARLY)]
 score=score.groupby('model').rmse.mean().sort_values()
 selection=dict(choices=choices,prediction_rmse_winner=score.index[0],independent_unseen=False,production_policy='cash')
 csv(OUT/'early_ranking.csv',ranking.sort_values('utility',ascending=False))
 dump(OUT/'frozen_selection.json',selection);print('FROZEN',selection,flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['early','final']);a=p.parse_args()
 if a.phase=='early':select(evaluate(EARLY))
 else:evaluate(['final'],True)
