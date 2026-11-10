"""Continuation value with cash-consistent liquidation alternatives."""
from common30 import *
from catboost import CatBoostRegressor
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse,time
EXTRA_TARGETS=['delta5','delta10','delta30']

def position_states(arrays,obs_times,entry_ns,entry_price,sign,deadline,entry_spread,cost=COST):
 qt,bid,ask,_,_=arrays;start=int(np.searchsorted(qt,entry_ns));k=np.searchsorted(qt,obs_times,side='right')-1
 opening=int(round(entry_price/TICK));marks=bid if sign==1 else ask
 net=sign*(marks[start:]-opening)-cost.fee/TICK_VALUE-cost.slippage/TICK_VALUE
 peak=np.maximum.accumulate(net);current=net[k-start];high=peak[k-start]
 return np.column_stack([np.full(len(k),sign),(obs_times-entry_ns)/1e9,current,high,high-current,
                         (deadline-obs_times)/1e9,np.full(len(k),entry_spread)])

def prepare():
 meta,x,lab=load();books=joblib.load(ROOT/OLD['books_path']);records=[]
 anchors=meta.assign(bucket=meta.ts_ns//16_000_000_000).drop_duplicates(['session_id','bucket'])
 session_rows={sid:g for sid,g in meta.groupby('session_id',sort=False)}
 for sid,g in anchors.groupby('session_id',sort=False):
  arrays=book_arrays(books[sid]);qt,bid,ask,_,_=arrays;observed=session_rows[sid];ot=observed.ts_ns.to_numpy()
  for r in g.itertuples():
   for side in SIDES:
    q=resolve(r,arrays,side,policy(60))
    if not q['filled'] or q['exit_ns'] is None:continue
    wanted=q['entry_ns']+np.array([2,5,10,20,40,55],dtype=np.int64)*1_000_000_000
    obsix=np.unique(np.searchsorted(ot,wanted));obsix=obsix[obsix<len(ot)]
    obsix=obsix[ot[obsix]<q['trigger_ns']]
    if not len(obsix):continue
    times=ot[obsix];k=np.searchsorted(qt,times,side='right')-1
    ok=(times-qt[k]<=1_000_000_000);obsix=obsix[ok];times=times[ok]
    sign=1 if side=='long' else -1;marks=bid if sign==1 else ask
    deadline=min(r.ts_ns+60_000_000_000,r.close_ns-2_000_000_000)
    states=position_states(arrays,times,q['entry_ns'],q['entry_price'],sign,deadline,r.spread)
    for j,now in enumerate(times):
     immediate=int(np.searchsorted(qt,now+100_000_000));endix=[int(np.searchsorted(qt,min(now+int(h*1e9),q['trigger_ns'])+100_000_000)) for h in [5,10,30]]
     if max(endix+[immediate])>=len(qt):continue
     record=dict(row_idx=int(observed.index[obsix[j]]),trade_date=r.trade_date,session_id=sid,
      entry_decision_ns=r.ts_ns,entry_ns=q['entry_ns'],obs_ns=int(now),immediate_ns=int(qt[immediate]),
      entry_price=q['entry_price'],deadline_ns=deadline,base_trigger_ns=q['trigger_ns'],last_ns=int(qt[max(endix)]))
     record.update({name:float(states[j,i]) for i,name in enumerate(STATE_NAMES)})
     for h,kx in zip([5,10,30],endix):
      record[f'delta{h}']=float(sign*(marks[kx]-marks[immediate]));record[f'exit{h}_ns']=int(qt[kx])
     records.append(record)
  print('HOLD_STATES',sid,len(records),flush=True)
 states=pd.DataFrame(records);states.to_parquet(OUT/'holding_states.parquet',index=False)
 dump(OUT/'holding_prepared.json',dict(states=len(states),hypothetical_entries=states.groupby(['entry_decision_ns','side']).ngroups,
  target='sign*(future executable closing quote-immediate executable closing quote), ticks; one identical closing fee/slippage cancels. Opening is sunk.',
  related_samples=True,minimum_age=float(states.age.min())))

def fit(phase):
 ck=OUT/'checkpoints'/f'holding_{phase}.json'
 if ck.exists():return read(ck)
 start=time.monotonic();meta,x,_=load();s=pd.read_parquet(OUT/'holding_states.parquet');days,valid=FOLDS[phase]
 boundary=int(meta.loc[meta.trade_date.isin(valid),'ts_ns'].min())
 train=s[s.trade_date.isin(days)&(s.last_ns<boundary)&(s.obs_ns+10_000_000_000<boundary)]
 test=s[s.trade_date.isin(valid)];cols=read(OUT/'checkpoints'/f'features_{phase}.json')['ranked'][:64]
 def matrix(f):return np.column_stack([x[np.ix_(f.row_idx.to_numpy(),cols)],f[STATE_NAMES].to_numpy()])
 w=day_weights(train);count=train.groupby(['entry_decision_ns','side']).obs_ns.transform('size').to_numpy();w=w/count;w/=w.mean()
 model=CatBoostRegressor(iterations=700,depth=5,learning_rate=.03,l2_leaf_reg=30,border_count=64,
  random_seed=20260918,loss_function='MultiRMSE',thread_count=4,verbose=False,allow_writing_files=False)
 model.fit(matrix(train),train[EXTRA_TARGETS],sample_weight=w);model.save_model(str(OUT/'models'/f'holding_{phase}.cbm'))
 prediction=model.predict(matrix(test));records=[];saved=test.copy()
 for j,n in enumerate(EXTRA_TARGETS):
  y=test[n].to_numpy();p=prediction[:,j];constant=float(np.average(train[n],weights=w))
  saved[f'pred_{n}']=p
  records.append(dict(phase=phase,horizon=n,samples=len(y),rmse=float(np.sqrt(np.mean((p-y)**2))),
   zero_rmse=float(np.sqrt(np.mean(y**2))),constant_rmse=float(np.sqrt(np.mean((y-constant)**2))),
   sign_accuracy=float(np.mean((p>0)==(y>0))),positive_rate=float(np.mean(y>0)),mean_prediction=float(p.mean())))
 saved.to_parquet(OUT/'predictions'/f'holding_{phase}.parquet',index=False);csv(OUT/'checkpoints'/f'holding_{phase}_metrics.csv',pd.DataFrame(records))
 result=dict(phase=phase,columns=cols,features=[FEATURES[c] for c in cols]+STATE_NAMES,train_rows=len(train),test_rows=len(test),
  last_label_ns=int(train.last_ns.max()),boundary=boundary,seconds=time.monotonic()-start,trees=700)
 dump(ck,result);print('HOLD_TRAINED',phase,round(result['seconds'],1),flush=True);return result

def recipes():
 return [dict(id=f'hold_e{e}_age{age}_n{count}',threshold=e,min_age=age,confirm_count=count)
         for e in [-1,0] for age in [2,5] for count in [1,2]]

class HoldingResolver:
 def __init__(self,phase,recipe):
  self.recipe=recipe;self.meta,self.x,_=load();self.by_session={sid:g for sid,g in self.meta.groupby('session_id')}
  self.cols=read(OUT/'checkpoints'/f'holding_{phase}.json')['columns'];self.model=CatBoostRegressor()
  self.model.load_model(str(OUT/'models'/f'holding_{phase}.cbm'));self.cache={}
 def candidates(self,row,arrays,side,base,ex,cost):
  key=(int(row.ts_ns),side,ex.latency,cost.open_cny,cost.close_cny,cost.slip_ticks)
  if key in self.cache:return self.cache[key]
  g=self.by_session[row.session_id];times=g.ts_ns.to_numpy();ix=np.flatnonzero((times>=base['entry_ns']+2_000_000_000)&(times<base['trigger_ns']))
  times=times[ix];qt=arrays[0];k=np.searchsorted(qt,times,side='right')-1
  ok=times-qt[k]<=1_000_000_000;ix=ix[ok];times=times[ok]
  deadline=min(int(row.ts_ns)+60_000_000_000,int(row.close_ns)-2_000_000_000)
  states=position_states(arrays,times,base['entry_ns'],base['entry_price'],1 if side=='long' else -1,deadline,row.spread,cost)
  mat=np.column_stack([self.x[np.ix_(g.index.to_numpy()[ix],self.cols)],states])
  values=self.model.predict(mat) if len(mat) else np.empty((0,3))
  result=(times,states,values);self.cache[key]=result;return result
 def __call__(self,row,arrays,side,pol,obs=None,ex=EX,cost=COST):
  base=resolve(row,arrays,side,pol,ex=ex,cost=cost)
  if not base['filled'] or base['exit_ns'] is None:return base
  times,states,values=self.candidates(row,arrays,side,base,ex,cost)
  hits=np.max(values,axis=1)<self.recipe['threshold'] if len(values) else np.zeros(0,bool)
  count=0;last=None;trigger=None;pred_value=None
  for now,state,hit,p in zip(times,states,hits,values):
   if last is None or now-last>1_000_000_000:count=0
   last=now;count=count+1 if hit and state[1]>=self.recipe['min_age'] else 0
   if count>=self.recipe['confirm_count']:trigger=int(now);pred_value=float(max(p));break
  if trigger is None:return base
  qt,bid,ask,_,_=arrays;delay=int(ex.latency*1e9);j=int(np.searchsorted(qt,trigger+delay,side='left' if delay else 'right'))
  if j>=len(qt):base.update(exit_ns=None,net_cny=np.nan);return base
  e=int(np.searchsorted(qt,base['entry_ns']));sign=1 if side=='long' else -1
  opening=int(round(base['entry_price']/TICK));closing=int(bid[j] if sign==1 else ask[j]);marks=bid[e:j+1] if sign==1 else ask[e:j+1]
  path=np.r_[0.,sign*(marks-opening)*TICK_VALUE-cost.fee-cost.slippage]
  base.update(trigger_ns=trigger,prediction_ns=trigger,exit_ns=int(qt[j]),exit_price=closing*TICK,
   effective_exit_price=(closing-sign*cost.slip_ticks)*TICK,gross_cny=float(sign*(closing-opening)*TICK_VALUE),net_cny=float(path[-1]),
   reason='持仓价值转负',path_min=float(path.min()),path_max=float(path.max()),path_drawdown=float((np.maximum.accumulate(path)-path).max()),
   max_quote_gap=float(np.diff(qt[e:j+1]).max()/1e9) if j>e else 0.,continuation_value=pred_value)
  return base

def evaluate(phase):
 from evaluate30 import make_signals
 books=joblib.load(ROOT/OLD['books_path']);baseline=legacy_signals('stack_rules','d5_lr030_n700','direction',phase)
 entries={'legacy':(baseline,policy(60))}
 if phase=='final':
  for branch,r in read(OUT/'frozen_selection.json')['choices'].items():
   # For a clean B experiment every entry stream uses the same60s protective policy.
   entries[branch]=(make_signals(r,phase),policy(60))
 candidates=recipes() if phase!='final' else [read(OUT/'holding_selection.json')['choice']]
 summaries=[];paired_rows=[];daily=[]
 for source,(s,pol) in entries.items():
  old,old_audit=simulate(s,pol,books);csv(OUT/'trades'/f'B_{source}_fixed60_{phase}_base.csv',old)
  lookup=s.set_index('ts_ns');resolver=HoldingResolver(phase,candidates[0])
  for r in candidates:
   resolver.recipe=r
   stresses=['base'] if phase!='final' else ['base','latency500','extra_half_tick','extra_fee20']
   for stress in stresses:
    ex,cost=scenarios(stress);t,a=simulate(s,pol,books,ex=ex,cost=cost,resolver=resolver)
    tag=f"B_{source}_{r['id']}_{phase}_{stress}";csv(OUT/'trades'/f'{tag}.csv',t);dump(OUT/'trades'/f'{tag}.json',a)
    record=dict(source=source,**r,phase=phase,stress=stress,tag=tag,model_exits=int(t.prediction_ns.notna().sum()),**statistics(t,a))
    if stress=='base':
     pairs=[]
     for tr in old.itertuples(index=False):
      row=lookup.loc[tr.decision_ns].copy();row['ts_ns']=tr.decision_ns
      q=resolver(row,book_arrays(books[tr.session_id]),'long' if tr.direction==1 else 'short',pol)
      assert q['entry_ns']==tr.entry_ns
      pairs.append(q['net_cny']);paired_rows.append(dict(source=source,variant=r['id'],phase=phase,decision_ns=tr.decision_ns,
       original_net=tr.net_cny,new_net=q['net_cny'],original_exit=tr.exit_ns,new_exit=q['exit_ns'],reason=q['reason']))
     record.update(fixed60_net=float(old.net_cny.sum()),fixed60_trades=len(old),paired_net=float(sum(pairs)),
      exit_effect=float(sum(pairs)-old.net_cny.sum()),reentry_effect=float(t.net_cny.sum()-sum(pairs)))
     for day in s.trade_date.unique():daily.append(dict(source=source,variant=r['id'],phase=phase,day=day,**statistics(t[t.trade_date.eq(day)],{})))
    summaries.append(record)
 result=pd.DataFrame(summaries);csv(OUT/f'holding_strategy_{phase}.csv',result);csv(OUT/f'holding_pairs_{phase}.csv',pd.DataFrame(paired_rows));csv(OUT/f'holding_daily_{phase}.csv',pd.DataFrame(daily))
 if phase!='final':
  ranked=result[result.trades>=3].sort_values(['utility','id'],ascending=[False,True]);best=ranked.iloc[0]
  choice=next(r for r in candidates if r['id']==best.id)
  dump(OUT/'holding_selection.json',dict(choice=choice,early_net=float(best.net_cny),baseline_net=float(best.fixed60_net),
   early_exit_effect=float(best.exit_effect),early_pass=bool(best.exit_effect>0),selection_date=phase))
 print(result[['source','id','phase','stress','trades','net_cny','exit_effect']].to_string(index=False),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','train_early','train_final','early','final']);a=p.parse_args()
 if a.stage=='prepare':prepare()
 elif a.stage.startswith('train'):
  phases=EARLY if a.stage=='train_early' else ['final']
  if a.stage=='train_final':assert (OUT/'holding_selection.json').exists()
  with ProcessPoolExecutor(max_workers=2) as pool:
   for f in as_completed([pool.submit(fit,phase) for phase in phases]):f.result()
 elif a.stage=='early':evaluate('2026-06-18')
 else:evaluate('final')
