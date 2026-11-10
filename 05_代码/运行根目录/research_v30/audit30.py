"""Independent scalar labels, selected strategy replay and artifact integrity."""
from common30 import *
from audit29 import independent_one,replay
from holding30 import HoldingResolver,position_states,STATE_NAMES
from evaluate30 import make_signals
from catboost import CatBoostRegressor,CatBoostClassifier

def independent_hold(row,quotes,side,pol,ex,cost,engine):
 q=independent_one(row,quotes,None,side,pol,ex,cost)
 if not q['filled'] or q['exit_ns'] is None:return q
 qt=quotes.ts_ns.to_numpy(np.int64);sign=1 if side=='long' else -1
 mark=np.rint(quotes['bid_price1' if sign==1 else 'ask_price1'].to_numpy()/TICK).astype(int)
 opening=int(round(q['entry_price']/TICK));e=int(np.flatnonzero(qt==q['entry_ns'])[0])
 g=engine.by_session[row.session_id];g=g[(g.ts_ns>=q['entry_ns']+2_000_000_000)&(g.ts_ns<q['trigger_ns'])]
 times=[];mat=[];deadline=min(row.ts_ns+60_000_000_000,row.close_ns-2_000_000_000)
 for ix,p in g.iterrows():
  past=np.flatnonzero(qt<=p.ts_ns)
  if not len(past) or p.ts_ns-qt[past[-1]]>1_000_000_000:continue
  k=int(past[-1]);path=[sign*(int(mark[a])-opening)-(cost.open_cny+cost.close_cny+2*cost.slip_ticks*TICK_VALUE)/TICK_VALUE for a in range(e,k+1)]
  state=[sign,(int(p.ts_ns)-q['entry_ns'])/1e9,path[-1],max(path),max(path)-path[-1],(deadline-int(p.ts_ns))/1e9,row.spread]
  times.append(int(p.ts_ns));mat.append(np.r_[engine.x[ix,engine.cols],state])
 pred=engine.model.predict(np.array(mat)) if mat else []
 count=0;last=None;hit=None
 for now,features,values in zip(times,mat,pred):
  if last is None or now-last>1_000_000_000:count=0
  last=now
  count=count+1 if max(values)<engine.recipe['threshold'] and features[-6]>=engine.recipe['min_age'] else 0
  if count>=engine.recipe['confirm_count']:hit=now;break
 if hit is None:return q
 after=np.flatnonzero(qt>=hit+int(ex.latency*1e9)) if ex.latency else np.flatnonzero(qt>hit)
 q.update(trigger_ns=hit,prediction_ns=hit,reason='持仓价值转负',exit_ns=None)
 if not len(after):return q
 j=int(after[0]);cash=[0.]+[sign*(int(mark[a])-opening)*TICK_VALUE-cost.open_cny-cost.close_cny-2*cost.slip_ticks*TICK_VALUE for a in range(e,j+1)]
 peak=0.;dd=0.
 for value in cash:peak=max(peak,value);dd=max(dd,peak-value)
 q.update(exit_ns=int(qt[j]),exit_price=int(mark[j])*TICK,gross_cny=sign*(int(mark[j])-opening)*TICK_VALUE,
  net_cny=cash[-1],path_min=min(cash),path_max=max(cash),path_drawdown=dd,
  max_quote_gap=float(np.diff(qt[e:j+1]).max()/1e9) if j>e else 0.)
 return q

def replay_hold(s,books,pol,engine,ex,cost):
 rows=[];occupied=-1;pnl={};counts={};stopped=set();a=dict(signals=0,entry_timeout=0,entry_spread_cancel=0,late_exits=0,unresolved_positions=0,daily_blocks=0)
 for r in s.sort_values('ts_ns').itertuples(index=False):
  day=r.trade_date;t=int(r.ts_ns)
  if max(r.pred_long,r.pred_short)<=0 or t<=occupied or r.spread>ex.max_spread+1e-6 or r.close_ns-t<=20_000_000_000:continue
  if day in stopped or pnl.get(day,0)<=-ex.daily_loss or counts.get(day,0)>=ex.daily_limit:a['daily_blocks']+=1;continue
  a['signals']+=1;side='long' if r.pred_long>=r.pred_short else 'short'
  q=independent_hold(r,books[r.session_id],side,pol,ex,cost,engine)
  if not q['filled']:
   a['entry_timeout' if q['entry_state']=='timeout' else 'entry_spread_cancel']+=1;occupied=q['occupied_ns'];continue
  if q['exit_ns'] is None:a['unresolved_positions']+=1;break
  if pnl.get(day,0)+q['path_min']<=-ex.daily_loss:stopped.add(day)
  late=q['exit_ns']-q['trigger_ns']-int(ex.latency*1e9)>2_000_000_000;a['late_exits']+=int(late)
  q.update(decision_ns=t,direction=1 if side=='long' else -1,exit_reason=q['reason']);rows.append(q)
  pnl[day]=pnl.get(day,0)+q['net_cny'];counts[day]=counts.get(day,0)+1;occupied=q['exit_ns']+int(ex.cooldown*1e9)
 return pd.DataFrame(rows),a

def compare(actual,saved,audit,tag):
 assert len(actual)==len(saved),tag
 keys=['decision_ns','entry_ns','exit_ns','trigger_ns','direction','entry_price','exit_price','gross_cny','net_cny','path_min','path_max','path_drawdown']
 if len(saved):
  np.testing.assert_allclose(actual[keys].to_numpy(float),saved[keys].to_numpy(float),atol=1e-7,rtol=1e-14,err_msg=tag)
  assert list(actual.exit_reason)==list(saved.exit_reason),tag
  np.testing.assert_allclose(saved.gross_cny-saved.fee_cny-saved.slippage_cny,saved.net_cny)
 assert audit==read(OUT/'trades'/f'{tag}.json'),tag

def main():
 plan=read(OUT/'plan.json');meta,x,lab=load();books=joblib.load(ROOT/OLD['books_path']);labels_checked=0
 for ix in np.unique(np.linspace(0,len(meta)-1,71).astype(int)):
  r=meta.iloc[ix]
  for h in HORIZONS:
   for side in SIDES:
    q=independent_one(r,books[r.session_id],None,side,policy(h),EX,COST);n=f'h{h}_{side}'
    assert q['filled']==lab[f'filled_{n}'].iloc[ix]
    if q['filled']:
     assert q['exit_ns']==lab[f'exit_{n}'].iloc[ix]
     np.testing.assert_allclose(q['net_cny']/TICK_VALUE,lab[n].iloc[ix],atol=1e-9)
    labels_checked+=1
 print('AUDIT policy labels',labels_checked,flush=True)
 # Independent continuation targets and state reconstruction from underlying quotes.
 states=pd.read_parquet(OUT/'holding_states.parquet');hold_checks=0
 for r in states.iloc[np.unique(np.linspace(0,len(states)-1,151).astype(int))].itertuples(index=False):
  quotes=books[r.session_id];qt=quotes.ts_ns.to_numpy(np.int64);sign=int(r.side)
  mark=np.rint(quotes['bid_price1' if sign==1 else 'ask_price1'].to_numpy()/TICK).astype(int)
  decision=meta[meta.ts_ns==r.entry_decision_ns].iloc[0]
  base=independent_one(decision,quotes,None,'long' if sign==1 else 'short',policy(60),EX,COST)
  assert base['trigger_ns']==r.base_trigger_ns
  immediate=int(np.flatnonzero(qt>=r.obs_ns+100_000_000)[0]);assert qt[immediate]==r.immediate_ns
  for h in [5,10,30]:
   target=min(r.obs_ns+int(h*1e9),base['trigger_ns']);k=int(np.flatnonzero(qt>=target+100_000_000)[0])
   assert qt[k]==getattr(r,f'exit{h}_ns')
   assert sign*(mark[k]-mark[immediate])==getattr(r,f'delta{h}');hold_checks+=1
  end=int(np.flatnonzero(qt<=r.obs_ns)[-1]);start=int(np.flatnonzero(qt==r.entry_ns)[0]);opening=int(round(r.entry_price/TICK))
  cash=sign*(mark[start:end+1]-opening)-1.2
  np.testing.assert_allclose([r.net,r.peak,r.drawdown],[cash[-1],max(cash),max(cash)-cash[-1]],atol=1e-10)
 print('AUDIT hold targets',hold_checks,flush=True)
 replay_count=0;trade_count=0;selection=read(OUT/'frozen_selection.json')['choices']
 records=pd.read_csv(OUT/'strategy_final.csv');early=pd.read_csv(OUT/'strategy_early.csv')
 for branch,r in selection.items():
  for phase in [*EARLY,'final']:
   s=make_signals(r,phase);df=records if phase=='final' else early
   for item in df[(df.id==r['id'])&(df.phase==phase)].itertuples(index=False):
    ex,cost=scenarios(item.stress);actual,a=replay(s,books,None,policy(r['horizon']),ex,cost)
    saved=pd.read_csv(OUT/'trades'/f'{item.tag}.csv');compare(actual,saved,a,item.tag)
    replay_count+=1;trade_count+=len(saved)
 print('AUDIT selected A/C',replay_count,trade_count,flush=True)
 holding=pd.concat([pd.read_csv(OUT/'holding_strategy_2026-06-18.csv'),pd.read_csv(OUT/'holding_strategy_final.csv')])
 chosen=read(OUT/'holding_selection.json')['choice'];engines={phase:HoldingResolver(phase,chosen) for phase in ['2026-06-18','final']}
 for item in holding[(holding.phase!='final')|(holding.id==chosen['id'])].itertuples(index=False):
  engines[item.phase].recipe=dict(threshold=item.threshold,min_age=item.min_age,confirm_count=item.confirm_count)
  s=legacy_signals('stack_rules','d5_lr030_n700','direction',item.phase) if item.source=='legacy' else make_signals(selection[item.source],item.phase)
  ex,cost=scenarios(item.stress);actual,a=replay_hold(s,books,policy(60),engines[item.phase],ex,cost)
  saved=pd.read_csv(OUT/'trades'/f'{item.tag}.csv');compare(actual,saved,a,item.tag)
  replay_count+=1;trade_count+=len(saved)
 print('AUDIT B replay',replay_count,trade_count,flush=True)
 original=pd.read_csv(V29/'trades/stack_rules_d5_lr030_n700_direction_fixed60_final_base.csv')
 reproduced=pd.read_csv(OUT/'trades/B_legacy_fixed60_final_base.csv')
 pd.testing.assert_frame_equal(original,reproduced,check_dtype=False,rtol=1e-12,atol=1e-7)
 # Serialized model outputs reproduce held-out saved predictions; folds and feature selection are training-only.
 models_checked=0
 for phase in FOLDS:
  train,test,boundary=split(meta,lab,phase);selected=read(OUT/'checkpoints'/f'features_{phase}.json')
  assert selected['last_train_ns']<boundary and selected['training_rows']==len(train)
  for spec in SPECS:
   ck=read(OUT/'checkpoints'/f'{spec}_{phase}.json');assert ck['last_label_ns']<boundary
   p=pd.read_parquet(OUT/'predictions'/f'{spec}_{phase}.parquet');indices=np.unique(np.linspace(0,len(p)-1,31).astype(int))
   mat=x[np.ix_(test[indices],ck['columns'])]
   for kind,cls,prefix in [('net',CatBoostRegressor,'ev'),('profit',CatBoostClassifier,'p')]:
    m=cls();m.load_model(str(OUT/'models'/f'{spec}_{phase}_{kind}.cbm'))
    out=m.predict(mat) if kind=='net' else m.predict_proba(mat)
    np.testing.assert_allclose(out,p.iloc[indices][[f'{prefix}_{n}' for n in TARGETS]],atol=1e-10)
    models_checked+=1
  ck=read(OUT/'checkpoints'/f'holding_{phase}.json');assert ck['last_label_ns']<boundary
  p=pd.read_parquet(OUT/'predictions'/f'holding_{phase}.parquet').iloc[::1000]
  mat=np.column_stack([x[np.ix_(p.row_idx.to_numpy(),ck['columns'])],p[STATE_NAMES]])
  m=CatBoostRegressor();m.load_model(str(OUT/'models'/f'holding_{phase}.cbm'))
  np.testing.assert_allclose(m.predict(mat),p[[f'pred_delta{h}' for h in [5,10,30]]],atol=1e-10);models_checked+=1
 for name,h in plan['protected'].items():assert digest(WORKSPACE/name)==h,name
 frozen=read(OUT/'evaluation_freeze.json')
 for name,h in frozen['code'].items():assert digest(Path(__file__).parent/name)==h,name
 for name,h in frozen['inputs'].items():assert digest(WORKSPACE/name)==h,name
 assert digest(OUT/'frozen_selection.json')==frozen['selection_hash']
 assert digest(OUT/'holding_selection.json')==frozen['holding_selection_hash']
 result=dict(passed=True,policy_label_checks=labels_checked,continuation_target_checks=hold_checks,
  selected_strategy_replays=replay_count,selected_trade_records=trade_count,saved_model_prediction_checks=models_checked,
  historical_files_unchanged=len(plan['protected']),independent_unseen=False)
 dump(OUT/'audit.json',result);print(result,flush=True)

if __name__=='__main__':main()
