"""Independent label and recognition checks plus forecast and account replay."""
from common39 import *
from evaluate39 import prediction,select_early
from strategy39 import signals,policy,terms
from execution39 import prepare,simulate
from reference39 import replay
from audit37 import ledger,equity

def label_audit(meta,labels,books):
 rng=np.random.default_rng(SEED);chosen=rng.choice(len(meta),240,replace=False);cache={};count=0
 for i in chosen:
  r=meta.iloc[i];y=labels.iloc[i];t=int(r.ts_ns)
  if r.session_id not in cache:cache[r.session_id]=book_arrays(books[r.session_id])
  qt,bid,ask,bv,av=cache[r.session_id];mid=(bid+ask)/2
  if y.direction10>=0:
   start=np.flatnonzero(qt==t)[0];end=np.flatnonzero(qt<=t+10*NS)[-1];move=mid[end]-mid[start]
   assert y.direction10==(2 if move>=1 else 0 if move<=-1 else 1);count+=1
  for side,sign in [('long',1),('short',-1)]:
   if np.isfinite(y[f'net10_{side}_bps']) and r.close_ns-t>70*NS:
    cut=(qt>=t)&(qt<=t+14*NS);s=dict(sid=r.session_id,day=r.trade_date,close=int(r.close_ns),
       pt=np.array([t]),probs=np.array([[.1,.1,.8] if sign==1 else [.8,.1,.1]]),spread=np.array([r.spread]),entry_sign=np.array([sign]),carry=np.zeros((1,2)))
    s.update({k:a[cut] for k,a in zip(['qt','bid','ask','bv','av'],[qt,bid,ask,bv,av])})
    p=dict(horizon=10,take=None,stop=None,manage='price',spacing=0,daily_limit=20)
    tr,stats,_,_=simulate([s],p,cap=1);assert stats['unresolved_positions']==0
    net=float(tr.net_cny.sum());np.testing.assert_allclose(net/r.notional_cny*10000,y[f'net10_{side}_bps'],atol=1e-9)
    assert int(net>0)==y[f'opp10_{side}'];count+=2
   name=f'carry10_{side}_bps'
   if np.isfinite(y[name]):
    a=np.flatnonzero(qt>=t+int(.1*NS))[0];b=np.flatnonzero(qt>=t+int(10.1*NS))[0];price=bid if sign==1 else ask
    np.testing.assert_allclose(y[name],sign*(price[b]-price[a])*100/r.notional_cny*10000);count+=1
 return count

def model_audit(meta,labels,full,x):
 from train39 import predict as tree_predict
 from neural39 import predict as neural_predict,setup
 setup();count=0;points=0
 for ph in PHASES:
  fit,cal,test,boundary=split(meta,labels,ph)
  for m,c in CONFIGS.items():
   b=joblib.load(OUT/'models'/f'{m}_{ph}.joblib');assert cached(m,ph)
   assert b['plan_hash']==digest(OUT/'plan.json') and b['labels_hash']==digest(OUT/'labels.parquet')
   np.testing.assert_array_equal(b['fit'],fit);np.testing.assert_array_equal(b['cal'],cal)
   assert labels.last_ns.iloc[fit].max()+10*NS<meta.ts_ns.iloc[cal[0]]
   assert labels.last_ns.iloc[cal].max()+10*NS<boundary
   positions=np.unique(np.linspace(0,len(test)-1,64).astype(int)) if c['kind'] in ['cat','lgb'] else np.arange(len(test));rows=test[positions]
   raw=tree_predict(b,np.asarray(x[meta.factor_row.iloc[rows]])) if c['kind'] in ['cat','lgb'] else neural_predict(b,full,x,meta,rows)
   p=prediction(m,ph);np.testing.assert_array_equal(p.ts_ns,meta.ts_ns.iloc[test])
   np.testing.assert_allclose(calibrated(raw,b['calibration']),p[PROBS+TARGETS+OPROB].iloc[positions],rtol=2e-5,atol=2e-5)
   assert np.isfinite(p[PROBS+TARGETS+OPROB]).all().all();np.testing.assert_allclose(p[PROBS].sum(1),1.,atol=1e-6)
   count+=1;points+=len(rows);print('AUDIT_MODEL',m,ph,flush=True)
 return count,points

def recognition_audit(meta,labels):
 # Independent rowwise count for every frozen final recognition choice, including
 # unknown labels; neither predicted side nor signal gate may alter total positives.
 s=pd.read_csv(OUT/'selected_final.csv');tested=0
 for r in s[s.domain.eq('all_points')&s.day.eq('all')].itertuples(index=False):
  p=prediction(r.model,'final');truth=labels[meta.trade_date.isin(FOLDS['final'][1])].reset_index(drop=True)
  tp=fp=fn=positive=unknown=0
  for a,b in zip(p.itertuples(index=False),truth.itertuples(index=False)):
   side=0 if a.p_profit10_long>=a.p_profit10_short else 1
   if r.mode=='event':on=a.p_profit10_either>=r.threshold
   elif r.mode=='directed':on=max(a.p_profit10_long,a.p_profit10_short)>=r.threshold
   else:
    probs=[a.p10_down,a.p10_flat,a.p10_up];winner=int(np.argmax(probs));side=0 if winner==2 else 1;on=winner!=1 and probs[winner]>=r.threshold
   pair=[b.opp10_long,b.opp10_short]
   if not np.isfinite(pair).all():unknown+=int(on);continue
   exists=max(pair)>0;positive+=int(exists);correct=exists if r.mode=='event' else pair[side]>0
   tp+=int(on and correct);fp+=int(on and not correct);fn+=int(exists and not(on and correct))
  assert (tp,fp,fn,positive,unknown)==(r.true_positive,r.false_positive,r.false_negative,r.true_opportunities,r.unknown_signals)
  tested+=1
 # All thresholds/models share the exact14.26559percent paired-valid domain.
 for phase in ['early','final']:
  frame=pd.read_csv(OUT/f'recognition_{phase}.csv')
  assert frame.groupby(['phase','domain','day']).true_opportunities.nunique().eq(1).all()
  assert frame.groupby(['phase','domain','day']).valid.nunique().eq(1).all()
 before=digest(OUT/'selection.json');select_early(pd.read_csv(OUT/'recognition_early.csv',float_precision='round_trip'));assert digest(OUT/'selection.json')==before
 return tested

def account_audit():
 records=pd.concat([pd.read_csv(OUT/f'strategies_{p}.csv') for p in ['early','final']],ignore_index=True)
 items={r['id']:r for r in read(OUT/'strategy_selection.json')['recipes']};books=joblib.load(ROOT/OLD['books_path']);counter=0;cache={}
 for r in records.itertuples(index=False):
  t=pd.read_parquet(OUT/'runs'/f'{r.tag}.parquet');cp=read(OUT/'runs'/f'{r.tag}.json')
  assert cp['trades_hash']==digest(OUT/'runs'/f'{r.tag}.parquet');assert cp['plan_hash']==digest(OUT/'plan.json')
  assert cp['pred_hash']==digest(OUT/'predictions'/f'{r.model}_{r.phase}.parquet')
  assert len(t)==r.trades==r.filled_entries and r.unresolved_positions==0
  np.testing.assert_allclose(t.net_cny.sum(),r.net_cny);assert r.max_reserved_lots<=10 and r.max_daily_entries<=20
  assert r.qualified_signals==sum(getattr(r,c) for c in ['submitted_entries','capacity_blocks','stale_blocks','budget_blocks','spacing_blocks'])
  if r.phase=='final':
   if r.model not in cache:cache[r.model]=prediction(r.model,'final')
   recipe=items[r.id];sessions=prepare(signals(cache[r.model],recipe),books);cost,latency,cap=terms(r.stress)
   ledger(t,sessions,cost,latency);ref=replay(sessions,policy(recipe),cap,cost,latency)
   assert len(ref)==len(t) and ref.attrs['unresolved']==0
   if len(t):pd.testing.assert_frame_equal(t[ref.columns],ref,check_dtype=False,rtol=0,atol=1e-8)
   curve=pd.read_parquet(OUT/'curves'/f'{r.tag}.parquet');np.testing.assert_allclose(equity(t,curve,sessions,cost),r.mtm_drawdown)
   counter+=1
 return len(records),counter

def main():
 freeze();meta,labels,full,x=load();books=joblib.load(ROOT/OLD['books_path'])
 nlabels=label_audit(meta,labels,books);nmodels,points=model_audit(meta,labels,full,x)
 recognition=recognition_audit(meta,labels);runs,accounts=account_audit()
 result=dict(passed=True,labels=nlabels,models=nmodels,prediction_rows=points,independent_recognition_counts=recognition,
             ledgers=runs,independent_accounts=accounts,unresolved_runs=0,frozen_selection_unchanged=True)
 dump(OUT/'audit.json',result);print('AUDIT',result,flush=True)

if __name__=='__main__':main()
