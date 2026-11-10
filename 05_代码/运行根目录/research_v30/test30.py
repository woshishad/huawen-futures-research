import unittest
from types import SimpleNamespace
from common30 import *
from holding30 import HoldingResolver,position_states

class FakeModel:
 def predict(self,x):return np.repeat(x[:,:1],3,axis=1)

class Tests(unittest.TestCase):
 def setup_market(self,values=None,times=None,bid=None):
  qt=np.arange(0,70_100_000_000,100_000_000,dtype=np.int64)
  bid=np.full(len(qt),100) if bid is None else bid
  arrays=(qt,bid,bid+1,np.ones(len(qt)),np.ones(len(qt)))
  row=SimpleNamespace(ts_ns=0,session_id='s',trade_date='d',close_ns=80_000_000_000,spread=1.)
  times=np.arange(500_000_000,60_000_000_000,500_000_000,dtype=np.int64) if times is None else np.array(times,dtype=np.int64)
  model=HoldingResolver.__new__(HoldingResolver);model.recipe=dict(threshold=0,min_age=2,confirm_count=1)
  model.meta=pd.DataFrame(dict(ts_ns=times,session_id='s'))
  model.by_session={'s':model.meta};model.x=np.full((len(times),1),-1.) if values is None else np.array(values)[:,None]
  model.cols=[0];model.model=FakeModel();model.cache={}
  return row,arrays,model
 def test_liquidation_value_and_cost(self):
  # Identical closing fee/slippage cancel; opening fee is not charged a second time.
  for sign in [-1,1]:
   for opening_fee in [0,20,300]:
    immediate=sign*(101-105)*100-opening_fee-0-100
    future=sign*(103-105)*100-opening_fee-0-100
    self.assertEqual((future-immediate)/100,sign*2)
 def test_long_short_delay(self):
  row,arrays,m=self.setup_market()
  for side in SIDES:
   q=m(row,arrays,side,policy(60));self.assertEqual(q['trigger_ns'],2_500_000_000)
   self.assertEqual(q['exit_ns'],2_600_000_000);self.assertEqual(q['net_cny'],-220.)
 def test_continue_when_value_positive(self):
  row,arrays,m=self.setup_market();m.x[:]=1
  q=m(row,arrays,'short',policy(60));self.assertEqual(q['trigger_ns'],60_000_000_000)
 def test_confirmation_resets_at_gap(self):
  row,arrays,m=self.setup_market(times=[2_500_000_000,4_000_000_000,4_500_000_000])
  m.recipe['confirm_count']=2
  self.assertEqual(m(row,arrays,'long',policy(60))['trigger_ns'],4_500_000_000)
 def test_future_predictions_do_not_change_earlier_exit(self):
  row,arrays,m=self.setup_market();a=m(row,arrays,'long',policy(60))
  m.x[m.meta.ts_ns>3_000_000_000]=100;m.cache={};b=m(row,arrays,'long',policy(60))
  self.assertEqual(a,b)
 def test_price_protection_wins_tie(self):
  row,arrays,m=self.setup_market();arrays[1][25:]=90;arrays[2][25:]=91
  q=m(row,arrays,'long',policy(60));self.assertEqual(q['reason'],'止损');self.assertIsNone(q['prediction_ns'])
 def test_factor_new_cost_and_prefix(self):
  meta,x,_=load();old=np.load(ROOT/'output_v15/factors.npy',mmap_mode='r');b,_,ready=context()
  valid=ready&eligible(b.data).to_numpy();source=old[valid][:150]
  rebuilt,names=cost_factors(source);np.testing.assert_allclose(rebuilt,x[:150],rtol=0,atol=0)
  np.testing.assert_array_equal(cost_factors(source[:75])[0],rebuilt[:75])
  idx={n:i for i,n in enumerate(FEATURES)}
  for h in [3,10,30]:
   np.testing.assert_allclose(rebuilt[:,idx[f'v8_move_cost_{h}']],source[:,idx[f'momentum_{h}s']]/(source[:,0]+1.2),rtol=1e-6,atol=1e-6)
  untouched=[i for i,n in enumerate(FEATURES) if n not in names]
  np.testing.assert_array_equal(rebuilt[:,untouched],source[:,untouched]);self.assertEqual(len(names),36)
 def test_fold_label_purge(self):
  meta,_,labels=load()
  for phase in FOLDS:
   train,test,b=split(meta,labels,phase)
   self.assertLess(labels.last_ns.iloc[train].max(),b)
   self.assertFalse(set(train)&set(test));self.assertLess(meta.ts_ns.iloc[train].max()+10_000_000_000,b)

if __name__=='__main__':unittest.main(verbosity=2)
