"""Check fixed denominators and10s holding timers on causal toy data."""
from common39 import *
from metrics39 import recognition
from execution39 import simulate
from reference39 import replay
from test38 import session,policy
import unittest

class Test39(unittest.TestCase):
 def test_fixed_denominator_wrong_side_and_unknown(self):
  p=pd.DataFrame(dict(ts_ns=np.arange(4)*NS,trade_date='d',session_id='s',
    p10_down=[.1]*4,p10_flat=[.1]*4,p10_up=[.8]*4,
    p_profit10_long=[.8,.8,.8,.8],p_profit10_short=[.1,.1,.1,.1],p_profit10_either=[.9]*4,
    net10_long_bps=[1.]*4,net10_short_bps=[-1.]*4,raw_net10_long_bps=[1.]*4,raw_net10_short_bps=[-1.]*4))
  y=pd.DataFrame(dict(opp10_long=[1,0,0,np.nan],opp10_short=[0,1,0,np.nan]))
  r=recognition(p,y,'toy','early');r=r[r.domain.eq('all_points')&r.day.eq('all')&r.threshold.eq(.5)]
  d=r[r['mode'].eq('directed')].iloc[0];e=r[r['mode'].eq('event')].iloc[0]
  self.assertEqual(d.true_opportunities,2);self.assertEqual(d.true_positive,1);self.assertEqual(d.recall,.5)
  self.assertEqual(d.scored_signals,3);self.assertEqual(d.unknown_signals,1);self.assertEqual(e.true_positive,2)

 def test_value_age10_and_independent_replay(self):
  signs=np.zeros(80,int);signs[0]=1;s=session(signs=signs,up=False,carry=-.1)
  p=policy(manage='value');t,r,_,_=simulate([s],p);ref=replay([s],p)
  self.assertEqual(t.exit_reason.iloc[0],'forecast_failed');self.assertEqual(t.trigger_ns.iloc[0],int(11.5*NS))
  pd.testing.assert_frame_equal(t[ref.columns],ref,check_dtype=False)

 def test_random_double_engine(self):
  rng=np.random.default_rng(SEED)
  for i in range(50):
   s=session(depth=3);s['bid']=100+np.cumsum(rng.integers(-1,2,len(s['qt'])));s['ask']=s['bid']+1
   s['entry_sign']=rng.choice([-1,0,1],len(s['pt']));s['probs']=rng.dirichlet([1,1,1],len(s['pt']))
   s['carry']=rng.normal(0,1,(len(s['pt']),2))
   p=policy(horizon=10,take=400,stop=500,manage=['price','reverse','value'][i%3],daily_limit=5,spacing=2)
   t,r,_,_=simulate([s],p,cap=3);ref=replay([s],p,cap=3)
   self.assertEqual(r['unresolved_positions'],0);self.assertEqual(len(t),len(ref))
   if len(t):pd.testing.assert_frame_equal(t[ref.columns],ref,check_dtype=False)

if __name__=='__main__':unittest.main()
