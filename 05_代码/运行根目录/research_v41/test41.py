"""Threshold, delayed execution, trailing exits and temporal isolation checks."""
import unittest
from common41 import *
from metrics41 import decisions,recognition
from execution41 import simulate
from reference41 import replay
from strategy41 import POLICIES
from test38 import session


class Behaviors(unittest.TestCase):
    def pred(self):
        p=pd.DataFrame(dict(ts_ns=np.arange(4)*NS,trade_date='d',session_id='s',spread=[1.,1.,2.,1.],notional_cny=10000.))
        p[PROBS]=np.tile([.05,.05,.9],(4,1));p[OPROB]=np.tile([.9,.1,.95],(4,1))
        p[TARGETS]=np.tile([440.,-100.,1000.,1000.,0.,0.],(4,1))
        p[['raw_'+n for n in TARGETS]]=p[TARGETS].to_numpy()
        p.loc[1,'raw_'+TARGETS[0]]=439.99
        p.loc[3,TARGETS[0]]=439.99
        return p

    def test_all_modes_enforce_raw_and_calibrated_net_two_total_costs(self):
        for mode in ['net','directed','direction','event']:
            selected,_,_=decisions(self.pred(),mode,.5)
            np.testing.assert_array_equal(selected,[True,False,False,False])

    def test_feasible_other_side_is_not_hidden_by_infeasible_high_probability(self):
        p=self.pred();p.loc[0,TARGETS[0]]=400.;p.loc[0,TARGETS[1]]=500.;p.loc[0,'raw_'+TARGETS[1]]=500.
        selected,side,_=decisions(p,'directed',.05)
        self.assertTrue(selected[0]);self.assertEqual(side[0],1)

    def test_unknown_labels_do_not_filter_inference_signals(self):
        p=self.pred();p.loc[:,TARGETS[0]]=500.;p.loc[:,'raw_'+TARGETS[0]]=500.
        y=pd.DataFrame({BINARY[0]:[1,0,np.nan,0],BINARY[1]:[0,1,np.nan,0]})
        p.loc[2,'spread']=1.
        r=recognition(p,y,'toy','early')
        r=r[r.day.eq('all')&r.domain.eq('all_points')&r['mode'].eq('net')].iloc[0]
        self.assertEqual(r.all_signals,4);self.assertEqual(r.unknown_signals,1)
        self.assertEqual(r.true_positive,1);self.assertEqual(r.true_opportunities,2)

    def test_all_exit_policies_match_independent_engine(self):
        rng=np.random.default_rng(SEED)
        for name,p in POLICIES.items():
            for repeat in range(8):
                s=session();s['bid']=100+np.cumsum(rng.integers(-2,3,len(s['qt'])));s['ask']=s['bid']+1
                s['entry_sign']=rng.choice([-1,0,1],len(s['pt']));s['probs']=rng.dirichlet([1,1,1],len(s['pt']))
                s['carry']=rng.normal(size=(len(s['pt']),2))
                pol=dict(p,spacing=2,daily_limit=5)
                a,stats,_,_=simulate([s],pol,cap=3);b=replay([s],pol,cap=3)
                self.assertEqual(stats['unresolved_positions'],b.attrs['unresolved'])
                self.assertEqual(len(a),len(b),(name,repeat))
                if len(b):pd.testing.assert_frame_equal(a[b.columns],b,check_dtype=False)

    def test_two_cost_take_uses_decision_spread_and_exit_latency(self):
        s=session();s['entry_sign'][:]=0;s['entry_sign'][0]=1
        s['bid'][:]=100;s['ask'][:]=101;s['bid'][6:]=107;s['ask'][6:]=108
        p=dict(POLICIES['take2c10'],spacing=0,daily_limit=20)
        a,_,_,_=simulate([s],p)
        self.assertEqual(a.exit_reason.iloc[0],'take_profit')
        self.assertEqual(a.trigger_ns.iloc[0],3*NS)
        self.assertGreater(a.exit_ns.iloc[0],a.trigger_ns.iloc[0])
        self.assertEqual(a.net_cny.iloc[0],480.)

    def test_label_purge_covers_sixty_second_auxiliary_targets(self):
        m,y,_,_=load()
        self.assertTrue(y.last_ns.ge(m.ts_ns+63*NS).all())
        for phase in FOLDS:
            fit,cal,test,boundary=split(m,y,phase)
            self.assertLess(y.last_ns.iloc[fit].max()+10*NS,m.ts_ns.iloc[cal].min())
            self.assertLess(y.last_ns.iloc[cal].max()+10*NS,boundary)
            self.assertEqual(len(test),m.trade_date.isin(FOLDS[phase][1]).sum())


if __name__=='__main__':unittest.main(verbosity=2)
