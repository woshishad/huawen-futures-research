"""Focused behavioral checks of the newly added execution contract."""
from common38 import *
from execution38 import simulate
from data38 import expanded,window_indices
import unittest


def session(signs=None,up=None,carry=None,day='d',start=0,depth=10):
    q=np.arange(0,201,dtype=np.int64)*NS//2+start
    bid=100+np.arange(len(q))//20
    if up is False:bid=100-np.arange(len(q))//20
    p=np.arange(0,80,dtype=np.int64)*NS//2+start
    return dict(sid=f'{day}_{start}',day=day,close=start+200*NS,qt=q,bid=bid,ask=bid+1,
                bv=np.full(len(q),depth),av=np.full(len(q),depth),pt=p,spread=np.ones(len(p)),
                probs=np.tile([.1,.1,.8],(len(p),1)),entry_sign=np.ones(len(p),int) if signs is None else signs,
                carry=np.full((len(p),2),1. if carry is None else carry))


def policy(**extra):
    return dict(dict(horizon=20,take=None,stop=None,manage='price',spacing=0,daily_limit=20),**extra)


class Behavior(unittest.TestCase):
    def test_daily_budget_and_gross_cap(self):
        t,r,d,_=simulate([session(),session(start=300*NS)],policy(horizon=5),cap=3)
        self.assertEqual(r['filled_entries'],20);self.assertEqual(r['max_reserved_lots'],3)
        self.assertEqual(d.entries.max(),20);self.assertEqual(r['unresolved_positions'],0)

    def test_bid_ask_and_cost(self):
        signs=np.zeros(80,int);signs[0]=1
        t,r,_,_=simulate([session(signs=signs)],policy())
        self.assertEqual(len(t),1)
        self.assertEqual(t.net_cny.iloc[0],(t.exit_ticks.iloc[0]-t.entry_ticks.iloc[0])*100-120)
        self.assertGreater(t.entry_ns.iloc[0],t.decision_ns.iloc[0])

    def test_shared_depth_and_hedging(self):
        s=session(signs=np.tile([1,-1],40),depth=1)
        t,r,_,_=simulate([s],policy(),cap=10)
        self.assertGreater(r['hedged_quote_events'],0)
        fills=pd.concat([pd.DataFrame(dict(t=t.entry_ns,buy=t.direction.eq(1))),pd.DataFrame(dict(t=t.exit_ns,buy=t.direction.eq(-1)))])
        self.assertLessEqual(fills.groupby(['t','buy']).size().max(),1)

    def test_spacing_is_causal(self):
        t,_,_,_=simulate([session()],policy(spacing=10))
        self.assertTrue((t.decision_ns.diff().dropna()>=10*NS).all())

    def test_reverse_not_blocked_by_entry_filter(self):
        signs=np.zeros(80,int);signs[0]=1;s=session(signs=signs)
        s['probs'][10:]=[.8,.1,.1]
        t,_,_,_=simulate([s],policy(manage='reverse'))
        self.assertEqual(t.exit_reason.iloc[0],'reverse_confirm')
        self.assertEqual(t.trigger_ns.iloc[0],6*NS)

    def test_failure_uses_actual_movement_and_incremental_value(self):
        signs=np.zeros(80,int);signs[0]=1
        t,_,_,_=simulate([session(signs=signs,up=False,carry=-.1)],policy(manage='value'))
        self.assertEqual(t.exit_reason.iloc[0],'forecast_failed')
        self.assertGreaterEqual(t.trigger_ns.iloc[0]-t.entry_ns.iloc[0],9*NS)
        t,_,_,_=simulate([session(signs=signs,up=False,carry=.1)],policy(manage='value'))
        self.assertEqual(t.exit_reason.iloc[0],'deadline')

    def test_day_budget_resets(self):
        _,_,d,_=simulate([session(),session(day='e',start=300*NS)],policy(daily_limit=3))
        self.assertEqual(d.entries.tolist(),[3,3])

    def test_feature_prefix_and_sequence(self):
        full=pd.read_parquet(OUT/'full_metadata.parquet').iloc[:200].copy()
        base=np.load(v33.OUT/'full_factors.npy',mmap_mode='r')[:200]
        a,n=expanded(full,base);b,m=expanded(full.iloc[:150],base[:150])
        np.testing.assert_allclose(a[:150],b,rtol=0,atol=0);self.assertEqual(n,m)
        for sec in WINDOWS:
            ix,ex,length=window_indices(full,np.array([199]),sec)
            self.assertEqual(ix[0,length[0]-1],199)
            self.assertTrue((full.ts_ns.iloc[ix[0]].to_numpy()<=full.ts_ns.iloc[199]).all())


if __name__=='__main__':unittest.main()
