"""Behavior tests for path targets, execution timing, and live gates."""
import unittest
from common43 import *
from data43 import labels_for_session
from execution43 import simulate,entry_signal,POLICIES


def session(length=80):
    qt=np.arange(length,dtype=np.int64)*NS
    p=np.tile([.05,.05,.9,.05,.9,1.,10.,1.,2.],(length,1))
    # One entry signal followed by non-entry forecasts, still directionally long.
    p[1:,4]=.05
    return dict(sid='test',day='2026-06-17',close=(length+20)*NS,qt=qt,bid=np.full(length,1000),ask=np.full(length,1001),
        bv=np.full(length,10),av=np.full(length,10),mapping=np.arange(length),pt=qt,p=p,notional=np.full(length,100050.))

R=dict(id='test',model='test',gate='classifier',direction_p=.45,cost_p=.5,policy='reverse60')

class Behavior(unittest.TestCase):
    def test_no_forced_ten_second_close(self):
        t,st,_,_=simulate([session()],R)
        self.assertEqual(len(t),1);self.assertGreater(t.holding_seconds.iloc[0],10)
        self.assertEqual(t.exit_reason.iloc[0],'safety_timeout')
        self.assertEqual(t.net_cny.iloc[0],-220)
    def test_reverse_does_not_need_entry_gate(self):
        s=session();s['p'][16:,:3]=[.9,.05,.05]
        t,_,_,_=simulate([s],R)
        self.assertEqual(t.exit_reason.iloc[0],'reverse_prediction');self.assertEqual(t.trigger_ns.iloc[0],16*NS)
        self.assertEqual(t.exit_ns.iloc[0],17*NS);self.assertGreater(t.holding_seconds.iloc[0],10)
        self.assertLess(s['p'][16,3],R['cost_p'])
    def test_exit_cannot_fill_at_trigger_quote(self):
        s=session();s['bid'][3:]=1009;s['ask'][3:]=1010
        t,_,_,_=simulate([s],R)
        self.assertEqual(t.trigger_ns.iloc[0],3*NS);self.assertEqual(t.exit_ns.iloc[0],4*NS)
        self.assertEqual(t.net_cny.iloc[0],680)
    def test_missing_depth_waits_and_remains_costed(self):
        s=session();s['p'][16:,:3]=[.9,.05,.05];s['bv'][17:20]=0
        t,_,_,_=simulate([s],R)
        self.assertEqual(t.exit_ns.iloc[0],20*NS)
        self.assertEqual(t.fee_cny.iloc[0]+t.slippage_cny.iloc[0],120)
    def test_no_future_prediction_in_earlier_trade(self):
        a=session();a['p'][16:,:3]=[.9,.05,.05]
        b={k:(v.copy() if isinstance(v,np.ndarray) else v) for k,v in a.items()};b['p'][30:,:3]=[.01,.01,.98]
        ta,*_=simulate([a],R);tb,*_=simulate([b],R)
        pd.testing.assert_frame_equal(ta,tb)
    def test_regression_gate_strict_and_selected_side(self):
        p=np.array([.05,.05,.9,.01,.01,0,33.,50.,2.]);r=dict(R,gate='regression')
        self.assertEqual(entry_signal(p,100000.,220.,r)[0],0)
        p[6]=33.01;self.assertEqual(entry_signal(p,100000.,220.,r)[0],1)
    def test_path_peak_returned_by_ten_seconds_is_positive(self):
        t=np.arange(12,dtype=np.int64)*NS;mid=np.array([1000,1001,1004,1000,996,1000,1000,1000,1000,1000,1000,1000.])+.5
        # Native quote price uses 0.1 currency units per tick.
        book=pd.DataFrame(dict(ts_ns=t,bid_price1=(mid-.5)*.1,ask_price1=(mid+.5)*.1,bid_volume1=np.ones(12),ask_volume1=np.ones(12)))
        meta=pd.DataFrame(dict(ts_ns=[0],close_ns=[20*NS]))
        y=labels_for_session(meta,book).iloc[0]
        self.assertTrue(y.valid);self.assertEqual(y.direction,1)
        self.assertEqual(y.opportunity_long,1);self.assertEqual(y.opportunity_short,1)
        self.assertEqual(y.return10_bps,0)
        self.assertGreater(y.rv10_bps,0)
    def test_ten_lot_cap_and_each_entry_one_lot(self):
        s=session();s['p'][:16,4]=.9;r=dict(R,spacing=0)
        t,st,_,curve=simulate([s],r,trace=True)
        self.assertEqual(st['max_open_lots'],10);self.assertLessEqual(st['max_reserved_lots'],10)
        self.assertEqual(len(t),10);self.assertTrue(t.lot_id.is_unique)
        self.assertTrue(t.entry_lots.eq(1).all());self.assertTrue(t.exit_lots.eq(1).all())
        self.assertTrue(t.decision_ns.is_unique);self.assertLessEqual(curve.positions.max(),10)
    def test_multiple_exits_share_displayed_depth(self):
        s=session();s['p'][:16,4]=.9;s['p'][16:,:3]=[.9,.05,.05];s['bv'][:]=2
        t,st,_,_=simulate([s],dict(R,spacing=0))
        self.assertEqual(len(t),10);self.assertLessEqual(t.groupby('exit_ns').size().max(),2)
        self.assertTrue(t.exit_reason.eq('reverse_prediction').all());self.assertGreater(st['liquidity_waits'],0)
    def test_nullable_nanosecond_timestamps_remain_exact(self):
        origin=1782281311513776301
        a=session();a['qt']+=origin;a['pt']=a['qt'];a['close']+=origin
        a['p'][16:,:3]=[.9,.05,.05]
        b=session();b['sid']='second';b['qt']+=origin+100*NS;b['pt']=b['qt'];b['close']+=origin+100*NS
        t,_,_,_=simulate([a,b],R)
        self.assertEqual(len(t),2)
        self.assertEqual(int(t.exit_prediction_ns.iloc[0]),origin+16*NS)
        self.assertTrue(pd.isna(t.exit_prediction_ns.iloc[1]))
        self.assertEqual(str(t.exit_prediction_ns.dtype),'Int64')
    def test_invalid_future_does_not_define_entry(self):
        s=session();s['p'][16:,:3]=[.9,.05,.05]
        t,st,_,_=simulate([s],R)
        self.assertEqual(st['prediction_points'],len(s['qt']))
        self.assertEqual(len(t),1)

if __name__=='__main__':unittest.main(verbosity=2)
