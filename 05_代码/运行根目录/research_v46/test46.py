"""Behavior tests for causal channels and the new nested entry comparison."""
import unittest
from common46 import *
from channel46 import channel, masks
from execution46 import simulate,prepare_sessions


def fixture(prices, step=.5):
    qt=np.arange(len(prices),dtype=np.int64)*int(step*NS)
    bid=np.asarray(prices,dtype=float)*.1;ask=bid+.1
    b=pd.DataFrame(dict(ts_ns=qt,bid_price1=bid,ask_price1=ask,bid_volume1=20,ask_volume1=20))
    f=pd.DataFrame(dict(ts_ns=qt,trade_date='2026-06-23',session_id='2026-06-23_test',close_ns=200*NS,
                       notional_cny=500000.,spread=1.,event_sign=0,p_down=.1,p_flat=.1,p_up=.8,
                       p_cost_short=.7,p_cost_long=.7,return10_bps=1.,max_up10_bps=15.,max_down10_bps=15.,rv10_bps=2.))
    return f,{'2026-06-23_test':b}


class Tests(unittest.TestCase):
    def test_completed_seconds_exclude_current(self):
        qt=np.arange(70,dtype=np.int64)*NS//2;bid=np.full(70,5000);ask=bid+1
        bid[61]=5010;ask[61]=5011;c=channel(qt,bid,ask)
        self.assertFalse(c.channel_ready.iloc[59]);self.assertTrue(c.channel_ready.iloc[60])
        self.assertEqual(c.channel_high_ticks.iloc[61],5000.5);self.assertEqual(c.event_sign.iloc[61],1)
        self.assertEqual(c.channel_high_ticks.iloc[62],5010.5)

    def test_future_suffix_cannot_change_channel(self):
        qt=np.arange(160,dtype=np.int64)*NS//2;bid=np.arange(160)//20+5000;ask=bid+1
        a=channel(qt,bid,ask);bid[101:]+=10000;ask[101:]+=10000;b=channel(qt,bid,ask)
        pd.testing.assert_frame_equal(a.iloc[:101],b.iloc[:101])
        pd.testing.assert_frame_equal(a.iloc[:101],channel(qt[:101],(np.arange(160)//20+5000)[:101],(np.arange(160)//20+5001)[:101]))

    def test_gap_requires_rewarm(self):
        qt=np.r_[np.arange(40)*NS,np.arange(50,90)*NS];bid=np.full(80,5000);c=channel(qt,bid,bid+1)
        self.assertFalse(c.channel_ready.iloc[40]);self.assertFalse(c.channel_ready.iloc[69]);self.assertTrue(c.channel_ready.iloc[70])

    def test_persistent_breakout_is_single_event(self):
        qt=np.arange(80)*NS//2;bid=np.full(80,5000);bid[61:]=5002;c=channel(qt,bid,bid+1)
        self.assertEqual(c.event_sign.eq(1).sum(),1)

    def test_nested_masks_direction_is_only_g3(self):
        f,_=fixture([5000]*5);f.event_sign=1;a=masks(f,recipe('G2'))
        f['p_up']=.1;f['p_down']=.8;b=masks(f,recipe('G2'))
        np.testing.assert_array_equal(a['G1'],b['G1']);np.testing.assert_array_equal(a['G2'],b['G2'])
        self.assertTrue(a['G3'].all());self.assertFalse(b['G3'].any())
        f['max_up10_bps']=1.;self.assertFalse(masks(f,recipe('G2'))['G2'].any())

    def test_strict_magnitude_threshold(self):
        f,_=fixture([5000]*3);f.event_sign=1;f.max_up10_bps=220*1.5/50
        self.assertFalse(masks(f,recipe('G2'))['G2'].any())

    def test_ask_entry_bid_exit_and_delayed_tp_can_lose(self):
        f,b=fixture([5000,5000,5004,5000,5000,5000]);f.loc[0,'event_sign']=1
        t,s,_,_,_=simulate(prepare_sessions(f,b),recipe('G1'),trace=True)
        self.assertEqual(len(t),1);r=t.iloc[0]
        self.assertEqual(r.entry_ticks,5001);self.assertEqual(r.exit_ticks,5000)
        self.assertEqual(r.exit_reason,'take_profit');self.assertEqual(r.net_cny,-220)
        self.assertEqual(r.slippage_cny,100);self.assertEqual(r.fee_cny,20)
        self.assertGreater(r.exit_ns,r.trigger_ns)

    def test_rule_only_independent_of_predictions(self):
        f,b=fixture([5000,5000,5004,5000,5000,5000]);f.loc[0,'event_sign']=1
        a=simulate(prepare_sessions(f,b),recipe('G1'),trace=True)
        f['p_up']=.01;f['p_down']=.99;f['p_cost_long']=0;f['max_up10_bps']=0
        z=simulate(prepare_sessions(f,b),recipe('G1'),trace=True)
        self.assertEqual(a[1]['net_cny'],z[1]['net_cny'])
        pd.testing.assert_frame_equal(a[0][['decision_ns','entry_ns','exit_ns','net_cny']],z[0][['decision_ns','entry_ns','exit_ns','net_cny']])

    def test_pending_counts_in_ten_lot_cap(self):
        f,b=fixture([5000]*80+[5004]*100,step=.05);f.loc[:40,'event_sign']=1
        cfg=recipe('G1');cfg.update(spacing=0,daily_cap=15)
        t,s,d,c,o=simulate(prepare_sessions(f,b),cfg,latency=.5,trace=True)
        self.assertEqual(s['max_reserved_lots'],10);self.assertTrue((c.positions+c.pending<=10).all())
        self.assertTrue((o.lots==1).all());self.assertEqual(s['unresolved'],0)

    def test_shared_depth(self):
        f,b=fixture([5000]*10+[5004]*10,step=.1);f.loc[:6,'event_sign']=1
        b['2026-06-23_test']['ask_volume1']=1;b['2026-06-23_test']['bid_volume1']=1
        cfg=recipe('G1');cfg.update(spacing=0)
        t,s,d,c,o=simulate(prepare_sessions(f,b),cfg,latency=.5,trace=True)
        fills=o[o.kind.isin(['entry_fill','exit_fill'])]
        self.assertTrue((fills.groupby(['ts_ns','direction']).lots.sum()<=1).all())

    def test_stop_is_incremental_to_initial_cost(self):
        f,b=fixture([5000,5000,4999,4999,4999]);f.loc[0,'event_sign']=1
        cfg=recipe('G1',take=1.,adverse=.25)
        t,s,d,c,o=simulate(prepare_sessions(f,b),cfg,trace=True)
        self.assertEqual(len(t),1);self.assertEqual(t.iloc[0].stop_cny,275)
        self.assertEqual(t.iloc[0].take_cny,220);self.assertEqual(t.iloc[0].exit_reason,'stop_loss')
        self.assertGreater(t.iloc[0].trigger_ns,t.iloc[0].entry_ns)

    def test_stop_and_take_grid_changes_exit_without_changing_entry(self):
        f,b=fixture([5000,5000,5004,5004,5006,5006,5006]);f.loc[0,'event_sign']=1
        a=simulate(prepare_sessions(f,b),recipe('G1',take=.25),trace=True)[0]
        z=simulate(prepare_sessions(f,b),recipe('G1',take=1.),trace=True)[0]
        self.assertEqual(a.iloc[0].entry_ns,z.iloc[0].entry_ns)
        self.assertLess(a.iloc[0].exit_ns,z.iloc[0].exit_ns)


if __name__=='__main__':unittest.main(verbosity=2)
