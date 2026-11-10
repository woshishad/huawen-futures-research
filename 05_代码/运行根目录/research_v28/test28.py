"""Execution behavior: direction, latency, confirmation and temporal causality."""
import unittest
from types import SimpleNamespace
from dataclasses import replace
from common28 import *
from execution28 import resolve, prediction_trigger
from execution20 import resolve as price_resolve
from audit28 import scalar_one


class ExitTests(unittest.TestCase):
    def setUp(self):
        self.times=np.arange(0,131,.5)*1e9
        self.arrays=(self.times.astype(np.int64),np.full(len(self.times),1000),
                     np.full(len(self.times),1001),np.full(len(self.times),10),np.full(len(self.times),10))
        self.row=SimpleNamespace(ts_ns=0,spread=1.,close_ns=200_000_000_000,trade_date='2026-06-22')
        self.quotes=pd.DataFrame(dict(ts_ns=self.arrays[0],bid_price1=self.arrays[1]*TICK,
            ask_price1=self.arrays[2]*TICK,bid_volume1=self.arrays[3],ask_volume1=self.arrays[4]))

    def obs(self,times,up):
        up=np.array(up,float)
        return pd.DataFrame(dict(ts_ns=(np.array(times)*1e9).astype(np.int64),p_up=up,p_down=.9-up,p_flat=.1))

    def test_short_rise_and_long_fall_exit_on_next_delayed_quote(self):
        for side,up in [('short',.7),('long',.2)]:
            q=resolve(self.row,self.arrays,side,POLICIES['reverse60'],self.obs([1],[up]))
            self.assertEqual(q['trigger_ns'],1_000_000_000)
            self.assertEqual(q['exit_ns'],1_500_000_000)
            self.assertEqual(q['reason'],'预测反向')
            self.assertAlmostEqual(q['net_cny'],-580.)
            independent=scalar_one(self.row,self.quotes,self.obs([1],[up]),side,POLICIES['reverse60'])
            for field in ['entry_ns','trigger_ns','exit_ns','entry_price','exit_price','net_cny','reason']:
                self.assertEqual(q[field],independent[field])

    def test_favorable_forecast_keeps_position(self):
        for side,up in [('short',.2),('long',.7)]:
            q=resolve(self.row,self.arrays,side,POLICIES['reverse60'],self.obs([1,2],[up,up]))
            self.assertEqual(q['reason'],'到期')
            self.assertEqual(q['trigger_ns'],60_000_000_000)

    def test_two_second_confirmation_and_condition_reset(self):
        obs=self.obs([1,2,3,4,5,6],[.7,.7,.4,.7,.7,.7])
        q=resolve(self.row,self.arrays,'short',POLICIES['confirm120'],obs)
        self.assertEqual(q['confirmation_start_ns'],4_000_000_000)
        self.assertEqual(q['trigger_ns'],6_000_000_000)

    def test_prediction_gap_resets_confirmation(self):
        obs=self.obs([1,2,4,5,6],[.7]*5)
        hit=prediction_trigger(self.arrays,obs,500_000_000,20_000_000_000,'short',2.)
        self.assertEqual(hit['start_ns'],4_000_000_000)
        self.assertEqual(hit['ts_ns'],6_000_000_000)

    def test_stale_quote_cannot_trigger_exit(self):
        sparse=tuple(a[:2] for a in self.arrays)
        self.assertIsNone(prediction_trigger(sparse,self.obs([2,3],[.7,.7]),500_000_000,10_000_000_000,'short',0.))

    def test_price_stop_wins_same_timestamp(self):
        arrays=tuple(a.copy() for a in self.arrays)
        arrays[1][2:]+=10;arrays[2][2:]+=10
        q=resolve(self.row,arrays,'short',POLICIES['reverse60'],self.obs([1],[.7]))
        self.assertEqual(q['reason'],'止损')
        self.assertIsNone(q['prediction_ns'])

    def test_future_data_does_not_change_already_triggered_trade(self):
        obs=self.obs([1,2,3],[.7,.2,.2])
        q=resolve(self.row,self.arrays,'short',POLICIES['reverse60'],obs)
        later=tuple(a.copy() for a in self.arrays)
        later[1][4:]+=100;later[2][4:]+=100
        future=self.obs([1,2,3,4],[.7,.8,.8,.8])
        other=resolve(self.row,later,'short',POLICIES['reverse60'],future)
        self.assertEqual(q,other)

    def test_zero_latency_still_fills_strictly_after_trigger(self):
        q=resolve(self.row,self.arrays,'short',POLICIES['reverse60'],self.obs([1],[.7]),replace(EX,latency=0))
        self.assertEqual(q['exit_ns'],1_500_000_000)

    def test_no_reversal_reproduces_original_price_engine(self):
        for name in ['fixed60','fixed120','trail120']:
            for side in SIDES:
                expected=price_resolve(self.row,self.arrays,side,POLICIES[name])
                actual=resolve(self.row,self.arrays,side,POLICIES[name],self.obs([1],[.7]))
                self.assertEqual(expected,{k:actual[k] for k in expected})

    def test_observation_at_or_before_entry_is_not_reused(self):
        q=resolve(self.row,self.arrays,'short',POLICIES['reverse60'],self.obs([0,.5],[.7,.7]))
        self.assertEqual(q['reason'],'到期')


if __name__=='__main__':unittest.main()
