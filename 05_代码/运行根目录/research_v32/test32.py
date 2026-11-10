"""Behavioral checks for causal features and matched short-horizon economics."""
import unittest
from types import SimpleNamespace
from common32 import *
from features32 import make_features
from labels32 import session_labels
from evaluate32 import signals


def quotes():
    t=(np.arange(0,13,.5)*1e9).astype(np.int64)
    return pd.DataFrame(dict(ts_ns=t,bid_price1=100.,ask_price1=100.1,bid_volume1=10.,ask_volume1=10.))


def metadata(times):
    return pd.DataFrame(dict(ts_ns=times,close_ns=100_000_000_000,spread=1.,
        trade_date=DATES[0],session_id='one'))


class ShortHorizonTests(unittest.TestCase):
    def test_flat_quotes_pay_fee_slippage_and_spread(self):
        q=quotes();m=metadata([0]);lab=session_labels(m,q)
        for h in HORIZONS:
            self.assertEqual(lab.loc[0,f'direction_{h}'],1)
            for side in SIDES:self.assertEqual(lab.loc[0,f'net_{h}_{side}'],-220.)
            self.assertEqual(lab.loc[0,f'exit_ns_{h}'],int((h+.5)*1e9))

    def test_correct_direction_can_still_lose_money(self):
        q=quotes();q.loc[q.ts_ns>=2_000_000_000,['bid_price1','ask_price1']]+=.1
        lab=session_labels(metadata([0]),q,[5])
        self.assertEqual(lab.loc[0,'direction_5'],2)
        self.assertEqual(lab.loc[0,'net_5_long'],-120.)

    def test_cancelled_order_has_zero_return(self):
        q=quotes();q.loc[1,'ask_price1']=100.5
        lab=session_labels(metadata([0]),q,[5])
        self.assertFalse(lab.loc[0,'filled_5'])
        self.assertEqual(lab.loc[0,'net_5_long'],0.)
        self.assertTrue(lab.loc[0,'net_valid_5'])

    def test_quote_gap_invalidates_training_label(self):
        q=quotes();q=q[~q.ts_ns.between(1_000_000_000,3_000_000_000)]
        lab=session_labels(metadata([0]),q,[5])
        self.assertFalse(lab.loc[0,'net_valid_5'])
        self.assertFalse(lab.loc[0,'direction_valid_5'])
        self.assertTrue(pd.isna(lab.loc[0,'net_5_long']))

    def test_missing_endpoint_is_not_a_zero_profit_trade(self):
        q=quotes().iloc[:8]
        lab=session_labels(metadata([0]),q,[5])
        self.assertFalse(lab.loc[0,'net_valid_5'])
        self.assertEqual(lab.loc[0,'exit_ns_5'],-1)

    def test_each_horizon_has_its_own_label(self):
        q=quotes();q.loc[q.ts_ns>7_000_000_000,['bid_price1','ask_price1']]+=.4
        lab=session_labels(metadata([0]),q)
        self.assertEqual(lab.loc[0,'direction_5'],1)
        self.assertEqual(lab.loc[0,'direction_10'],2)
        self.assertEqual(lab.loc[0,'net_5_long'],-220.)
        self.assertEqual(lab.loc[0,'net_10_long'],180.)

    def test_features_are_prefix_invariant(self):
        stream=pd.read_parquet(ROOT/'output_v14/stream.parquet').iloc[:500]
        whole,views=make_features(stream)
        prefix,_=make_features(stream.iloc[:350])
        np.testing.assert_allclose(whole.iloc[:350],prefix,atol=1e-12)
        self.assertTrue(set(views['snapshot'])<set(views['dynamic'])<set(views['cost']))

    def test_feature_history_resets_at_block(self):
        stream=pd.read_parquet(ROOT/'output_v14/stream.parquet').iloc[:100].copy()
        stream.loc[50:,'block_id']=stream.block_id.max()+1
        stream.loc[50:,'block_start']=stream.ts_ns.iloc[50]
        whole,_=make_features(stream)
        reset,_=make_features(stream.iloc[50:])
        np.testing.assert_array_equal(whole.iloc[50:],reset)

    def test_signal_generation_does_not_read_future_labels(self):
        pred=metadata([0]).assign(p_up=.7,p_down=.2,p_flat=.1,ev_long=1.,ev_short=-2.)
        recipe=dict(mode='joint',probability=.5,net_threshold_ticks=0.)
        expected=signals(pred,recipe)
        pred['net_valid_5']=False;pred['filled_5']=False;pred['direction_5']=0
        pd.testing.assert_frame_equal(expected,signals(pred,recipe))
        self.assertGreater(expected.pred_long.iloc[0],0)

    def test_anchor_selection_precedes_label_filter(self):
        meta=metadata([0,500_000_000,4_000_000_000,100_000_000_000])
        meta.loc[3,'trade_date']=DATES[2]
        lab=pd.DataFrame(dict(direction_valid_5=[False,True,True,True],
            net_valid_5=True,last_ns_5=[1_000_000_000,2_000_000_000,10_000_000_000,110_000_000_000]))
        train,_,_=split(meta,lab,PHASES[0],5)
        np.testing.assert_array_equal(train,[2])


if __name__=='__main__':unittest.main()
