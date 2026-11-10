"""Behavioral checks for full histories, target units and causal execution."""
import unittest
from common33 import *
from sequence33 import indices,numpy_window
from labels32 import session_labels
from evaluate33 import signals
from neural33 import Model
import torch


class FullHistoryTests(unittest.TestCase):
    def setUp(self):
        t=(np.arange(0,131,.5)*1e9).astype(np.int64)
        self.full=pd.DataFrame(dict(ts_ns=t,factor_start_ns=0,gap_seconds=.5,raw_index=np.arange(len(t))))
        self.x=np.arange(len(t)*438,dtype=np.float32).reshape(len(t),438)

    def test_sixty_seconds_keeps_all121_snapshots_and438_values(self):
        x,length=numpy_window(self.full,self.x,[140],60)
        self.assertEqual(length[0],121)
        np.testing.assert_array_equal(x[0,:121,:438],self.x[20:141])
        self.assertTrue((x[0,121:]==0).all())

    def test_window_prefix_invariance(self):
        for s in CAPACITY:
            a=numpy_window(self.full,self.x,[250],s)[0]
            b=numpy_window(self.full.iloc[:251],self.x[:251],[250],s)[0]
            np.testing.assert_array_equal(a,b)

    def test_incomplete_history_is_rejected(self):
        self.full.loc[200:,'factor_start_ns']=self.full.ts_ns.iloc[200]
        with self.assertRaises(AssertionError):indices(self.full,[250],60)

    def test_excess_snapshots_are_not_silently_dropped(self):
        full=pd.DataFrame(dict(ts_ns=np.arange(150)*400_000_000,factor_start_ns=0,gap_seconds=.4))
        with self.assertRaises(AssertionError):indices(full,[100],30)

    def test_padding_cannot_change_sequence_outputs(self):
        torch.manual_seed(SEED)
        x=torch.randn(2,16,441);length=torch.tensor([5,11])
        z=x.clone();z[0,5:]=999;z[1,11:]=-999
        for kind in ['gru','lstm','tcn']:
            model=Model(kind).eval()
            with torch.inference_mode():
                np.testing.assert_allclose(model(x,length),model(z,length),atol=1e-6)

    def test_eight_second_static_book_return(self):
        q=pd.DataFrame(dict(ts_ns=self.full.ts_ns,bid_price1=500.,ask_price1=500.1,bid_volume1=10.,ask_volume1=10.))
        m=pd.DataFrame(dict(ts_ns=[0],close_ns=200_000_000_000,spread=1.))
        y=session_labels(m,q,[8])
        for side in SIDES:
            self.assertEqual(y.loc[0,f'net_8_{side}'],-220.)
            notional=(500.+500.1)/2*1000
            bps=y.loc[0,f'net_8_{side}']/notional*10000
            self.assertAlmostEqual(bps/10000*notional,-220.)
        self.assertEqual(y.direction_8.iloc[0],1)
        self.assertEqual(y.exit_ns_8.iloc[0],8_500_000_000)

    def test_signal_converts_return_using_current_notional(self):
        pred=pd.DataFrame(dict(ts_ns=[0],trade_date=['2026-06-22'],session_id=['one'],
            close_ns=[200_000_000_000],spread=[1.],notional_cny=[500000.],
            p_down=[.1],p_flat=[.2],p_up=[.7],return_long_bps=[2.],return_short_bps=[-3.]))
        recipe=dict(mode='joint',probability=.6,net_threshold_cny=50.)
        s=signals(pred,recipe)
        self.assertEqual(s.pred_long.iloc[0],.5)
        pred['direction_valid_8']=False;pred['net_valid_8']=False;pred['filled_8']=False
        pd.testing.assert_frame_equal(s,signals(pred,recipe))

    def test_cost_factor_update_is_prefix_invariant(self):
        x=np.load(ROOT/'output_v15/factors.npy',mmap_mode='r')[:90]
        updated,names=cost_factors(x)
        self.assertEqual(len(names),36)
        np.testing.assert_array_equal(cost_factors(x[:40])[0],updated[:40])

    def test_internal_split_excludes_overlapping_history(self):
        train=np.arange(1000)
        meta=pd.DataFrame(dict(ts_ns=train*2_000_000_000))
        labels=pd.DataFrame(dict(last_ns_8=meta.ts_ns+8_500_000_000))
        inner,valid=inner_split(meta,labels,train)
        self.assertTrue((meta.ts_ns.iloc[inner]+120_000_000_000<meta.ts_ns.iloc[valid[0]]).all())
        self.assertTrue((labels.last_ns_8.iloc[inner]+10_000_000_000<meta.ts_ns.iloc[valid[0]]).all())

    def test_eight_seconds_direction_can_be_right_without_profit(self):
        q=pd.DataFrame(dict(ts_ns=self.full.ts_ns,bid_price1=500.,ask_price1=500.1,bid_volume1=10.,ask_volume1=10.))
        q.loc[q.ts_ns>=2_000_000_000,['bid_price1','ask_price1']]+=.1
        m=pd.DataFrame(dict(ts_ns=[0],close_ns=200_000_000_000,spread=1.))
        y=session_labels(m,q,[8])
        self.assertEqual(y.direction_8.iloc[0],2)
        self.assertEqual(y.net_8_long.iloc[0],-120.)


if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
