"""第九版因果边界、序列网络、概率校准与执行规则回归测试。"""

import unittest
import numpy as np
import pandas as pd
import torch
from env_v9 import *
from data_v9 import factors,sequence_index,sequence_batch,labels
from model_v9 import configurations,fit,predict
from policy_v9 import calibrate,calibrated,decisions,simulate,policies
from net_v9 import Network,LeftConv,purge
from market import executable_labels,backtest


def synthetic(sign=1,move=12):
    """延迟入场后发生指定跳数变化，覆盖两个交易方向和精确整数纳秒。"""
    ts=np.arange(200,dtype=np.int64)*int(1e9)
    price=np.full(len(ts),5000)
    price[3:]+=sign*move
    q=pd.DataFrame({"ts_ns":ts,"bid_price1":price*TICK,"ask_price1":(price+1)*TICK,"bid_volume1":20.,"ask_volume1":20.})
    s=pd.DataFrame({"ts_ns":[0],"trade_date":[DATES[0]],"session_id":["s"],"close_ns":[int(200e9)],"spread":[1.],
                    "context_id":["s"],"v9_vol_cost_30":[1.],"imbalance_l1":[float(sign)]})
    for h in HS:
        for c in range(7):
            s[f"p_{h}_{c}"]=.94 if c==(6 if sign==1 else 0) else .01
        s[f"net_{h}_long"],s[f"net_{h}_short"]=(2.,-10.) if sign==1 else (-10.,2.)
    return s,{"s":q}


class CausalityTests(unittest.TestCase):
    """真实数据前缀与历史窗口均不受未来修改影响。"""
    @classmethod
    def setUpClass(cls):
        cls.source=pd.read_parquet(ROOT/"output_v8/dataset.parquet").iloc[:1800].copy()

    def test_feature_prefix(self):
        full,dictionary=factors(self.source)
        prefix,_=factors(self.source.iloc[:900])
        names=[r["因子"] for r in dictionary]
        self.assertEqual(len(names),96)
        pd.testing.assert_frame_equal(full.loc[:899,names],prefix[names])

    def test_sequence_no_future_and_gap(self):
        d=pd.DataFrame({"ts_ns":np.array([0,1,3,4,20,21],dtype=np.int64)*int(1e9),"context_id":["a","a","a","a","b","b"]})
        for window,step in ((8,1),(32,1),(64,2),(128,4)):
            ix,age=sequence_index(d,window,step)
            lags=list(range(0,window,step))[::-1]
            for j,lag in enumerate(lags):
                valid=ix[:,j]>=0
                self.assertTrue((d.ts_ns.to_numpy()[ix[valid,j]]<=d.ts_ns.to_numpy()[valid]-int(lag*1e9)).all())
                self.assertTrue((d.context_id.to_numpy()[ix[valid,j]]==d.context_id.to_numpy()[valid]).all())
            past,_=sequence_index(d.iloc[:4],window,step)
            np.testing.assert_array_equal(ix[:4],past)

    def test_networks_finite_and_small(self):
        torch.set_num_threads(2)
        for kind in ("mlp","gru","tcn","attention"):
            network=Network(kind,96).eval()
            self.assertLess(sum(p.numel() for p in network.parameters()),120000)
            with torch.inference_mode():
                p,y=network(torch.ones(3,96),torch.ones(3,32,18))
            self.assertEqual(tuple(p.shape),(3,5,7))
            self.assertEqual(tuple(y.shape),(3,5,2))
            self.assertTrue(torch.isfinite(p).all() and torch.isfinite(y).all())

    def test_convolution_causal(self):
        layer=LeftConv(4,2).eval()
        x=torch.randn(2,4,20)
        before=layer(x)
        x[:,:,10:]+=100
        torch.testing.assert_close(before[:,:,:10],layer(x)[:,:,:10])

    def test_class_boundaries(self):
        movement=np.array([-7,-3,-1,-.5,0,.5,1,3,7.])
        y=np.repeat(np.stack([movement-6,-movement-6],axis=1)[:,None,:],5,axis=1)
        np.testing.assert_array_equal(classes(y)[:,0],[0,1,2,3,3,3,4,5,6])

    def test_fixed_budget(self):
        self.assertEqual(len(configurations()),20)
        self.assertEqual(len(policies()),14)


class ExecutionTests(unittest.TestCase):
    """扩展撮合必须与旧期限完全一致，新期限和延迟止损单独验证。"""
    def test_legacy_parity(self):
        for sign in (1,-1):
            s,books=synthetic(sign)
            for h in (5,8,10):
                old=s[META].copy()
                old["pred_long"],old["pred_short"]=s[f"net_{h}_long"],s[f"net_{h}_short"]
                a,_=backtest(old,books,Fees(),h,0.)
                b,_=simulate(s,books,Fees(),h,{"mode":"net","threshold":0.})
                for col in ("direction","decision_ns","entry_ns","exit_ns","entry_price","exit_price","net_cny","path_drawdown"):
                    np.testing.assert_array_equal(a[col],b[col])

    def test_longer_labels_and_trades(self):
        for sign in (1,-1):
            s,books=synthetic(sign)
            data=labels(s,books,Fees())
            for h in (30,60):
                t,a=simulate(s,books,Fees(),h,{"mode":"net","threshold":0.})
                side="long" if sign==1 else "short"
                self.assertEqual(t.net_cny.iloc[0]/100,data[f"target_{h}_{side}"].iloc[0])
                self.assertEqual(t.net_cny.iloc[0],620.)

    def test_barrier_delayed_exit(self):
        s,books=synthetic(1)
        q=books["s"]
        q.loc[4:,"bid_price1"]-=.5
        q.loc[4:,"ask_price1"]-=.5
        t,_=simulate(s,books,Fees(),10,{"mode":"confidence","confidence":.55,"take_profit":6.,"stop_loss":10.})
        self.assertEqual(t.exit_signal_ns.iloc[0],int(3e9))
        self.assertEqual(t.exit_ns.iloc[0],int(4e9))
        self.assertEqual(t.exit_reason.iloc[0],"take_profit")
        self.assertEqual(t.net_cny.iloc[0],120.)

    def test_unknown_exit_is_not_zero_profit(self):
        s,books=synthetic()
        books["s"]=books["s"].iloc[:5]
        t,a=simulate(s,books,Fees(),60,{"mode":"net","threshold":0.})
        self.assertEqual(a["unresolved_positions"],1)
        self.assertEqual(len(t),0)
        d=labels(s,books,Fees())
        self.assertTrue(pd.isna(d.target_60_long.iloc[0]))

    def test_no_future_close_filter(self):
        s,books=synthetic()
        s.close_ns=int(50e9)
        self.assertEqual(len(decisions(s,60,{"mode":"net","threshold":0.})),0)
        self.assertEqual(len(decisions(s,5,{"mode":"net","threshold":0.})),1)

    def test_probability_and_book_filter(self):
        s,books=synthetic(-1)
        s.imbalance_l1=1.
        t,_=simulate(s,books,Fees(),5,{"mode":"confidence","confidence":.55,"book_agreement":True})
        self.assertEqual(len(t),0)
        t,_=simulate(s,books,Fees(),5,{"mode":"confidence","confidence":.55})
        self.assertEqual(t.direction.iloc[0],-1)

    def test_calibration_cannot_see_same_day(self):
        s,books=synthetic()
        with self.assertRaises(AssertionError):
            calibrated(s,5,{"last_ns":0,"temperature":1.})


if __name__=="__main__":
    unittest.main(verbosity=2)
