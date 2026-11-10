"""Economic fills, confirmed factor evidence, and sequence causality."""
from common24 import *
from execution24 import resolve, factor_trigger
from execution20 import resolve as old_resolve
from types import SimpleNamespace
import unittest

class Checks(unittest.TestCase):
    def setUp(self):
        self.qt=np.arange(0,80_000_000_000,500_000_000,dtype=np.int64)
        self.arrays=(self.qt,np.full(len(self.qt),5000),np.full(len(self.qt),5001),np.ones(len(self.qt)),np.ones(len(self.qt)))
        self.row=SimpleNamespace(ts_ns=0,spread=1.,close_ns=100_000_000_000,trade_date=DATES[3])
        self.obs=pd.DataFrame(dict(ts_ns=self.qt,p_up=.2,p_down=.6,ofi1_3s=-1.,weighted_imbalance=-.2,micro_offset=-.1,momentum_3s=-1.))
    def test_confirm_and_latency(self):
        q=resolve(self.row,self.arrays,'long',POLICIES['fast60'],self.obs)
        self.assertEqual(q['trigger_ns'],3_000_000_000)
        self.assertEqual(q['exit_ns'],3_500_000_000)
        self.assertEqual(q['reason'],'方向衰减')
        self.assertEqual(q['net_cny'],-580.)
        self.assertEqual(round(q['entry_price']/TICK),5002)
        self.assertEqual(round(q['exit_price']/TICK),4999)
    def test_gap_resets_confirmation(self):
        obs=self.obs[~self.obs.ts_ns.between(1_500_000_000,4_000_000_000)]
        q=resolve(self.row,self.arrays,'long',POLICIES['fast60'],obs)
        self.assertEqual(q['trigger_ns'],6_500_000_000)
    def test_future_observations_do_not_change_exit(self):
        a=resolve(self.row,self.arrays,'long',POLICIES['fast60'],self.obs)
        obs=self.obs.copy();obs.loc[obs.ts_ns>4_000_000_000,['p_up','p_down']]=[1.,0.]
        b=resolve(self.row,self.arrays,'long',POLICIES['fast60'],obs)
        self.assertEqual(a,b)
    def test_missing_observations_price_only(self):
        a=resolve(self.row,self.arrays,'long',POLICIES['fast60'],self.obs.iloc[:0])
        self.assertEqual(a['reason'],'到期')
        self.assertEqual(a['trigger_ns'],60_000_000_000)
    def test_base_matches_frozen_engine(self):
        for sign,side in ((1,'long'),(-1,'short')):
            bid=5000+sign*np.arange(len(self.qt))//3
            arrays=(self.qt,bid,bid+1,self.arrays[3],self.arrays[4])
            a=resolve(self.row,arrays,side,POLICIES['base60'],self.obs)
            p=dict(horizon=60,take=2.,stop=10.,arm=None,back=None)
            b=old_resolve(self.row,arrays,side,p)
            for key in b:
                if key in a:self.assertEqual(a[key],b[key],key)
    def test_full_window_exact_prefix(self):
        b,_,ready=context()
        for seconds in WINDOWS:
            rows=np.flatnonzero(ready)[::max(1,int(ready.sum())//7)]
            ix,extra,lens=sequence_index(b,rows,seconds)
            for row,seq,n,ex in zip(rows,ix,lens,extra):
                expected=np.flatnonzero((b.times>=b.times[row]-seconds*10**9)&(b.times<=b.times[row]))
                np.testing.assert_array_equal(seq[:n],expected)
                self.assertEqual(b.values[seq[:n]].shape,(n,438))
                self.assertTrue((ex[:n,-1]==1).all());self.assertTrue((ex[n:]==0).all())
    def test_pooling_padding_is_ignored(self):
        import torch
        from multiscale24 import MultiScale
        torch.manual_seed(1);model=MultiScale().eval()
        x=torch.randn(1,8,441);x[:,:,438]=torch.arange(7,-1,-1)/120
        x[:,:,440]=1.;x[:,5:,440]=0.;lengths=torch.tensor([5])
        other=x.clone();other[:,5:,:438]=10000.
        with torch.inference_mode():
            for a,b in zip(model(x,lengths),model(other,lengths)):torch.testing.assert_close(a,b)
    def test_auxiliary_head_starts_at_training_mean(self):
        import torch
        from multiscale24 import MultiScale
        means=np.array([-6.,-5.,2.]);model=MultiScale(means,np.array([.3,.4,.3])).eval()
        x=torch.randn(2,8,441);x[:,:,438]=torch.arange(7,-1,-1)/120;x[:,:,440]=1.
        with torch.inference_mode():_,pred=model(x,torch.tensor([8,8]))
        np.testing.assert_allclose(pred.numpy()*5,np.tile(means,(2,1)),atol=1e-6)

if __name__=='__main__':unittest.main()
