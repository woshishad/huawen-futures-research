"""Long-history input, value initialization, and direction-versus-economic gates."""
from common25 import *
from model25 import Model
from run25 import signals
import unittest,torch

class Checks(unittest.TestCase):
    def test_long_history_continuity(self):
        b,_,_=context();ready=domain(b);rows=np.flatnonzero(ready)[::max(1,int(ready.sum())//10)]
        for seconds in CAPACITY:
            ix,extra,lens=sequence(b,rows,seconds)
            for row,indexes,n,ex in zip(rows,ix,lens,extra):
                expected=np.flatnonzero((b.times>=b.times[row]-seconds*10**9)&(b.times<=b.times[row]))
                np.testing.assert_array_equal(indexes[:n],expected)
                self.assertEqual(b.values[indexes[:n]].shape,(n,438))
                self.assertEqual(b.data.raw_index.iloc[row]-b.data.raw_index.iloc[indexes[0]]+1,n)
                self.assertTrue((ex[n:]==0).all())
    def test_padding_cannot_change_predictions(self):
        torch.manual_seed(1);torch.set_num_threads(2)
        for kind in ('gru','lstm'):
            model=Model(kind).eval();x=torch.randn(2,12,441);x[:,:,438]=torch.arange(11,-1,-1)/300.;x[:,:,440]=1.
            x[:,8:,440]=0.;other=x.clone();other[:,8:,:438]=10000.
            with torch.inference_mode():
                for a,b in zip(model(x,torch.tensor([8,8])),model(other,torch.tensor([8,8]))):torch.testing.assert_close(a,b)
    def test_net_head_starts_at_historical_mean(self):
        mean=np.array([-4.,-3.,-2.,-1.]);model=Model('lstm',mean,np.full(4,.2),np.array([.3,.4,.3])).eval()
        x=torch.zeros(1,10,441);x[:,:,440]=1.
        with torch.inference_mode():_,net,_=model(x,torch.tensor([10]))
        np.testing.assert_allclose(net.numpy()*10,mean[None],atol=1e-6)
    def test_right_direction_negative_net_does_not_trade(self):
        f=pd.DataFrame(dict(ts_ns=[100],session_id=['s'],trade_date=[DATES[3]],close_ns=[100*10**9],spread=[1.],
            p_down=[.1],p_flat=[.1],p_up=[.8],ev_long60=[-.1],ev_short60=[3.],profit_long60=[.9],profit_short60=[.9]))
        self.assertEqual(len(signals(f,60,0.,0.)),0)
        self.assertEqual(len(signals(f,60,0.,0.,'direction')),1)
        f.loc[0,'ev_long60']=.6
        self.assertEqual(len(signals(f,60,.5,.25)),1)
        self.assertEqual(len(signals(f,60,1.,.25)),0)
    def test_both_sides_can_enter(self):
        f=pd.DataFrame(dict(ts_ns=[100,200],session_id=['s','s'],trade_date=[DATES[3]]*2,close_ns=[100*10**9]*2,spread=[1.]*2,
            p_down=[.1,.8],p_flat=[.1,.1],p_up=[.8,.1],ev_long60=[2.,-3.],ev_short60=[-3.,2.],profit_long60=[.9,.1],profit_short60=[.1,.9]))
        s=signals(f,60,.5,.25);self.assertEqual(len(s),2);self.assertTrue(s.pred_long.iloc[0]>0 and s.pred_short.iloc[1]>0)

if __name__=='__main__':unittest.main()
