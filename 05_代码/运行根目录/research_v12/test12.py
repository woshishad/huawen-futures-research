"""时间权重、金额目标与无未来预测的边界测试。"""

import unittest
from models12 import *


class Tests(unittest.TestCase):
    """不以零交易替代关键数学和边界验证。"""
    def test_overlap(self):
        """两区间各有一秒独占和一秒二重叠，平均唯一性为0.75。"""
        base=1781593100000000001
        got=interval_uniqueness(base+np.array([0,1])*10**9,base+np.array([2,3])*10**9)
        np.testing.assert_allclose(got,[.75,.75])

    def test_disjoint_duplicate(self):
        """独立区间不降权，同一区间重复三次每条只有三分之一权重。"""
        np.testing.assert_allclose(interval_uniqueness([0,2],[1,3]),[1,1])
        np.testing.assert_allclose(interval_uniqueness([0,0,0],[3,3,3]),[1/3]*3)

    def test_payoff_identity(self):
        """金额份额不是胜率，数学合成必须与收益均值一致。"""
        y=np.array([2.,-1.,-1.,-1.]);q=np.maximum(y,0).sum()/abs(y).sum()
        self.assertAlmostEqual(abs(y).mean()*(2*q-1),y.mean())
        self.assertNotAlmostEqual(q,float((y>0).mean()))

    def test_tail_preserved(self):
        """原生树输入不会裁掉历史分位外有限数值。"""
        d=pd.DataFrame(dict(x=[0.,1.,2.]));pre=scaler(d,["x"])
        np.testing.assert_array_equal(transform(pd.DataFrame(dict(x=[1000.])),pre),[[1000.]])

    def test_future_calibration(self):
        """校准实际退出晚于待预测点时直接拒绝。"""
        with self.assertRaises(AssertionError):adjusted(pd.DataFrame(dict(ts_ns=[10])),dict(last_ns=1,last_exit_ns=11),"hurdle")

    def test_unknown_labels_not_trained(self):
        """未知退出不能记零训练，已知退出越界也须清除。"""
        d=pd.DataFrame(dict(ts_ns=[0,1,2],trade_date=[DATES[0]]*3,spread=1,close_ns=100*10**9))
        l=pd.DataFrame(dict(exit_long=pd.array([5,pd.NA,25*10**9],dtype="Int64"),exit_short=pd.array([5,pd.NA,5],dtype="Int64"),net_long=[1.,np.nan,1.],net_short=[-1.,-1.,-1.]))
        np.testing.assert_array_equal(training(d,l,[DATES[0]],20*10**9),[0])


if __name__=="__main__":unittest.main()
