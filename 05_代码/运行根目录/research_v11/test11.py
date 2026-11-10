"""新预测分解与路径退出的边界测试，避免凭零交易跳过执行验证。"""

import unittest
from common11 import *
from execution11 import outcomes,simulate,POLICIES
from model11 import compose,apply_calibration


class Tests(unittest.TestCase):
    """合成报价覆盖多空、延迟、止盈回撤、停止开仓和成本。"""
    def fixture(self,bids,times=None):
        """构造合法整数跳报价，使用真实日期费率和高精度纳秒。"""
        origin=1781593100000000001
        qt=origin+np.asarray(times if times is not None else [0,.1,1.,1.1,8.1,9.],float).__mul__(1e9).astype(np.int64)
        q=pd.DataFrame(dict(ts_ns=qt,bid_price1=np.array(bids)*TICK,ask_price1=(np.array(bids)+1)*TICK,bid_volume1=10,ask_volume1=10))
        d=pd.DataFrame(dict(ts_ns=[origin],trade_date=[DATES[1]],session_id=["s"],close_ns=[origin+int(100e9)],spread=[1.]))
        return d,{"s":q}

    def test_net_decomposition(self):
        """高胜率仍可能亏损，取消概率不能重复扣费。"""
        s=pd.DataFrame(dict(p_fill=[.5],p_long=[.6],gain_long=[1.],loss_long=[3.],p_short=[.8],gain_short=[4.],loss_short=[1.]))
        out=compose(s)
        self.assertAlmostEqual(out.pred_long.iloc[0],-.3)
        self.assertAlmostEqual(out.pred_short.iloc[0],1.5)

    def test_fixed_long_short(self):
        """固定退出与买卖盘口方向一致。"""
        d,b=self.fixture([100,100,101,101,110,110])
        y=outcomes(d,b,POLICIES["fixed8"])
        self.assertAlmostEqual(y.net_long.iloc[0],4.2)
        self.assertAlmostEqual(y.net_short.iloc[0],-15.8)
        self.assertEqual(int(y.entry_ns.iloc[0]),int(b["s"].ts_ns.iloc[1]))

    def test_take_delay_reversal(self):
        """止盈触发价不能充当平仓成交价，延迟期间回撤可能转亏。"""
        d,b=self.fixture([100,100,108,100,100,100])
        y=outcomes(d,b,POLICIES["take2_stop10"])
        self.assertEqual(y.reason_long.iloc[0],"止盈")
        self.assertAlmostEqual(y.net_long.iloc[0],-5.8)
        self.assertEqual(int(y.exit_long.iloc[0]),int(b["s"].ts_ns.iloc[3]))

    def test_stop_and_short(self):
        """空头止盈、多头止损分别触发，不强制两侧共用退出时间。"""
        d,b=self.fixture([100,100,92,91,100,100])
        y=outcomes(d,b,POLICIES["take2_stop10"])
        self.assertEqual(y.reason_short.iloc[0],"止盈")
        self.assertEqual(y.reason_long.iloc[0],"止损")
        self.assertAlmostEqual(y.net_short.iloc[0],3.2)

    def test_unknown_exit(self):
        """已成交但无退出报价必须未知，不允许记成零标签。"""
        d,b=self.fixture([100,100],[0,.1])
        y=outcomes(d,b,POLICIES["fixed8"])
        self.assertTrue(y.filled.iloc[0]);self.assertTrue(np.isnan(y.net_long.iloc[0]))
        s=d.assign(pred_long=1.,pred_short=-1.)
        t,a=simulate(s,y)
        self.assertEqual(len(t),0);self.assertEqual(a["unresolved_positions"],1)

    def test_future_calibration_rejected(self):
        """校准标签的实际退出时间不得越过预测时刻。"""
        s=pd.DataFrame(dict(ts_ns=[100]))
        with self.assertRaises(AssertionError):
            apply_calibration(s,dict(last_ns=10,last_exit_ns=101,models={}))


if __name__=="__main__":
    unittest.main()
