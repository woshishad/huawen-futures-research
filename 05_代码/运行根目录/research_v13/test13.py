"""新增因子因果性、规则对称性和事件路由边界测试。"""

import unittest
from common13 import *
from features13 import block_factors,build
from rules13 import directions, scores
from model13 import infer,adjust


class Tests(unittest.TestCase):
    """不因为真实模型零交易就跳过因子与执行边界。"""

    def fixture(self, count=240):
        """构造每秒一条、整数最小跳报价与累计成交量。"""
        start = 1781571600000000001
        ts = start+np.arange(count,dtype=np.int64)*10**9
        mid = 500+np.arange(count)*.1
        return pd.DataFrame(dict(ts_ns=ts,trade_date=DATES[1],session_id="s",session_name="早盘一",close_ns=start+4500*10**9,
                                 mid=mid,bid_price1=mid-.05,ask_price1=mid+.05,bid_volume1=10.,ask_volume1=5.,spread_ticks=1.,
                                 trade_volume=np.arange(count)*10.,trade_balance=np.cumsum(mid*10*1000),open_interest=10000+np.arange(count)*2.,
                                 feature_valid=True))

    def test_prefix_and_future_perturbation(self):
        """未来修改不能影响当前及以前因子。"""
        g = self.fixture()
        a,_ = block_factors(g)
        prefix,_ = block_factors(g.iloc[:130])
        pd.testing.assert_frame_equal(a.iloc[:130],prefix)
        changed = g.copy()
        changed.loc[130:,"mid"] += 30
        changed.loc[130:,"open_interest"] += 1000
        b,_ = block_factors(changed)
        pd.testing.assert_frame_equal(a.iloc[:130],b.iloc[:130])

    def test_prior_extreme_excludes_current(self):
        """单调上涨当前价高于旧窗口最高价，必须得到正突破幅度。"""
        g = self.fixture()
        f,_ = block_factors(g)
        self.assertAlmostEqual(f.v13_above_prior_high_60.iloc[80],1/5.8)

    def test_real_volume_share(self):
        """持仓比例分母为实际成交手数，不能误把已有log1p因子当手数。"""
        f,_ = block_factors(self.fixture())
        self.assertAlmostEqual(f.v13_oi_share_60.iloc[120],.2)
        self.assertAlmostEqual(f.v13_burst_5_previous55.iloc[120],0.)

    def test_invalid_resets_history(self):
        """无效五档之后重新积累历史，不跨异常构造长趋势。"""
        g = self.fixture()
        g.loc[100,"feature_valid"] = False
        f,_ = build(g)
        r = f[f.ts_ns==g.ts_ns.iloc[101]].iloc[0]
        self.assertEqual(r.v13_history_share_60,0.)
        self.assertFalse(r.v13_event)

    def test_gap_resets_history(self):
        """大于5秒断流后不得沿用断流前状态。"""
        g = self.fixture()
        g.loc[100:,"ts_ns"] += 10*10**9
        f,_ = build(g)
        self.assertEqual(f.v13_history_share_60.iloc[100],0.)

    def test_event_inactive_fallback(self):
        """未激活专家时原始和校准输出都逐值保持旧基线。"""
        g = self.fixture(3).rename(columns={"spread_ticks":"spread"})
        g["v13_event"] = False
        baseline = g[META].assign(pred_long=-5.,pred_short=-6.)
        got = infer(dict(event=True),g,baseline)
        pd.testing.assert_frame_equal(got[baseline.columns],baseline)
        pd.testing.assert_frame_equal(adjust(got,None,baseline)[baseline.columns],baseline)

    def test_rule_direction_not_net_forecast(self):
        """规则方向值仅供执行器使用，不代表净收益。"""
        g = self.fixture(3).rename(columns={"spread_ticks":"spread"})
        s = scores(g,np.array([1,-1,0]))
        np.testing.assert_array_equal(s.pred_long,[1,-1,-1])
        np.testing.assert_array_equal(s.pred_short,[-1,1,-1])

    def test_long_short_symmetry(self):
        """价格方向、盘口压力和成交方向翻转后，规则方向应相反。"""
        f,_ = block_factors(self.fixture())
        f["imbalance_l1"], f["signed_flow_5s"] = .6,.7
        original = directions(f)
        flipped = f.copy()
        for name in ("v13_trend_cost_60","v13_trend_cost_180","v13_efficiency_60","v13_short_move_cost_5","imbalance_l1","signed_flow_5s"):
            flipped[name] *= -1
        flipped["v13_above_prior_high_60"],flipped["v13_below_prior_low_60"] = f.v13_below_prior_low_60,f.v13_above_prior_high_60
        for name, direction in directions(flipped).items():
            np.testing.assert_array_equal(direction,-original[name])


if __name__ == "__main__":
    unittest.main()
