"""六条预设图形假设的双向对称规则，先做诊断回测，再由早期日期决定是否启用。"""

from common13 import *


RULES = {
    "build_follow": "增仓趋势延续：60秒效率至少0.25、增仓比例至少0.1、5秒同向、盘口确认",
    "unwind_follow": "减仓趋势延续：60秒效率至少0.25、减仓比例至少0.1、5秒同向、盘口确认",
    "burst_breakout": "放量突破：5秒成交速率至少前55秒两倍，突破此前60秒高低点且盘口确认",
    "exhaustion_reverse": "减仓衰竭反转：60秒趋势超过成本两倍、减仓，5秒已反向且盘口确认",
    "opening_follow": "开盘冲击延续：时段前5分钟、5秒位移超过当前成本、方向成交及盘口确认",
    "pullback_resume": "趋势回撤后恢复：180秒趋势超过成本两倍，60秒趋势相反，5秒重新顺长趋势且盘口确认",
}


def directions(d):
    """条件完全对称，不因七日总体下跌而只允许做空；当前报价变化才触发。"""
    t60, t180 = d.v13_trend_cost_60.to_numpy(), d.v13_trend_cost_180.to_numpy()
    eff, oi = d.v13_efficiency_60.to_numpy(), d.v13_oi_share_60.to_numpy()
    fast = d.v13_short_move_cost_5.to_numpy()
    pressure, flow = d.imbalance_l1.to_numpy(), d.signed_flow_5s.to_numpy()
    result = {}
    ready = d.v13_history_share_60.to_numpy()>=1
    event = d.v13_event.to_numpy(bool)
    for name in RULES:
        signal = np.zeros(len(d), np.int8)
        for sign in (1, -1):
            common = event & (sign*pressure>=.15)
            if name in ("build_follow", "unwind_follow"):
                ok = common & ready & (sign*eff>=.25) & (sign*fast>=.25) & (sign*flow>=.15)
                ok &= oi>=.1 if name=="build_follow" else oi<=-.1
            elif name=="burst_breakout":
                breakout = d.v13_above_prior_high_60.to_numpy() if sign==1 else d.v13_below_prior_low_60.to_numpy()
                ok = common & ready & (d.v13_burst_5_previous55.to_numpy()>=np.log(2)) & (breakout>0) & (sign*fast>=.5)
            elif name=="exhaustion_reverse":
                ok = common & ready & (-sign*t60>=2) & (oi<=-.1) & (sign*fast>=.5)
            elif name=="opening_follow":
                ok = common & d.v13_opening.to_numpy(bool) & (sign*fast>=1) & (sign*flow>=.15)
            else:
                ok = common & (d.v13_history_share_180.to_numpy()>=1) & (sign*t180>=2) & (sign*t60<0) & (sign*fast>=.5)
            assert not ((signal!=0)&ok).any(), "双向规则不能同时触发"
            signal[ok] = sign
        result[name] = signal
    return result


def scores(d, direction):
    """正负一仅为执行器的方向指令，绝非模型预计净收益或盈利概率。"""
    s = d[META].copy()
    s["pred_long"] = np.where(direction==1, 1., -1.)
    s["pred_short"] = np.where(direction==-1, 1., -1.)
    return s.reset_index(drop=True)
