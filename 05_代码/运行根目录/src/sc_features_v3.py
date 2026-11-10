"""第三版因子：从静态深度扩展到报价寿命、流动性变化和事件时间。

全部计算只使用当前或历史快照。补撤单、成交方向均是快照代理，
不能解释成交易所逐笔委托。窗口仍在异常或断流后重新开始。
"""

import numpy as np
import pandas as pd

from sc_data_research import TICK, MULTIPLIER
from sc_features_v2 import make_decisions, rolling, past, FEATURE_INFO

EXTRA_INFO = {}


def age_since_event(event, ts):
    """距离最近一次已观察事件的秒数，片段首条视为起点。"""
    event = np.asarray(event, dtype=bool).copy()
    event[0] = True
    last = np.maximum.accumulate(np.where(event, ts, ts[0]))
    return (ts-last)/1e9


def extension_factors(g):
    """在一个有效历史片段上计算扩展因子，长窗口允许使用已积累的部分历史。"""
    ts = g.ts_ns.to_numpy()
    bp = g[[f"bid_price{i}" for i in range(1, 6)]].to_numpy(float)
    ap = g[[f"ask_price{i}" for i in range(1, 6)]].to_numpy(float)
    bv = g[[f"bid_volume{i}" for i in range(1, 6)]].to_numpy(float)
    av = g[[f"ask_volume{i}" for i in range(1, 6)]].to_numpy(float)
    mid = g.mid.to_numpy()
    spread = (ap[:, 0]-bp[:, 0])/TICK
    depth = bv.sum(1)+av.sum(1)
    imbalance = (bv.sum(1)-av.sum(1))/depth
    top_imb = (bv[:, 0]-av[:, 0])/(bv[:, 0]+av[:, 0])
    ret = np.r_[0., np.diff(mid)/TICK]
    dv = np.r_[0., np.maximum(np.diff(g.trade_volume), 0)]
    db = np.r_[0., np.diff(g.trade_balance)]
    doi = np.r_[0., np.diff(g.open_interest)]
    prevmid = np.r_[mid[0], mid[:-1]]
    vwap = np.divide(db, dv*MULTIPLIER, out=prevmid.copy(), where=dv > 0)
    signed = dv*np.clip((vwap-prevmid)/TICK, -1, 1)
    frame = {}

    def add(name, value, definition, family):
        """登记值、定义与因子组，方便消融和复核。"""
        frame[name] = np.asarray(value)
        EXTRA_INFO[name] = {"因子": name, "类别": family, "定义": definition}

    # 深度的绝对值与非线性形态，帮助模型区分涨跌压力和不动概率。
    for i in range(5):
        add(f"log_depth_ratio_l{i+1}", np.log((bv[:, i]+1)/(av[:, i]+1)), f"第{i+1}档买卖挂单量加一后的对数比", "深度形态")
    add("imbalance_abs", abs(top_imb), "一档不平衡绝对值", "深度形态")
    add("imbalance_square", top_imb**2, "一档不平衡平方", "深度形态")
    add("front_back_pressure", top_imb-(bv[:, 2:].sum(1)-av[:, 2:].sum(1))/(bv[:, 2:].sum(1)+av[:, 2:].sum(1)), "近端一档压力减后三档压力", "深度形态")
    pb, pa = bv/bv.sum(1)[:, None], av/av.sum(1)[:, None]
    add("depth_entropy_diff", -(pb*np.log(pb)).sum(1)+(pa*np.log(pa)).sum(1), "买卖侧五档深度熵之差", "深度形态")
    add("depth_entropy_mean", -.5*((pb*np.log(pb)).sum(1)+(pa*np.log(pa)).sum(1)), "两侧五档深度熵平均", "深度形态")
    add("bid_top_share", bv[:, 0]/bv.sum(1), "买一占买侧总深度比例", "深度形态")
    add("ask_top_share", av[:, 0]/av.sum(1), "卖一占卖侧总深度比例", "深度形态")
    add("book_price_pressure", ((ap*av).sum(1)/av.sum(1)+(bp*bv).sum(1)/bv.sum(1)-2*mid)/TICK, "两侧量加权挂单均价相对中间价的偏斜", "深度形态")
    for k in (2, 5):
        bnear = (bv*((bp[:, :1]-bp)/TICK <= k+1e-6)).sum(1)
        anear = (av*((ap-ap[:, :1])/TICK <= k+1e-6)).sum(1)
        add(f"price_distance_imbalance_{k}", (bnear-anear)/(bnear+anear), f"距各自一档{k}跳以内的深度不平衡", "深度形态")

    # 仅在最优价格没变时观察量的补充和消耗，减少换档造成的伪撤单。
    old_bp, old_ap = np.vstack([bp[0], bp[:-1]]), np.vstack([ap[0], ap[:-1]])
    old_bv, old_av = np.vstack([bv[0], bv[:-1]]), np.vstack([av[0], av[:-1]])
    bid_delta = (bv[:, 0]-old_bv[:, 0])*(bp[:, 0] == old_bp[:, 0])
    ask_delta = (av[:, 0]-old_av[:, 0])*(ap[:, 0] == old_ap[:, 0])
    replenish = np.maximum(bid_delta, 0)-np.maximum(ask_delta, 0)
    deplete = np.maximum(-ask_delta, 0)-np.maximum(-bid_delta, 0)
    # 在价格坐标上匹配相邻快照共有的档位；移出五档视野的挂单不算撤单。
    match_b = np.isclose(bp[:, :, None], old_bp[:, None, :], rtol=0, atol=1e-7)
    match_a = np.isclose(ap[:, :, None], old_ap[:, None, :], rtol=0, atol=1e-7)
    delta_b = ((bv-(match_b*old_bv[:, None, :]).sum(2))*match_b.any(2)).sum(1)
    delta_a = ((av-(match_a*old_av[:, None, :]).sum(2))*match_a.any(2)).sum(1)
    quote_up = ((bp[:, 0]>old_bp[:, 0]).astype(float)+(ap[:, 0]>old_ap[:, 0]))/2
    quote_down = ((bp[:, 0]<old_bp[:, 0]).astype(float)+(ap[:, 0]<old_ap[:, 0]))/2
    for sec in (1, 3, 10, 30):
        mean_depth = rolling(bv[:, 0]+av[:, 0], ts, sec, "mean")
        add(f"replenish_pressure_{sec}s", rolling(replenish, ts, sec)/mean_depth, f"{sec}秒同价位买侧补量减卖侧补量/平均一档深度", "流动性变化")
        add(f"depletion_pressure_{sec}s", rolling(deplete, ts, sec)/mean_depth, f"{sec}秒同价位卖侧减量减买侧减量/平均一档深度", "流动性变化")
        add(f"matched_book_flow_{sec}s", rolling(delta_b-delta_a, ts, sec)/rolling(depth, ts, sec, "mean"), f"{sec}秒价格对齐的共有档位净量变化/平均五档深度", "流动性变化")
        add(f"quote_direction_{sec}s", rolling(quote_up-quote_down, ts, sec)/np.maximum(rolling(quote_up+quote_down, ts, sec), 1), f"{sec}秒最优报价上调减下调比例", "流动性变化")

    # 报价寿命和成交等待时间都是当前时点能观察到的持续时间。
    add("mid_age", np.log1p(age_since_event(ret != 0, ts)), "距上次中间价变化秒数log1p", "报价寿命")
    add("bid_age", np.log1p(age_since_event(bp[:, 0] != old_bp[:, 0], ts)), "距上次买一变化秒数log1p", "报价寿命")
    add("ask_age", np.log1p(age_since_event(ap[:, 0] != old_ap[:, 0], ts)), "距上次卖一变化秒数log1p", "报价寿命")
    add("trade_age", np.log1p(age_since_event(dv > 0, ts)), "距上次新增成交秒数log1p", "报价寿命")
    add("last_interval", np.r_[0., np.diff(ts)/1e9], "当前快照与上一条间隔秒数", "报价寿命")
    sign = np.sign(ret)
    last_sign = pd.Series(np.where(sign != 0, sign, np.nan)).ffill().fillna(0).to_numpy()
    previous_sign = np.r_[0., last_sign[:-1]]
    reversal = ((sign != 0) & (previous_sign != 0) & (sign != previous_sign)).astype(float)
    add("last_move_sign", last_sign, "最近已观察的非零价格变动方向", "价格路径")
    for sec in (3, 10, 30, 60):
        n = rolling(np.ones(len(g)), ts, sec)
        nmove = rolling((ret != 0).astype(float), ts, sec)
        rv = np.sqrt(rolling(ret**2, ts, sec))
        net = rolling(ret, ts, sec)
        add(f"zero_move_fraction_{sec}s", 1-nmove/n, f"{sec}秒窗口价格不动的快照比例", "价格路径")
        add(f"reversal_fraction_{sec}s", rolling(reversal, ts, sec)/np.maximum(nmove, 1), f"{sec}秒非零价格变动中反转比例", "价格路径")
        add(f"path_efficiency_{sec}s", net/np.maximum(rolling(abs(ret), ts, sec), .5), f"{sec}秒净变动/路径绝对变动", "价格路径")
        add(f"vol_normalized_return_{sec}s", net/np.maximum(rv, .5), f"{sec}秒净变动/历史实现波动", "价格路径")
        add(f"spread_mean_{sec}s", rolling(spread, ts, sec, "mean"), f"{sec}秒平均价差", "流动性状态")
        add(f"spread_change_{sec}s", spread-rolling(spread, ts, sec, "mean"), f"当前价差减{sec}秒平均价差", "流动性状态")
        add(f"imbalance_mean_{sec}s", rolling(imbalance, ts, sec, "mean"), f"{sec}秒平均五档不平衡", "压力历史")
        add(f"imbalance_std_{sec}s", np.nan_to_num(rolling(imbalance, ts, sec, "std")), f"{sec}秒五档不平衡波动", "压力历史")
        add(f"top_pressure_mean_{sec}s", rolling(top_imb, ts, sec, "mean"), f"{sec}秒平均一档压力", "压力历史")
        add(f"turnover_per_update_{sec}s", np.log1p(rolling(dv, ts, sec)/n), f"{sec}秒每条快照平均成交量log1p", "成交冲击")
        add(f"price_impact_{sec}s", net/np.sqrt(rolling(dv, ts, sec)+1), f"{sec}秒净变动/成交量平方根", "成交冲击")
    for sec in (3, 10, 30):
        sumv = rolling(dv, ts, sec)
        sv = rolling(signed, ts, sec)/np.maximum(sumv, 1)
        add(f"flow_toxicity_proxy_{sec}s", abs(rolling(signed, ts, sec))/np.maximum(sumv, 1), f"{sec}秒方向量不平衡绝对值代理，非真实VPIN", "成交冲击")
        add(f"flow_book_agreement_{sec}s", sv*top_imb, f"{sec}秒方向成交量与一档压力是否同向", "条件交互")
        add(f"abs_oi_flow_{sec}s", abs(rolling(doi, ts, sec))/np.maximum(sumv, 1), f"{sec}秒增减仓绝对值/成交量", "成交冲击")

    # 固定事件数窗口与真实时间窗口互补，不把事件数误称为秒数。
    for events in (2, 5, 10, 20):
        index = np.maximum(np.arange(len(g))-events, 0)
        add(f"event_return_{events}", (mid-mid[index])/TICK, f"最近{events}条快照价格变动跳数", "事件时间")
        add(f"event_elapsed_{events}", (ts-ts[index])/1e9, f"最近{events}条快照跨越秒数", "事件时间")
        add(f"event_pressure_{events}", pd.Series(top_imb).rolling(events, min_periods=1).mean(), f"最近{events}条快照平均一档压力", "事件时间")

    rv10 = np.sqrt(rolling(ret**2, ts, 10))
    add("pressure_over_spread", top_imb/np.maximum(spread, 1), "一档压力/价差", "条件交互")
    add("pressure_over_volatility", top_imb/np.maximum(rv10, .5), "一档压力/10秒实现波动", "条件交互")
    add("pressure_age_interaction", top_imb*frame["mid_age"], "一档压力与价格停留时间交互", "条件交互")
    add("volatility_spread_ratio", rv10/np.maximum(spread, 1), "10秒实现波动/当前价差", "条件交互")
    add("pressure_divergence", top_imb-frame["top_pressure_mean_30s"], "当前一档压力减30秒均值", "压力历史")
    add("depth_relative_30s", depth/np.maximum(rolling(depth, ts, 30, "mean"), 1), "当前总深度/30秒平均总深度", "流动性状态")
    add("spread_is_one", (spread < 1.1).astype(float), "当前是否为一跳价差", "流动性状态")
    add("history_available_seconds", np.minimum((ts-ts[0])/1e9, 60), "60秒长窗口已积累历史秒数", "时段")
    for name in ("夜盘", "早盘一", "早盘二", "午盘"):
        add(f"session_{name}", (g.session_name == name).astype(float), f"当前是否属于{name}", "时段")
    remaining = np.maximum((g.close_ns.to_numpy()-ts)/1e9, 0)
    length = g.session_name.map({"夜盘": 19800, "早盘一": 4500, "早盘二": 3600, "午盘": 5400}).to_numpy()
    add("session_progress", np.clip(1-remaining/length, 0, 1), "按已知开收盘时间计算的时段进度", "时段")
    return pd.DataFrame(frame, index=g.index)


def make_extended_decisions(stream):
    """与第二版保持完全相同的决策时点，仅增加历史可知的因子。"""
    base, base_names = make_decisions(stream)
    active = stream[stream.session_name != "非连续竞价"]
    parts = []
    for _, g in active.groupby("session_id", sort=False):
        reset = (~g.feature_valid) | (~g.feature_valid.shift(fill_value=False))
        reset |= (g.ts_ns.diff()>5e9) | (g.trade_volume.diff()<0) | (g.trade_balance.diff()<0)
        segment = reset.cumsum()
        for _, block in g[g.feature_valid].groupby(segment[g.feature_valid], sort=False):
            if len(block)<2 or block.ts_ns.iloc[-1]-block.ts_ns.iloc[0]<30e9:
                continue
            extra = extension_factors(block)
            extra["ts_ns"] = block.ts_ns
            parts.append(extra)
    extras = pd.concat(parts).set_index("ts_ns")
    result = base.join(extras, on="ts_ns", validate="one_to_one")
    names = base_names+list(EXTRA_INFO)
    if not np.isfinite(result[names].to_numpy()).all():
        raise ValueError("扩展因子出现非有限值，禁止静默删样本改变对照覆盖。")
    return result, base_names, names
