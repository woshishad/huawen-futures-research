"""从因果报价流构造多尺度盘口、量价及持仓因子；标签单独生成。"""

import numpy as np
import pandas as pd
from sc_data_research import TICK, MULTIPLIER, FEE, OUT

FEATURE_INFO = {}


def spaced_sample(data, seconds=10):
    """按真实时间间隔抽样，避免整秒桶边缘仍可能出现标签重叠。"""
    keep = []
    for _, g in data.groupby("session_id", sort=False):
        last = None
        for index, t in zip(g.index, g.ts_ns):
            if last is None or t-last >= int(seconds*1e9):
                keep.append(index)
                last = t
    return data.loc[keep]


def past(values, ts, seconds):
    """取目标时刻之前最近观测；历史时段切分由调用者负责。"""
    idx = np.searchsorted(ts, ts - int(seconds * 1e9), side="right") - 1
    out = np.full(len(ts), np.nan)
    ok = idx >= 0
    out[ok] = np.asarray(values)[idx[ok]]
    return out


def rolling(values, ts, seconds, method="sum"):
    """右闭左开的历史时间窗口，不使用中心窗口和反向填充。"""
    obj = pd.Series(values, index=pd.to_datetime(ts)).rolling(f"{seconds}s", closed="right", min_periods=1)
    return getattr(obj, method)().to_numpy()


def session_factors(g):
    """仅从一个无断流片段构造特征，不读取任何未来列。"""
    ts = g.ts_ns.to_numpy()
    bp = g[[f"bid_price{i}" for i in range(1, 6)]].to_numpy()
    ap = g[[f"ask_price{i}" for i in range(1, 6)]].to_numpy()
    bv = g[[f"bid_volume{i}" for i in range(1, 6)]].to_numpy(float)
    av = g[[f"ask_volume{i}" for i in range(1, 6)]].to_numpy(float)
    mid = g.mid.to_numpy()
    vol = g.trade_volume.to_numpy(float)
    turnover = g.trade_balance.to_numpy()
    oi = g.open_interest.to_numpy(float)
    features = {}

    def add(name, value, description, family):
        """记录因子值及中文定义，形成可复用的因子字典。"""
        features[name] = np.asarray(value)
        FEATURE_INFO[name] = {"因子": name, "类别": family, "定义": description}

    add("spread", g.spread_ticks, "一档价差/最小跳动", "盘口")
    for k in range(5):
        add(f"imbalance_l{k+1}", (bv[:, k] - av[:, k]) / (bv[:, k] + av[:, k]), f"第{k+1}档买卖量差/量和", "盘口")
    for k in (3, 5):
        b, a = bv[:, :k].sum(1), av[:, :k].sum(1)
        add(f"imbalance_cum{k}", (b-a)/(b+a), f"前{k}档总买卖量不平衡", "盘口")
    weight = 1 / np.arange(1, 6)
    wb, wa = bv @ weight, av @ weight
    add("weighted_imbalance", (wb-wa)/(wb+wa), "以1/档位加权的买卖量不平衡", "盘口")
    micro = (ap[:, 0]*bv[:, 0]+bp[:, 0]*av[:, 0])/(bv[:, 0]+av[:, 0])
    add("micro_offset", (micro-mid)/TICK, "一档微价格相对中间价的跳数", "盘口")
    add("depth_log", np.log1p(bv.sum(1)+av.sum(1)), "五档总深度的log1p", "盘口")
    add("top_depth_log", np.log1p(bv[:, 0]+av[:, 0]), "一档总深度的log1p", "盘口")
    add("top_share", (bv[:, 0]+av[:, 0])/(bv.sum(1)+av.sum(1)), "一档深度占五档总深度", "盘口")
    add("concentration_difference", ((bv/bv.sum(1)[:, None])**2).sum(1)-((av/av.sum(1)[:, None])**2).sum(1), "买卖深度集中度平方和之差", "盘口")
    add("bid_span", (bp[:, 0]-bp[:, 4])/TICK, "买一到买五跨度", "盘口")
    add("ask_span", (ap[:, 4]-ap[:, 0])/TICK, "卖一到卖五跨度", "盘口")
    add("gap_asymmetry", ((ap[:, 1]-ap[:, 0])-(bp[:, 0]-bp[:, 1]))/TICK, "买卖一二档空隙之差", "盘口")
    add("weighted_distance_diff", ((ap-ap[:, :1])*av).sum(1)/av.sum(1)/TICK-((bp[:, :1]-bp)*bv).sum(1)/bv.sum(1)/TICK, "买卖挂单距一档的量加权距离差", "盘口")
    add("last_mid_offset", (g.last_price.to_numpy()-mid)/TICK, "最新成交价偏离当前中间价；可能陈旧", "量价")
    add("day_vwap_offset", (mid-turnover/np.maximum(vol, 1)/MULTIPLIER)/TICK, "当前价格偏离截至当前的当日累计成交均价", "量价")
    changes = np.r_[0, np.diff(mid)/TICK]
    dv = np.r_[0, np.maximum(np.diff(vol), 0)]
    db = np.r_[0, np.diff(turnover)]
    prevmid = np.r_[mid[0], mid[:-1]]
    vwap = np.divide(db, dv*MULTIPLIER, out=prevmid.copy(), where=dv>0)
    signed_volume = dv*np.clip((vwap-prevmid)/TICK, -1, 1)
    for sec in (1, 3, 5, 10, 30):
        lag = past(mid, ts, sec)
        add(f"momentum_{sec}s", (mid-lag)/TICK, f"相对至少{sec}秒前的价格变动跳数", "量价")
        v = vol-past(vol, ts, sec)
        add(f"volume_{sec}s", np.log1p(np.maximum(v, 0)), f"过去约{sec}秒成交手数log1p", "量价")
        o = oi-past(oi, ts, sec)
        add(f"oi_flow_{sec}s", o/np.maximum(v, 1), f"过去约{sec}秒增减仓/成交量", "持仓")
        add(f"signed_flow_{sec}s", rolling(signed_volume, ts, sec)/np.maximum(rolling(dv, ts, sec), 1), f"过去{sec}秒成交均价相对前中间价的方向量代理", "订单流")
    for sec in (3, 10, 30):
        add(f"realized_vol_{sec}s", np.sqrt(rolling(changes**2, ts, sec)), f"过去{sec}秒价格增量平方和开根号", "波动")
        add(f"quote_rate_{sec}s", rolling(np.ones(len(ts)), ts, sec)/sec, f"过去{sec}秒收到快照数/秒", "活跃度")
    avg30 = rolling(mid, ts, 30, "mean")
    std30 = rolling(mid, ts, 30, "std")
    add("price_z30", (mid-avg30)/np.maximum(std30, TICK), "价格相对过去30秒均值的标准化偏离", "量价")
    high = rolling(mid, ts, 30, "max")
    low = rolling(mid, ts, 30, "min")
    add("range_position30", (mid-low)/np.maximum(high-low, TICK), "当前价格在过去30秒范围内的位置", "量价")
    add("trade_activity", rolling((dv>0).astype(float), ts, 10)/np.maximum(rolling(np.ones(len(ts)), ts, 10), 1), "过去10秒有新增成交的快照比例", "活跃度")
    vol3 = vol-past(vol, ts, 3)
    vol30 = vol-past(vol, ts, 30)
    add("volume_acceleration", (vol3/3)/(vol30/30+1), "3秒成交强度相对30秒成交强度", "活跃度")
    for sec in (1, 3, 10):
        add(f"imbalance_change_{sec}s", features["imbalance_cum5"]-past(features["imbalance_cum5"], ts, sec), f"五档不平衡相对约{sec}秒前的变化", "订单流")
    # 多档 OFI 是快照价格和量变化的代理，不等价于真实逐笔新增/撤单量。
    pb, pa = np.vstack([bp[0], bp[:-1]]), np.vstack([ap[0], ap[:-1]])
    pvb, pva = np.vstack([bv[0], bv[:-1]]), np.vstack([av[0], av[:-1]])
    eb = np.where(bp>pb, bv, np.where(bp==pb, bv-pvb, -pvb))
    ea = np.where(ap<pa, av, np.where(ap==pa, av-pva, -pva))
    for levels in (1, 5):
        flow = ((eb-ea)[:, :levels] * weight[:levels]).sum(1)
        depth = ((bv+av)[:, :levels] * weight[:levels]).sum(1)/2
        for sec in (1, 3, 10):
            count = rolling(np.ones(len(ts)), ts, sec)
            denom = rolling(depth, ts, sec)/count
            add(f"ofi{levels}_{sec}s", rolling(flow, ts, sec)/np.maximum(denom, 1), f"{levels}档加权OFI在{sec}秒内之和/历史平均深度", "订单流")
    add("momentum_oi_interaction", features["momentum_3s"]*features["oi_flow_3s"], "短动量与增减仓比例的交互", "交互")
    add("imbalance_spread_interaction", features["imbalance_cum5"]*features["spread"], "深度不平衡与价差的交互", "交互")
    result = pd.DataFrame(features, index=g.index)
    warm = (ts-ts[0]) >= 30e9
    result.loc[~warm, :] = np.nan
    return result


def make_decisions(stream):
    """生成可在线复现的决策点；可用性不依赖未来标签是否存在。"""
    active = stream[stream.session_name != "非连续竞价"].copy()
    feature_parts = []
    for _, g in active.groupby("session_id", sort=False):
        reset = (~g.feature_valid) | (~g.feature_valid.shift(fill_value=False))
        reset |= (g.ts_ns.diff() > 5e9) | (g.trade_volume.diff() < 0) | (g.trade_balance.diff() < 0)
        segment = reset.cumsum()
        for _, block in g[g.feature_valid].groupby(segment[g.feature_valid], sort=False):
            if len(block) < 2 or block.ts_ns.iloc[-1]-block.ts_ns.iloc[0] < 30e9:
                continue
            feature_parts.append(session_factors(block))
    factors = pd.concat(feature_parts).sort_index()
    names = list(factors.columns)
    meta = active.loc[factors.index, ["trade_date", "session_id", "session_name", "ts_ns", "close_ns", "mid", "bid_price1", "ask_price1"]]
    result = meta.join(factors)
    result = result[np.isfinite(result[names]).all(axis=1)].copy()
    # 每秒第一条可用记录一到达就可决策；不等本秒结束才选“最后一条”。
    result = result[~pd.DataFrame({"s": result.session_id, "t": result.ts_ns//int(1e9)}).duplicated()].copy()
    result = result.sort_values("ts_ns").reset_index(drop=True)
    return result, names


def quote_lookup(stream):
    """逐时段缓存可成交一档报价；异常五档不阻止有效一档退出。"""
    return {s: g[g.top_valid].sort_values("ts_ns").reset_index(drop=True)
            for s, g in stream[stream.session_name != "非连续竞价"].groupby("session_id", sort=False)}


def add_labels(decisions, books):
    """标签表独立生成；未来不存在只标记缺失，绝不改变决策流。

    分类主标签为未来8秒中间价方向；5/10秒仅作时间尺度诊断。
    回归标签是100毫秒下单延迟及8秒定时退出下，双向扣费后的可成交收益。
    """
    d = decisions.copy()
    for col in ["y5", "y8", "y10", "move8", "net_long", "net_short"]:
        d[col] = np.nan
    for sid, g in d.groupby("session_id", sort=False):
        q = books[sid]
        qt = q.ts_ns.to_numpy()
        t = g.ts_ns.to_numpy()
        for sec in (5, 8, 10):
            ix = np.searchsorted(qt, t+int(sec*1e9))
            safe = np.minimum(ix, len(q)-1)
            good = (ix < len(q)) & (qt[safe]-(t+int(sec*1e9)) <= 2e9)
            move = (q.mid.to_numpy()[safe]-g.mid.to_numpy())/TICK
            label = np.select([move>=1-1e-6, move<=-1+1e-6], [1, -1], 0).astype(float)
            label[~good] = np.nan
            d.loc[g.index, f"y{sec}"] = label
            if sec == 8:
                d.loc[g.index, "move8"] = np.where(good, move, np.nan)
        enter = np.searchsorted(qt, t+int(.1e9))
        leave = np.searchsorted(qt, t+int(8.1e9))
        ei, li = np.minimum(enter, len(q)-1), np.minimum(leave, len(q)-1)
        good = (enter<len(q)) & (leave<len(q)) & (leave>enter)
        good &= (qt[ei]-t-int(.1e9)<=2e9) & (qt[li]-t-int(8.1e9)<=2e9)
        long = (q.bid_price1.to_numpy()[li]-q.ask_price1.to_numpy()[ei])/TICK-2*FEE/(TICK*MULTIPLIER)
        short = (q.bid_price1.to_numpy()[ei]-q.ask_price1.to_numpy()[li])/TICK-2*FEE/(TICK*MULTIPLIER)
        d.loc[g.index, "net_long"] = np.where(good, long, np.nan)
        d.loc[g.index, "net_short"] = np.where(good, short, np.nan)
    return d
