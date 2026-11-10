"""新增72项因果微观结构因子和按真实时间回看的序列索引。"""

import numpy as np
import pandas as pd

from common import TICK
from sc_inputs_v5 import context_for_decisions

SEQUENCE_FEATURES = ["spread", "imbalance_l1", "imbalance_l2", "imbalance_l3", "imbalance_l4", "imbalance_l5",
    "imbalance_cum3", "imbalance_cum5", "weighted_imbalance", "micro_offset", "depth_log", "top_depth_log",
    "top_share", "bid_span", "ask_span", "last_mid_offset", "volume_1s", "oi_flow_1s", "signed_flow_1s",
    "ofi1_1s", "ofi5_1s", "momentum_1s", "quote_rate_3s", "last_interval", "exec_bid_depth_log", "exec_ask_depth_log",
    "v7_bid_new_visible", "v7_ask_new_visible", "v7_bid_lost_visible", "v7_ask_lost_visible",
    "v7_buy_sweep_20", "v7_sell_sweep_20"]


def block_factors(g, fee_ticks):
    """只处理一个无异常、无断流的历史片段；量变不是交易所真实撤单。"""
    ts = g.ts_ns.to_numpy(np.int64)
    bp = g[[f"bid_price{i}" for i in range(1, 6)]].to_numpy(float)
    ap = g[[f"ask_price{i}" for i in range(1, 6)]].to_numpy(float)
    bv = g[[f"bid_volume{i}" for i in range(1, 6)]].to_numpy(float)
    av = g[[f"ask_volume{i}" for i in range(1, 6)]].to_numpy(float)
    depth = bv.sum(axis=1) + av.sum(axis=1)
    mid = (bp[:, 0] + ap[:, 0]) / 2
    ret = np.r_[0., np.diff(mid) / TICK]
    lag_ret = np.r_[0., ret[:-1]]
    volume = np.r_[0., np.maximum(np.diff(g.trade_volume), 0)]
    turnover = np.r_[0., np.diff(g.trade_balance)]
    doi = np.r_[0., np.diff(g.open_interest)]
    previous_mid = np.r_[mid[0], mid[:-1]]
    traded = np.divide(turnover, volume * 1000, out=previous_mid.copy(), where=volume > 0)
    signed = volume * np.clip((traded - previous_mid) / TICK, -1, 1)
    pressure = (bv[:, 0] - av[:, 0]) / (bv[:, 0] + av[:, 0])
    old_pressure = np.r_[pressure[0], pressure[:-1]]
    gap = np.r_[0., np.diff(ts) / 1e9]
    spread = (ap[:, 0] - bp[:, 0]) / TICK
    values, dictionary = {}, []

    def add(name, value, text, family):
        """保存中文含义，避免只扩列而无法解释经济意义。"""
        key = "v7_" + name
        values[key] = np.asarray(value)
        dictionary.append({"因子": key, "类别": family, "定义": text})

    for quantity in (5, 20, 50):
        for side, prices, amounts, sign in (("buy", ap, av, 1), ("sell", bp, bv, -1)):
            prior = np.cumsum(amounts, axis=1) - amounts
            taken = np.minimum(amounts, np.maximum(quantity - prior, 0))
            covered = taken.sum(axis=1)
            cost = (taken * (prices - prices[:, :1]) * sign / TICK).sum(axis=1) / np.maximum(covered, 1)
            add(f"{side}_sweep_{quantity}", cost, f"{quantity}手在可见五档内的平均扫单距离跳数，非真实成交保证", "扫单成本")
            add(f"{side}_uncovered_{quantity}", 1 - covered / quantity, f"{quantity}手订单在可见五档的深度缺口比例", "扫单成本")

    changes = {}
    for side, prices, amounts in (("bid", bp, bv), ("ask", ap, av)):
        old_p = np.vstack([prices[0], prices[:-1]])
        old_v = np.vstack([amounts[0], amounts[:-1]])
        matched = np.isclose(prices[:, :, None], old_p[:, None, :], atol=1e-7, rtol=0)
        common = matched.any(axis=2)
        delta = (amounts - (matched * old_v[:, None, :]).sum(axis=2)) * common
        changes[side + "_add"] = np.maximum(delta, 0).sum(axis=1)
        changes[side + "_remove"] = np.maximum(-delta, 0).sum(axis=1)
        add(side + "_new_visible", (amounts * ~common).sum(axis=1) / amounts.sum(axis=1),
            "当前新进入五档视野的深度比例，不等于真实新增委托", "可见深度迁移")
        add(side + "_lost_visible", (old_v * ~matched.any(axis=1)).sum(axis=1) / old_v.sum(axis=1),
            "原有档位移出当前五档视野的深度比例，不等于真实撤单", "可见深度迁移")

    raw = {"ret": ret, "lag_ret": lag_ret, "signed": signed, "oi": doi, "gap": gap, "volume": volume,
           "depth": depth, "old_pressure": old_pressure, "absret": abs(ret), "upvar": np.maximum(ret, 0) ** 2,
           "up": np.maximum(ret, 0), "down": np.maximum(-ret, 0), "badspread": (spread > 3 + 1e-6).astype(float), **changes}
    pairs = [("signed", "ret", "flow_price_corr"), ("oi", "ret", "oi_price_corr"),
             ("lag_ret", "ret", "return_autocorr"), ("old_pressure", "ret", "pressure_lead_corr"),
             ("volume", "absret", "volume_move_corr")]
    for key in ("ret", "lag_ret", "signed", "oi", "gap", "volume", "depth", "old_pressure", "absret"):
        raw[key + "2"] = raw[key] ** 2
    for x, y, name in pairs:
        raw[name] = raw[x] * raw[y]
    frame = pd.DataFrame(raw, index=pd.to_datetime(ts))
    histories = {}
    for sec in (3, 10, 30):
        rolling = frame.rolling(f"{sec}s", min_periods=1, closed="right")
        mean, sums, maxima = rolling.mean(), rolling.sum(), rolling.max()
        histories[sec] = (mean, sums)
        for key in changes:
            add(f"{key}_{sec}s", sums[key].to_numpy() / np.maximum(mean.depth.to_numpy(), 1),
                f"过去{sec}秒共有价位的{key}量/历史平均五档深度，快照代理", "补充与消耗")
        churn = sum(sums[k].to_numpy() for k in changes) / np.maximum(mean.depth.to_numpy(), 1)
        add(f"churn_{sec}s", churn, f"过去{sec}秒共有价位补充与消耗总量/平均深度", "补充与消耗")
        for x, y, name in pairs:
            numerator = mean[name] - mean[x] * mean[y]
            vx = np.maximum(mean[x + "2"] - mean[x] ** 2, 0)
            vy = np.maximum(mean[y + "2"] - mean[y] ** 2, 0)
            denominator = np.sqrt(vx * vy)
            corr = np.divide(numerator.to_numpy(), denominator.to_numpy(), out=np.zeros(len(g)), where=denominator.to_numpy() > 1e-8)
            add(f"{name}_{sec}s", np.clip(corr, -1, 1), f"过去{sec}秒{x}与{y}的历史相关系数", "历史关联")
        for key in ("gap", "volume", "depth"):
            std = np.sqrt(np.maximum(mean[key + "2"] - mean[key] ** 2, 0))
            add(f"{key}_cv_{sec}s", std.to_numpy() / np.maximum(abs(mean[key].to_numpy()), .1),
                f"过去{sec}秒{key}标准差/均值，衡量到达或流动性突变", "状态变化")
        add(f"wide_spread_share_{sec}s", mean.badspread, f"过去{sec}秒超过3跳价差的快照占比", "状态变化")
        add(f"up_variance_share_{sec}s", sums.upvar.to_numpy() / np.maximum(sums.ret2.to_numpy(), .01),
            f"过去{sec}秒上涨增量平方占全部增量平方的比例", "波动不对称")
        add(f"max_up_{sec}s", maxima.up, f"过去{sec}秒单快照最大上涨跳数", "波动不对称")
        add(f"max_down_{sec}s", maxima.down, f"过去{sec}秒单快照最大下跌跳数", "波动不对称")
    cost = spread + fee_ticks + 2
    add("thin_side_pressure", pressure / np.sqrt(np.minimum(bv[:, 0], av[:, 0]) + 1), "一档压力除以薄侧深度平方根", "条件交互")
    add("cost_pressure", pressure / cost, "一档压力/当前价差加历史费用及默认双边滑点", "条件交互")
    add("cost_vol_ratio", np.sqrt(histories[10][1].ret2.to_numpy()) / cost, "过去10秒实现波动/当前往返成本跳数", "条件交互")
    add("churn_acceleration", values["v7_churn_3s"] / (values["v7_churn_30s"] + .1), "3秒深度周转相对30秒周转", "条件交互")
    add("flow_corr_change", values["v7_flow_price_corr_3s"] - values["v7_flow_price_corr_30s"], "短长窗口量价相关差异", "条件交互")
    return pd.DataFrame(values, index=g.index), dictionary


def extend(data, stream, fees):
    """所有历史统计遇到异常、计数回退和5秒断流重置，不改变决策覆盖。"""
    active = stream[stream.session_name != "非连续竞价"].copy()
    active["context"] = context_for_decisions(active[["ts_ns"]], stream).to_numpy()
    needed = set(context_for_decisions(data, stream))
    parts, dictionary = [], None
    for context, g in active[active.feature_valid].groupby("context", sort=False):
        if context not in needed:
            continue
        fee_ticks = sum(fees.round_trip(g.trade_date.iloc[0], g.trade_date.iloc[0])) / 100
        frame, dictionary = block_factors(g, fee_ticks)
        frame["ts_ns"] = g.ts_ns.to_numpy()
        parts.append(frame)
    new = pd.concat(parts).set_index("ts_ns")
    names = [row["因子"] for row in dictionary]
    assert len(names) == len(set(names)) == 72
    aligned = new.loc[data.ts_ns, names].set_axis(data.index)
    if not np.isfinite(aligned.to_numpy()).all():
        raise ValueError("扩展因子有非有限值，不能静默删行。")
    result = pd.concat([data, aligned], axis=1)
    result["context_id"] = context_for_decisions(data, stream).to_numpy()
    return result, dictionary


def sequence_index(data, steps=16, tolerance=1.5):
    """按t-15至t秒寻找当时已经到达的最近决策，同片段匹配并记录缺失与年龄。"""
    if steps < 1 or tolerance < 0 or not data.ts_ns.is_unique:
        raise ValueError("序列参数或时间戳不合法。")
    indexes = np.full((len(data), steps), -1, dtype=np.int32)
    ages = np.zeros((len(data), steps), dtype=np.float32)
    source = data.reset_index(drop=True)
    for _, g in source.groupby("context_id", sort=False):
        rows, ts = g.index.to_numpy(), g.ts_ns.to_numpy(np.int64)
        if (np.diff(ts) <= 0).any():
            raise ValueError("同片段时间须递增。")
        for col, lag in enumerate(range(steps - 1, -1, -1)):
            pos = np.searchsorted(ts, ts - int(lag * 1e9), side="right") - 1
            safe = np.maximum(pos, 0)
            age = (ts - ts[safe]) / 1e9
            valid = (pos >= 0) & (age <= lag + tolerance)
            indexes[rows[valid], col] = rows[safe[valid]]
            ages[rows[valid], col] = age[valid]
    assert (indexes[:, -1] == np.arange(len(data))).all()
    return indexes, ages
