"""第四版因子：连续时间衰减、成交量时钟、盘口成本和历史压力响应。"""

import numpy as np
import pandas as pd

from sc_data_research import TICK, MULTIPLIER
from sc_features_v2 import rolling, FEATURE_INFO
from sc_features_v3 import make_extended_decisions, EXTRA_INFO

NEW_INFO = {}


def causal_decay(values, ts, half_life):
    """按真实相邻时间递推指数均值，首条初始化，不使用固定快照频率。"""
    values = np.asarray(values, dtype=float)
    result = np.empty(len(values))
    result[0] = values[0]
    alpha = -np.expm1(-np.log(2)*np.r_[0., np.diff(ts)/1e9]/half_life)
    for i in range(1, len(values)):
        result[i] = result[i-1]+alpha[i]*(values[i]-result[i-1])
    return result


def displayed_sweep(prices, quantities, size):
    """只吃当前五档内可见数量，返回量加权价及覆盖率；不当作真实成交。"""
    previous = np.c_[np.zeros(len(quantities)), quantities.cumsum(1)[:, :-1]]
    take = np.minimum(quantities, np.maximum(size-previous, 0))
    volume = take.sum(1)
    return (prices*take).sum(1)/volume, volume/size


def volume_anchor(cumulative, amount):
    """取累计量少至少amount的最近历史索引；历史不足时仅回退片段首条。"""
    index = np.searchsorted(cumulative, cumulative-amount, side="right")-1
    enough = index>=0
    return np.maximum(index, 0), enough


def new_factors(g):
    """单个无断流片段的新增因子，任何统计只依赖当前和已观察历史。"""
    ts = g.ts_ns.to_numpy()
    bp = g[[f"bid_price{i}" for i in range(1, 6)]].to_numpy(float)
    ap = g[[f"ask_price{i}" for i in range(1, 6)]].to_numpy(float)
    bv = g[[f"bid_volume{i}" for i in range(1, 6)]].to_numpy(float)
    av = g[[f"ask_volume{i}" for i in range(1, 6)]].to_numpy(float)
    mid, volume = g.mid.to_numpy(), g.trade_volume.to_numpy(float)
    spread = (ap[:, 0]-bp[:, 0])/TICK
    top = (bv[:, 0]-av[:, 0])/(bv[:, 0]+av[:, 0])
    all_pressure = (bv.sum(1)-av.sum(1))/(bv.sum(1)+av.sum(1))
    micro = (ap[:, 0]*bv[:, 0]+bp[:, 0]*av[:, 0])/(bv[:, 0]+av[:, 0])
    ret = np.r_[0., np.diff(mid)/TICK]
    dv = np.r_[0., np.maximum(np.diff(volume), 0)]
    amount = np.r_[0., np.diff(g.trade_balance.to_numpy(float))]
    previous_mid = np.r_[mid[0], mid[:-1]]
    interval_price = np.divide(amount, dv*MULTIPLIER, out=previous_mid.copy(), where=dv>0)
    direction = np.clip((interval_price-previous_mid)/TICK, -1, 1)
    signed = direction*dv
    values = {}

    def add(name, value, definition, group):
        """保存中文定义与组合组别，后续搜索直接复用，不按结果更改分组。"""
        values[name] = np.asarray(value)
        NEW_INFO[name] = {"因子": name, "类别": group, "定义": definition}

    # 显示盘口的成本曲线刻画同一不平衡下买卖两侧实际深度差异。
    for size in (3, 5, 10, 20):
        buy, buy_coverage = displayed_sweep(ap, av, size)
        sell, sell_coverage = displayed_sweep(bp, bv, size)
        buy_cost, sell_cost = (buy-ap[:, 0])/TICK, (bp[:, 0]-sell)/TICK
        add(f"sweep_asymmetry_{size}", sell_cost-buy_cost, f"假设{size}手卖出与买入可见深度额外成本差，单位跳", "扫单曲线")
        add(f"sweep_total_cost_{size}", buy_cost+sell_cost, f"假设{size}手两侧可见深度额外成本和", "扫单曲线")
        add(f"sweep_coverage_{size}", np.minimum(buy_coverage, sell_coverage), f"假设{size}手五档数量的较低覆盖率", "扫单曲线")
        add(f"sweep_pressure_{size}", (sell_cost-buy_cost)*top, f"假设{size}手成本偏斜与一档压力交互", "扫单曲线")
    add("relative_micro_spread", (micro-mid)/np.maximum(spread*TICK, TICK), "微价格偏移/当前价差", "扫单曲线")
    add("curve_convexity_diff", np.diff(ap, n=2, axis=1).mean(1)/TICK-np.diff(-bp, n=2, axis=1).mean(1)/TICK, "卖买档位价格曲率差", "扫单曲线")

    for half in (1, 3, 10, 30):
        pressure_mean = causal_decay(top, ts, half)
        deep_mean = causal_decay(all_pressure, ts, half)
        mid_mean = causal_decay(mid, ts, half)
        micro_mean = causal_decay(micro, ts, half)
        add(f"decay_pressure_{half}s", pressure_mean, f"半衰期{half}秒的一档压力递推均值", "连续衰减")
        add(f"decay_pressure_innovation_{half}s", top-pressure_mean, f"当前压力减半衰期{half}秒历史均值", "连续衰减")
        add(f"decay_deep_innovation_{half}s", all_pressure-deep_mean, f"五档压力减半衰期{half}秒历史均值", "连续衰减")
        add(f"decay_mid_deviation_{half}s", (mid-mid_mean)/TICK, f"价格减半衰期{half}秒历史均值的跳数", "连续衰减")
        add(f"decay_micro_signal_{half}s", (micro_mean-mid)/TICK, f"半衰期{half}秒平滑微价格减当前中间价", "连续衰减")
    add("decay_pressure_fast_slow", values["decay_pressure_1s"]-values["decay_pressure_30s"], "1秒和30秒衰减压力之差", "连续衰减")
    add("decay_pressure_acceleration", values["decay_pressure_1s"]-2*values["decay_pressure_3s"]+values["decay_pressure_10s"], "快中慢衰减压力二阶差", "连续衰减")

    # 成交量时钟和墙上时间互补，累计量不足时保留覆盖率，避免伪造完整窗口。
    sum_signed = signed.cumsum()
    for size in (10, 30, 100):
        index, enough = volume_anchor(volume, size)
        observed = volume-volume[index]
        add(f"volume_clock_return_{size}", (mid-mid[index])/TICK, f"累计成交增加约{size}手以来价格变化", "成交量时钟")
        add(f"volume_clock_elapsed_{size}", np.log1p((ts-ts[index])/1e9), f"成交量时钟{size}手窗口跨度秒数log1p", "成交量时钟")
        add(f"volume_clock_pressure_change_{size}", top-top[index], f"成交量时钟{size}手窗口一档压力变化", "成交量时钟")
        add(f"volume_clock_flow_{size}", (sum_signed-sum_signed[index])/np.maximum(observed, 1), f"成交量时钟{size}手窗口方向量代理", "成交量时钟")
        add(f"volume_clock_coverage_{size}", np.minimum(observed/size, 1), f"成交量时钟{size}手窗口实际覆盖率", "成交量时钟")
    # 与价格变动方向冲突的成交量可能反映吸收，也可能只是快照聚合误差。
    stagnant = (abs(ret)<1e-8).astype(float)
    absorption = signed*stagnant
    adverse = signed*(ret*direction<0)
    active_imbalance = top*(dv>0)
    prior_pressure = np.r_[top[0], top[:-1]]
    for sec in (3, 10, 30):
        total = np.maximum(rolling(dv, ts, sec), 1)
        add(f"absorption_flow_{sec}s", rolling(absorption, ts, sec)/total, f"{sec}秒价格未动时的方向成交量/总量", "成交吸收")
        add(f"opposed_flow_{sec}s", rolling(adverse, ts, sec)/total, f"{sec}秒成交方向与当前价变冲突的方向量/总量", "成交吸收")
        add(f"trade_conditioned_pressure_{sec}s", rolling(active_imbalance, ts, sec)/np.maximum(rolling((dv>0).astype(float), ts, sec), 1), f"{sec}秒发生新增成交的快照平均压力", "成交吸收")
        add(f"volume_weighted_pressure_{sec}s", rolling(top*dv, ts, sec)/total, f"{sec}秒成交量加权盘口压力", "成交吸收")
        add(f"pressure_response_{sec}s", rolling(prior_pressure*ret, ts, sec)/np.maximum(rolling(abs(ret), ts, sec), 1), f"{sec}秒前一快照压力与随后已发生价格变化的一致性", "成交吸收")
        add(f"pressure_absorption_interaction_{sec}s", top*rolling(absorption, ts, sec)/total, f"当前压力与{sec}秒吸收方向量代理交互", "成交吸收")
    previous_top = np.r_[top[0], top[:-1]]
    pressure_flip = (np.sign(top)!=np.sign(previous_top)).astype(float)
    for sec in (3, 10, 30):
        n = rolling(np.ones(len(g)), ts, sec)
        positive = rolling((top>.25).astype(float), ts, sec)/n
        negative = rolling((top<-.25).astype(float), ts, sec)/n
        add(f"pressure_occupancy_{sec}s", positive-negative, f"{sec}秒买压超过0.25占比减卖压占比", "压力持续")
        add(f"pressure_flip_rate_{sec}s", rolling(pressure_flip, ts, sec)/n, f"{sec}秒一档压力符号改变比例", "压力持续")
        add(f"pressure_signal_to_noise_{sec}s", rolling(top, ts, sec, "mean")/np.maximum(np.nan_to_num(rolling(top, ts, sec, "std")), .1), f"{sec}秒压力均值/压力波动", "压力持续")
        add(f"depth_pressure_alignment_{sec}s", rolling(top*all_pressure, ts, sec, "mean"), f"{sec}秒近端与深档压力一致性均值", "压力持续")
        add(f"current_pressure_rank_{sec}s", pd.Series(top, index=pd.to_datetime(ts)).rolling(f"{sec}s", closed="right", min_periods=1).rank(pct=True).to_numpy(), f"当前压力在{sec}秒历史窗口的百分位", "压力持续")
    return pd.DataFrame(values, index=g.index)


def make_combination_decisions(stream):
    """保持第三版全部因子、决策覆盖和预热规则，仅增加可在线计算的特征。"""
    base, original61, original176 = make_extended_decisions(stream)
    active = stream[stream.session_name!="非连续竞价"]
    parts = []
    for _, g in active.groupby("session_id", sort=False):
        reset = (~g.feature_valid) | (~g.feature_valid.shift(fill_value=False))
        reset |= (g.ts_ns.diff()>5e9) | (g.trade_volume.diff()<0) | (g.trade_balance.diff()<0)
        segment = reset.cumsum()
        for _, block in g[g.feature_valid].groupby(segment[g.feature_valid], sort=False):
            if len(block)<2 or block.ts_ns.iloc[-1]-block.ts_ns.iloc[0]<30e9:
                continue
            extra = new_factors(block)
            extra["ts_ns"] = block.ts_ns
            parts.append(extra)
    result = base.join(pd.concat(parts).set_index("ts_ns"), on="ts_ns", validate="one_to_one")
    names = original176+list(NEW_INFO)
    if not np.isfinite(result[names].to_numpy()).all():
        raise ValueError("新增因子包含非有限值，不能通过删除决策点掩盖问题。")
    return result, original61, original176, names, {**FEATURE_INFO, **EXTRA_INFO, **NEW_INFO}
