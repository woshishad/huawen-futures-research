"""第五版的输入结构：当前截面、历史统计单行、多个时间截面拼接。"""

import numpy as np
import pandas as pd

INPUT_LAGS = {"snapshot": (), "summary": (), "sequence_3s": (1, 3), "sequence_10s": (1, 3, 10)}
INPUT_NAMES = {"snapshot": "当前纯截面", "summary": "单行历史统计",
               "sequence_3s": "当前及1/3秒历史截面", "sequence_10s": "当前及1/3/10秒历史截面"}


def lag_name(feature, lag):
    """显式保留时间维度，不把历史截面混成一个均值。"""
    return f"lag{lag}s__{feature}"


def input_catalog(base_sets, dictionary):
    """纯截面只取当前盘口和当前最新成交偏离，排除全部历史统计。"""
    common = set(base_sets["候选144"]) & set(base_sets["基线176"])
    static = [f for f in base_sets["基线176"] if f in common and
              (dictionary[f]["类别"] in ("盘口", "深度形态") or f=="last_mid_offset")]
    catalog = {"snapshot": {"共同当前截面": static}, "summary": base_sets.copy()}
    for mode, lags in INPUT_LAGS.items():
        if not lags:
            continue
        catalog[mode] = {}
        for label, features in base_sets.items():
            columns = features+[lag_name(f, lag) for lag in lags for f in features]
            columns += [f"lag{lag}s_{suffix}" for lag in lags for suffix in ("age", "missing")]
            catalog[mode][label] = columns
    return catalog


def context_for_decisions(data, stream):
    """按既有异常/断流规则生成历史片段，只依赖当前及以前的信息。"""
    mapping = []
    active = stream[stream.session_name!="非连续竞价"]
    for sid, g in active.groupby("session_id", sort=False):
        reset = (~g.feature_valid) | (~g.feature_valid.shift(fill_value=False))
        reset |= (g.ts_ns.diff()>5e9) | (g.trade_volume.diff()<0) | (g.trade_balance.diff()<0)
        block = reset.cumsum()
        mapping.append(pd.DataFrame({"ts_ns": g.ts_ns.to_numpy(),
                                     "feature_context_id": sid+"_"+block.astype(str).to_numpy()}))
    lookup = pd.concat(mapping).set_index("ts_ns").feature_context_id
    if not lookup.index.is_unique:
        raise ValueError("报价时间不唯一，不能明确对齐历史截面。")
    context = data.ts_ns.map(lookup)
    if context.isna().any():
        raise ValueError("部分决策找不到有效历史片段。")
    return context


def temporal_inputs(data, stream, base_sets, lags=(1, 3, 10), tolerance=2.):
    """拼接过去截面，严格取t-lag之前最近记录；不跨异常段、不做未来填充。

    缺少历史截面时以0作占位，并同时提供missing标志；不删除当前决策。
    age列记录实际历史年龄。使用当前及过去记录在线可重现这些选择。
    """
    if tolerance<0 or any(lag<=0 for lag in lags):
        raise ValueError("历史时间间隔必须为正，匹配容差不能为负。")
    source = data.reset_index(drop=True).copy()
    source["feature_context_id"] = context_for_decisions(source, stream)
    features = list(dict.fromkeys(f for group in base_sets.values() for f in group))
    matrices = {lag: np.zeros((len(source), len(features)), dtype=float) for lag in lags}
    ages = {lag: np.zeros(len(source)) for lag in lags}
    missing = {lag: np.ones(len(source)) for lag in lags}
    for _, g in source.groupby("feature_context_id", sort=False):
        ts = g.ts_ns.to_numpy()
        if (np.diff(ts)<=0).any():
            raise ValueError("同一历史片段内决策时间必须严格递增。")
        values = g[features].to_numpy()
        rows = g.index.to_numpy()
        for lag in lags:
            index = np.searchsorted(ts, ts-int(lag*1e9), side="right")-1
            safe = np.maximum(index, 0)
            age = (ts-ts[safe])/1e9
            valid = (index>=0)&(age<=lag+tolerance)
            matrices[lag][rows[valid]] = values[safe[valid]]
            ages[lag][rows[valid]] = age[valid]
            missing[lag][rows[valid]] = 0.
    parts = [source]
    for lag in lags:
        block = pd.DataFrame(matrices[lag], columns=[lag_name(f, lag) for f in features])
        block[f"lag{lag}s_age"], block[f"lag{lag}s_missing"] = ages[lag], missing[lag]
        parts.append(block)
    result = pd.concat(parts, axis=1)
    if len(result)!=len(data):
        raise AssertionError("构造多时间输入不能改变决策覆盖。")
    return result
