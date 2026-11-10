"""每折独立拟合的因子筛选和缩放，验证日期不能参与。"""

import numpy as np
import pandas as pd

from common import TARGETS, HORIZONS
from factors import SEQUENCE_FEATURES
from sc_features_v2 import spaced_sample


def components(data):
    """把双向净收益拆成方向变化与共同成本，同时学习三个期限。"""
    y = data[TARGETS].to_numpy(float).reshape(-1, 3, 2)
    movement = (y[:, :, 0] - y[:, :, 1]) / 2
    cost = -(y[:, :, 0] + y[:, :, 1]) / 2
    return np.c_[movement, cost]


def net_predictions(values):
    """共同成本不能为负；重新合成多空净跳数，不减第二遍手续费。"""
    movement, cost = values[:, :3], np.maximum(values[:, 3:], 0)
    result = np.empty((len(values), 6), dtype=np.float64)
    result[:, 0::2], result[:, 1::2] = movement - cost, -movement - cost
    if not np.isfinite(result).all():
        raise ValueError("预测存在非有限值。")
    return result


def weights(data):
    """各训练交易日等权，不给罕见盈利样本额外权重。"""
    result = 1 / data.trade_date.map(data.trade_date.value_counts()).to_numpy(float)
    return result / result.mean()


def fitted_scale(data, features):
    """只在传入的训练行计算输入裁剪、均值和标准差，收益标签不裁尾。"""
    values = data[features].to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError("因子不完整。")
    lower, upper = np.quantile(values, [.005, .995], axis=0)
    clipped = np.clip(values, lower, upper)
    return {"features": list(features), "lower": lower, "upper": upper,
            "mean": clipped.mean(axis=0), "std": np.maximum(clipped.std(axis=0), 1e-6)}


def transform(data, scaler):
    """变换只读取显式因子名单，模型永远看不到目标和未来时间。"""
    x = data[scaler["features"]].to_numpy(float)
    x = (np.clip(x, scaler["lower"], scaler["upper"]) - scaler["mean"]) / scaler["std"]
    if not np.isfinite(x).all():
        raise ValueError("缩放后因子非有限。")
    return x.astype(np.float32)


def fit_preprocess(data, rows, features, selected=False):
    """训练内筛选最多96项：常量/精确重复剔除、分日标签关联及高相关去冗余。"""
    if any(f.startswith(("target_", "future_", "net_", "y5", "y8", "y10")) for f in features):
        raise ValueError("禁止未来字段进入因子集。")
    d = data.iloc[rows]
    unique, signatures = [], {}
    for feature in features:
        values = d[feature].to_numpy(float)
        if not np.isfinite(values).all():
            raise ValueError(f"训练因子异常：{feature}")
        if values.max() - values.min() <= 1e-10:
            continue
        # 对训练期完全相同的列去重，不读取留出日期判断重复。
        signature = pd.util.hash_array(values).tobytes()
        if signature not in signatures:
            signatures[signature] = feature
            unique.append(feature)
    if not unique:
        raise ValueError("训练期没有非恒定因子。")
    scores = {f: 0. for f in unique}
    if selected:
        sample = spaced_sample(d, seconds=13)
        per_day = []
        for _, g in sample.groupby("trade_date", sort=True):
            if len(g) < 20:
                continue
            x = g[unique].rank(pct=True).to_numpy(float)
            y = pd.DataFrame(components(g)).rank(pct=True).to_numpy(float)
            x -= x.mean(axis=0)
            y -= y.mean(axis=0)
            norms = np.linalg.norm(x, axis=0)[:, None] * np.linalg.norm(y, axis=0)[None, :]
            corr = np.divide(x.T @ y, norms, out=np.zeros((len(unique), 6)), where=norms > 1e-8)
            per_day.append(corr)
        if not per_day:
            raise ValueError("训练内相关筛选的时间样本不足。")
        correlations = np.stack(per_day)
        stable = np.maximum(abs(correlations.mean(axis=0)) - .25 * correlations.std(axis=0), 0)
        score = stable[:, :3].mean(axis=1) + .25 * stable[:, 3:].mean(axis=1)
        scores = dict(zip(unique, map(float, score), strict=True))
        ranked = sorted(unique, key=lambda f: (-scores[f], f))
        rank_values = sample[unique].rank(pct=True).to_numpy(float)
        rank_values -= rank_values.mean(axis=0)
        norm = np.linalg.norm(rank_values, axis=0)
        normalized = np.divide(rank_values, norm, out=np.zeros_like(rank_values), where=norm > 1e-8)
        correlation = normalized.T @ normalized
        positions = {f: i for i, f in enumerate(unique)}
        chosen = []
        for f in ranked:
            if all(abs(correlation[positions[f], positions[old]]) < .985 for old in chosen):
                chosen.append(f)
            if len(chosen) >= 96:
                break
        unique = chosen
    return {"current": fitted_scale(d, unique), "sequence": fitted_scale(d, SEQUENCE_FEATURES),
            "selection_scores": scores, "fit_rows": len(d), "fit_min_ns": int(d.ts_ns.min()),
            "fit_max_ns": int(d.ts_ns.max()), "fit_dates": sorted(d.trade_date.unique())}


def sequence_batch(frame, indexes, ages, rows, steps):
    """批量取历史帧，缺失填0并显式加缺失标记；不建立整份三维宽表。"""
    lookup = indexes[rows, -steps:]
    missing = lookup < 0
    result = frame[np.maximum(lookup, 0)].copy()
    result[missing] = 0
    age = ages[rows, -steps:].copy() / 16
    age[missing] = 0
    return np.concatenate([result, age[:, :, None], missing[:, :, None].astype(np.float32)], axis=2)
