"""第十版公共定义：冻结因子与8秒净收益，旧版产物保持只读。"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research_v9"))
from env_v9 import DATES, META, Fees, Execution, TICK, TICK_VALUE, SEQUENCE, digest, read, dump, book_arrays
from preprocess import fitted_scale, transform, weights
from sc_features_v2 import spaced_sample
from sc_backtest_v2 import summarize
from market import backtest
from data_v9 import sequence_index, sequence_batch

OUT = ROOT / "output_v10"
QUANTILES = (.1, .5, .9)
SIDES = ("long", "short")
NEURAL = {"mlp", "tcn", "gru"}


def target(data):
    """主目标直接读取已审计8秒双向净跳数，包含取消订单的零收益。"""
    return data[[f"target_8_{side}" for side in SIDES]].to_numpy(float)


def eligible(data, execution=Execution()):
    """只使用当前价差与已知收盘边界，未来成交状态不参与决策过滤。"""
    return (data.spread <= execution.max_spread + 1e-6) & (data.close_ns - data.ts_ns > int(20e9))


def configurations():
    """预先限定11个方案，A/B用相同因子；深度网络加入相同当前因子。"""
    result = []
    for name, kind, pool, depth, leaves, reg, minimum, rounds in (
        ("lgb_pool", "lgb", "pool", 4, 15, 30., 120, 240),
        ("lgb_flexible", "lgb", "pool", 5, 31, 20., 80, 320),
        ("lgb_conservative", "lgb", "pool", 3, 7, 60., 200, 240),
        ("lgb96", "lgb", "selected", 4, 15, 30., 120, 240),
        ("cat_pool", "cat", "pool", 4, 0, 25., 0, 240),
        ("cat_deeper", "cat", "pool", 6, 0, 40., 0, 320),
        ("cat96", "cat", "selected", 4, 0, 25., 0, 240),
    ):
        result.append(dict(id=name, kind=kind, factors=pool, depth=depth, leaves=leaves,
                           regularization=reg, minimum=minimum, rounds=rounds, window=0))
    for name, kind, window in (("mlp_pool", "mlp", 0), ("tcn8", "tcn", 8),
                                ("tcn32", "tcn", 32), ("gru32", "gru", 32)):
        result.append(dict(id=name, kind=kind, factors="pool", window=window))
    return result


def training_rows(data, days):
    """已知历史标签才允许拟合，取消保留，未知退出不能伪造零收益。"""
    return np.flatnonzero((data.trade_date.isin(days) & eligible(data) &
                          np.isfinite(target(data)).all(axis=1)).to_numpy())


def preprocess(config, data, plan, suffix):
    """不重新搜索因子；精选方案复用对应历史折名单，缩放只在当前拟合行完成。"""
    names = plan["pool_features"] if config["factors"] == "pool" else plan["selected_by_fold"][suffix]
    assert not any(name.startswith(("target_", "future_")) for name in names)
    names = [name for name in names if data[name].std() > 1e-9]
    return dict(current=fitted_scale(data, names), sequence=fitted_scale(data, SEQUENCE),
                dates=sorted(data.trade_date.unique()), last_ns=int(data.ts_ns.max()), rows=len(data))


def ordered(values):
    """分位数发生交叉时作单调重排；重排不是新训练，也不保证未来覆盖率。"""
    return np.sort(np.asarray(values, float), axis=-1)


def package(data, mean, quantiles):
    """保存原始模型均值及单调化分位数，不把分位数伪装为盈利概率。"""
    mean, quantiles = np.asarray(mean, float), np.asarray(quantiles, float)
    assert mean.shape == (len(data), 2) and quantiles.shape == (len(data), 2, 3)
    assert np.isfinite(mean).all() and np.isfinite(quantiles).all()
    result = data[META + ["context_id"]].reset_index(drop=True).copy()
    result["quantile_crossed"] = (np.diff(quantiles, axis=-1) < 0).any(axis=(1, 2))
    quantiles = ordered(quantiles)
    for side, name in enumerate(SIDES):
        result[f"mean_{name}"] = mean[:, side]
        for k, q in enumerate(QUANTILES):
            result[f"q{int(q*100)}_{name}"] = quantiles[:, side, k]
    return result


def arrays(scores):
    """所有交易输入只取模型输出字段。"""
    mean = scores[[f"mean_{s}" for s in SIDES]].to_numpy(float)
    quantiles = scores[[f"q{int(q*100)}_{s}" for s in SIDES for q in QUANTILES]].to_numpy(float).reshape(-1, 2, 3)
    return mean, quantiles


def pinball(y, q):
    """平均分位数损失，收益标签不裁尾。"""
    error = np.asarray(y)[..., None] - q
    return np.maximum(np.asarray(QUANTILES)*error, (np.asarray(QUANTILES)-1)*error)
