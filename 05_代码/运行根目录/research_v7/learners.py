"""十四个小模型与四种固定组合；所有实际拟合只由用户训练入口调用。"""

import numpy as np
import pandas as pd

from common import HORIZONS, TARGETS, META, current_eligible
from preprocess import components, net_predictions, fit_preprocess, transform, weights

NEURAL = {"mlp", "gru", "tcn"}
SETS = {"base": "基线190", "pool": "扩展262", "select": "训练内精选96"}


def configurations():
    """固定预算14个基础配置，每个同时学习三个期限，不按留出表现扩大搜索。"""
    configs = []
    for kind in ("lgb", "cat", "extra"):
        for name, feature_set in SETS.items():
            configs.append({"id": f"{kind}_{name}", "kind": kind, "feature_set": feature_set, "steps": 1})
    for name in ("pool", "select"):
        configs.append({"id": f"mlp_{name}", "kind": "mlp", "feature_set": SETS[name], "steps": 1})
    for kind, steps in (("gru", 8), ("gru", 16), ("tcn", 16)):
        configs.append({"id": f"{kind}{steps}_select", "kind": kind, "feature_set": SETS["select"], "steps": steps})
    return configs


def ensembles():
    """均值、中位数和分歧折扣事先固定，没有用后三日优化混合权重。"""
    trees = ["lgb_select", "cat_select", "extra_select"]
    mixed = trees + ["mlp_select", "gru8_select", "gru16_select", "tcn16_select"]
    return [{"id": "tree_mean", "members": trees, "method": "mean"},
            {"id": "hybrid_mean", "members": mixed, "method": "mean"},
            {"id": "hybrid_median", "members": mixed, "method": "median"},
            {"id": "hybrid_cautious", "members": mixed, "method": "cautious"}]


def tree_estimator(kind, threads):
    """只构造浅树模型，不隐式拟合。"""
    if kind == "lgb":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(n_estimators=260, num_leaves=15, max_depth=4, min_child_samples=150,
                             learning_rate=.035, reg_lambda=30, n_jobs=threads, random_state=2026,
                             deterministic=True, force_col_wise=True, verbosity=-1)
    if kind == "cat":
        from catboost import CatBoostRegressor
        return CatBoostRegressor(iterations=260, depth=4, learning_rate=.04, l2_leaf_reg=20, loss_function="MultiRMSE",
                                random_seed=2026, thread_count=threads, verbose=False, allow_writing_files=False)
    if kind == "extra":
        from sklearn.ensemble import ExtraTreesRegressor
        return ExtraTreesRegressor(n_estimators=160, max_depth=12, min_samples_leaf=60, max_features=.7,
                                   n_jobs=threads, random_state=2026)
    raise ValueError("未知树模型。")


def fit(config, data, dates, prepared, indexes, ages, device, threads, epochs):
    """已知不可入场的样本不拟合；未来取消仍记零，推理与回测保持全部决策。"""
    mask = data.trade_date.isin(dates) & current_eligible(data) & data[TARGETS].notna().all(axis=1)
    rows = np.flatnonzero(mask.to_numpy())
    if len(rows) < 500:
        raise ValueError("有效训练样本不足。")
    features = prepared["features"][config["feature_set"]]
    d, w = data.iloc[rows], weights(data.iloc[rows])
    bundle = {"config": config, "training_dates": sorted(d.trade_date.unique()), "training_rows": len(rows),
              "training_last_ns": int(d.ts_ns.max()), "training_net_mean": np.average(d[TARGETS], axis=0, weights=w)}
    if config["kind"] in NEURAL:
        from neural import train_network
        bundle.update(train_network(config, data, rows, features, indexes, ages, device, threads, epochs))
    else:
        pre = fit_preprocess(data, rows, features, config["feature_set"] == "训练内精选96")
        x, y = transform(d, pre["current"]), components(d)
        bundle["preprocess"] = pre
        if config["kind"] == "lgb":
            bundle["models"] = [tree_estimator("lgb", threads).fit(x, y[:, col], sample_weight=w) for col in range(6)]
        else:
            bundle["models"] = tree_estimator(config["kind"], threads).fit(x, y, sample_weight=w)
    return bundle


def predict(bundle, data, rows, indexes, ages, device="cpu"):
    """预测6个可交易净收益，不带未来标签或评价锚点。"""
    config = bundle["config"]
    if config["kind"] in NEURAL:
        from neural import infer_network
        values = infer_network(bundle, data, rows, indexes, ages, device)
    else:
        x = transform(data.iloc[rows], bundle["preprocess"]["current"])
        models = bundle["models"]
        values = np.column_stack([m.predict(x) for m in models]) if isinstance(models, list) else models.predict(x)
    values = net_predictions(np.asarray(values))
    result = data.iloc[rows][META].copy()
    for col, target in enumerate(TARGETS):
        result[target.replace("target_", "pred_")] = values[:, col]
    return result.reset_index(drop=True)


def combine(recipe, predictions):
    """组合必须覆盖完全相同的时点，禁止缺失模型时静默退化。"""
    members = [predictions[name] for name in recipe["members"]]
    columns = [t.replace("target_", "pred_") for t in TARGETS]
    result = members[0][META].copy()
    for member in members:
        pd.testing.assert_frame_equal(member[META].reset_index(drop=True), result.reset_index(drop=True))
    stack = np.stack([m[columns].to_numpy() for m in members])
    if recipe["method"] == "mean":
        values = stack.mean(axis=0)
    elif recipe["method"] == "median":
        values = np.median(stack, axis=0)
    elif recipe["method"] == "cautious":
        values = stack.mean(axis=0) - .5 * stack.std(axis=0)
    else:
        raise ValueError("未知组合方法。")
    if not np.isfinite(values).all():
        raise ValueError("组合预测非法。")
    result[columns] = values
    return result
