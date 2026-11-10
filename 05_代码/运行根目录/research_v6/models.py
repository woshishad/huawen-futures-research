"""预测真实执行后的多空净跳数，所有拟合仅由用户显式训练入口触发。"""

import numpy as np
from lightgbm import LGBMRegressor, LGBMClassifier
from catboost import CatBoostRegressor
from xgboost import XGBRegressor

SPECS = [
    {"name": "LightGBM净收益7叶", "kind": "lgb", "params": {"n_estimators": 200, "num_leaves": 7, "max_depth": 3, "min_child_samples": 250, "reg_lambda": 30}},
    {"name": "LightGBM净收益15叶", "kind": "lgb", "params": {"n_estimators": 260, "num_leaves": 15, "max_depth": 4, "min_child_samples": 250, "reg_lambda": 40}},
    {"name": "CatBoost净收益4层", "kind": "cat", "params": {"iterations": 240, "depth": 4, "l2_leaf_reg": 20}},
    {"name": "XGBoost净收益3层", "kind": "xgb", "params": {"n_estimators": 200, "max_depth": 3, "min_child_weight": 100, "reg_lambda": 30}},
    {"name": "LightGBM净收益与盈利概率", "kind": "hurdle", "params": {"n_estimators": 200, "num_leaves": 7, "max_depth": 3, "min_child_samples": 250, "reg_lambda": 30}},
]


def estimator(spec, threads, classifier=False):
    """只构造模型，不拟合；树模型不做无必要标准化。"""
    if threads < 1:
        raise ValueError("线程数必须为正。")
    params = spec["params"]
    if spec["kind"] in ("lgb", "hurdle"):
        cls = LGBMClassifier if classifier else LGBMRegressor
        return cls(**params, learning_rate=.035, random_state=2026, n_jobs=threads,
                   deterministic=True, force_col_wise=True, verbosity=-1)
    if spec["kind"] == "cat":
        return CatBoostRegressor(**params, learning_rate=.04, loss_function="RMSE", random_seed=2026,
                                 thread_count=threads, verbose=False, allow_writing_files=False)
    if spec["kind"] == "xgb":
        return XGBRegressor(**params, learning_rate=.035, objective="reg:squarederror", tree_method="hist",
                            subsample=1., colsample_bytree=1., random_state=2026, n_jobs=threads)
    raise ValueError("未知模型种类。")


def fit(config, train, features, threads):
    """标签缺失仅在拟合时排除；以交易日等权，不平衡类别、不裁掉亏损尾部。"""
    if any(f.startswith(("target_", "future_", "net_", "y5", "y8", "y10")) for f in features):
        raise ValueError("未来信息不能入模。")
    h = config["horizon"]
    labels = [f"target_{h}_{side}" for side in ("long", "short")]
    d = train[train[labels].notna().all(axis=1)]
    if len(d) < 100:
        raise ValueError("可标记训练样本不足。")
    lower, upper = d[features].quantile(.005), d[features].quantile(.995)
    x = d[features].clip(lower, upper, axis=1).to_numpy(np.float32)
    counts = d.trade_date.value_counts()
    weights = 1 / d.trade_date.map(counts).to_numpy(float)
    weights /= weights.mean()
    models, classifiers, means = {}, {}, {}
    for side, label in zip(("long", "short"), labels, strict=True):
        y = d[label].to_numpy(float)
        models[side] = estimator(config["spec"], threads).fit(x, y, sample_weight=weights)
        means[side] = float(np.average(y, weights=weights))
        if config["spec"]["kind"] == "hurdle":
            binary = (y > 0).astype(int)
            classifiers[side] = (float(binary[0]) if len(np.unique(binary)) == 1 else
                                  estimator(config["spec"], threads, classifier=True).fit(x, binary, sample_weight=weights))
    return {"config": config, "features": features, "lower": lower, "upper": upper,
            "models": models, "classifiers": classifiers, "training_means": means,
            "training_dates": sorted(d.trade_date.unique()), "training_rows": len(d)}


def predict(bundle, data):
    """预测只读取显式白名单因子；不访问未来标签或评价锚点。"""
    result = data[["ts_ns", "trade_date", "session_id", "close_ns", "spread"]].copy()
    x = data[bundle["features"]].clip(bundle["lower"], bundle["upper"], axis=1).to_numpy(np.float32)
    for side in ("long", "short"):
        result[f"pred_{side}"] = bundle["models"][side].predict(x)
        if side in bundle["classifiers"]:
            model = bundle["classifiers"][side]
            result[f"profit_probability_{side}"] = model if isinstance(model, float) else model.predict_proba(x)[:, list(model.classes_).index(1)]
    return result
