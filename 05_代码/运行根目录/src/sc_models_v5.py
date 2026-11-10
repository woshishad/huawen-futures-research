"""第五版固定因子集合下的模型、参数与训练历史窗口实验。"""

import hashlib
import json
import numpy as np
from sklearn.ensemble import (HistGradientBoostingClassifier, ExtraTreesClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from xgboost import XGBClassifier

from sc_models_v3 import CLASSES, training_weights

HORIZONS = (5, 8, 10)
SPECS = [
    {"name": "LightGBM基线", "kind": "lgb", "params": {"n_estimators": 180, "max_depth": 3, "num_leaves": 7, "min_child_samples": 300, "learning_rate": .035, "reg_lambda": 20}},
    {"name": "LightGBM较深", "kind": "lgb", "params": {"n_estimators": 260, "max_depth": 4, "num_leaves": 15, "min_child_samples": 200, "learning_rate": .035, "reg_lambda": 20}},
    {"name": "LightGBM强正则", "kind": "lgb", "params": {"n_estimators": 320, "max_depth": 3, "num_leaves": 7, "min_child_samples": 400, "learning_rate": .025, "reg_lambda": 40}},
    {"name": "CatBoost四层", "kind": "cat", "params": {"iterations": 240, "depth": 4, "learning_rate": .045, "l2_leaf_reg": 15}},
    {"name": "CatBoost六层", "kind": "cat", "params": {"iterations": 320, "depth": 6, "learning_rate": .035, "l2_leaf_reg": 25}},
    {"name": "直方图七叶", "kind": "hist", "params": {"max_iter": 160, "max_leaf_nodes": 7, "max_depth": 3, "min_samples_leaf": 200, "learning_rate": .04, "l2_regularization": 10}},
    {"name": "直方图十五叶", "kind": "hist", "params": {"max_iter": 220, "max_leaf_nodes": 15, "max_depth": 4, "min_samples_leaf": 250, "learning_rate": .03, "l2_regularization": 20}},
    {"name": "逻辑回归强正则", "kind": "logistic", "params": {"C": .03}},
    {"name": "逻辑回归中正则", "kind": "logistic", "params": {"C": .3}},
    {"name": "逻辑回归弱正则", "kind": "logistic", "params": {"C": 3.}},
    {"name": "极端随机树浅层", "kind": "extra", "params": {"n_estimators": 160, "max_depth": 8, "min_samples_leaf": 150, "max_features": .6}},
    {"name": "极端随机树较深", "kind": "extra", "params": {"n_estimators": 160, "max_depth": 12, "min_samples_leaf": 80, "max_features": .6}},
    {"name": "随机森林浅层", "kind": "forest", "params": {"n_estimators": 160, "max_depth": 8, "min_samples_leaf": 150, "max_features": .6}},
    {"name": "随机森林较深", "kind": "forest", "params": {"n_estimators": 160, "max_depth": 12, "min_samples_leaf": 80, "max_features": .6}},
    {"name": "XGBoost三层", "kind": "xgb", "params": {"n_estimators": 180, "max_depth": 3, "learning_rate": .035, "min_child_weight": 50, "reg_lambda": 20}},
    {"name": "XGBoost五层", "kind": "xgb", "params": {"n_estimators": 240, "max_depth": 5, "learning_rate": .03, "min_child_weight": 80, "reg_lambda": 30}},
    {"name": "两阶段动静方向", "kind": "hierarchical", "params": {"n_estimators": 180, "max_depth": 3, "num_leaves": 7, "min_child_samples": 300, "learning_rate": .035, "reg_lambda": 20}},
]
QUICK_NAMES = {"LightGBM基线", "CatBoost四层", "直方图七叶", "逻辑回归中正则",
               "极端随机树浅层", "随机森林浅层", "XGBoost三层", "两阶段动静方向"}


def specs_for(profile):
    """快速版每类一个配置；完整版本包含预先固定的参数差异。"""
    if profile not in ("quick", "full"):
        raise ValueError("profile必须为quick或full。")
    return [s.copy() for s in SPECS if profile=="full" or s["name"] in QUICK_NAMES]


def make_config(spec, feature_set, horizon, history="expanding", input_mode="summary"):
    """用稳定哈希标识配置，便于断点续跑与预测核对。"""
    if horizon not in HORIZONS or history not in ("expanding", "last1"):
        raise ValueError("不支持的预测周期或训练历史窗口。")
    if input_mode not in ("snapshot", "summary", "sequence_3s", "sequence_10s"):
        raise ValueError("未知的单/多时间输入模式。")
    result = {"spec": spec, "feature_set": feature_set, "horizon": horizon, "history": history, "input_mode": input_mode}
    payload = json.dumps(result, sort_keys=True, ensure_ascii=False)
    return {"id": hashlib.sha256(payload.encode()).hexdigest()[:16], **result}


def restrict_training(data, dates, history, validation_date):
    """先检查时间隔离，再选扩展训练窗或最近一个完整交易日。"""
    if not dates or any(date>=validation_date for date in dates):
        raise ValueError("训练日期必须严格早于验证日期。")
    if history not in ("expanding", "last1"):
        raise ValueError("无效训练窗口。")
    used = sorted(dates)[-1:] if history=="last1" else sorted(dates)
    return data[data.trade_date.isin(used)].copy()


def lightgbm(params):
    """固定并发和随机种子，不使用内部随机验证或测试集早停。"""
    return LGBMClassifier(**params, colsample_bytree=.85, n_jobs=4, verbosity=-1,
                          random_state=2026, deterministic=True, force_col_wise=True)


def estimator_for(spec):
    """只构造模型，不调用fit；检查计划和单元测试不会触发训练。"""
    params, kind = spec["params"], spec["kind"]
    if kind in ("lgb", "hierarchical"):
        return lightgbm(params)
    if kind=="cat":
        return CatBoostClassifier(**params, loss_function="MultiClass", thread_count=4,
                                  random_seed=2026, verbose=False, allow_writing_files=False)
    if kind=="hist":
        return HistGradientBoostingClassifier(**params, early_stopping=False, random_state=2026)
    if kind=="logistic":
        return LogisticRegression(**params, max_iter=800, random_state=2026)
    if kind=="extra":
        return ExtraTreesClassifier(**params, n_jobs=4, random_state=2026)
    if kind=="forest":
        return RandomForestClassifier(**params, n_jobs=4, random_state=2026)
    if kind=="xgb":
        return XGBClassifier(**params, objective="multi:softprob", num_class=3, tree_method="hist",
                             colsample_bytree=.85, subsample=1., n_jobs=4, random_state=2026,
                             eval_metric="mlogloss")
    raise ValueError(f"未实现模型类型：{kind}")


def fit_candidate(config, train, features):
    """显式调用才训练；标签随预测周期变，因子始终只来自已冻结白名单。"""
    label = f"y{config['horizon']}"
    t = train[train[label].notna()].copy()
    if set(t[label].unique())!={-1., 0., 1.}:
        raise ValueError("训练样本必须同时包含跌、平、涨三类。")
    if any(f.startswith(("y5", "y8", "y10", "net_", "future_")) for f in features):
        raise ValueError("标签或未来列不能作为特征。")
    lower, upper = t[features].quantile(.005), t[features].quantile(.995)
    x = t[features].clip(lower, upper, axis=1)
    scaler = StandardScaler().fit(x)
    x = scaler.transform(x)
    y = t[label].to_numpy(int)
    weight_input = t[["trade_date"]].copy()
    weight_input["y8"] = y
    weight, priors = training_weights(weight_input)
    spec = config["spec"]
    if spec["kind"]=="hierarchical":
        moving = estimator_for(spec).fit(x, (y!=0).astype(int), sample_weight=weight)
        active = y!=0
        direction = estimator_for(spec).fit(x[active], (y[active]>0).astype(int), sample_weight=weight[active])
        model = [moving, direction]
    else:
        target = y+1 if spec["kind"]=="xgb" else y
        model = estimator_for(spec).fit(x, target, sample_weight=weight)
    return {"config": config, "features": features, "lower": lower, "upper": upper,
            "scaler": scaler, "model": model, "priors": priors, "train_rows": len(t),
            "training_dates": sorted(t.trade_date.unique())}


def predict_candidate(bundle, data):
    """仅读取冻结因子，输出跌、平、涨顺序的平衡训练分数。"""
    features, model = bundle["features"], bundle["model"]
    x = bundle["scaler"].transform(data[features].clip(bundle["lower"], bundle["upper"], axis=1))
    kind = bundle["config"]["spec"]["kind"]
    if kind=="hierarchical":
        moving, up = model[0].predict_proba(x)[:, 1], model[1].predict_proba(x)[:, 1]
        p = np.column_stack([moving*(1-up), 1-moving, moving*up])
    else:
        p = model.predict_proba(x)
        classes = [0, 1, 2] if kind=="xgb" else list(CLASSES)
        p = p[:, [list(model.classes_).index(c) for c in classes]]
    p = np.clip(p, 1e-9, 1)
    return p/p.sum(1, keepdims=True)
