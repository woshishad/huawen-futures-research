"""第三版预测模型：因子消融、两阶段/序数分类及固定概率集成。"""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.feature_selection import f_classif
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

CLASSES = np.array([-1, 0, 1])
# 固定清单在运行前写入实验计划，禁止根据后三日表现追加参数尝试。
SPECS = [
    {"name": "二版直方图原口径", "kind": "hist", "features": "base", "legacy_filter": True, "iterations": 120},
    {"name": "61因子分类样本修正", "kind": "hist", "features": "base", "iterations": 120, "legacy_weights": True},
    {"name": "61因子LightGBM同参数", "kind": "lgb", "features": "base", "leaves": 7},
    {"name": "扩展因子直方图", "kind": "hist", "features": "all", "iterations": 180},
    {"name": "扩展因子LightGBM浅树", "kind": "lgb", "features": "all", "leaves": 7},
    {"name": "扩展因子LightGBM中树", "kind": "lgb", "features": "all", "leaves": 15},
    {"name": "扩展因子CatBoost", "kind": "cat", "features": "all"},
    {"name": "扩展因子极端随机树", "kind": "extra", "features": "all"},
    {"name": "两阶段动静与方向", "kind": "hierarchical", "features": "all"},
    {"name": "序数双边界分类", "kind": "ordinal", "features": "all"},
    {"name": "非线性样条逻辑回归", "kind": "spline", "features": "selected"},
    {"name": "近期加权LightGBM", "kind": "lgb", "features": "all", "leaves": 7, "recent": True},
    {"name": "训练筛选48因子", "kind": "lgb", "features": "selected", "leaves": 7},
    {"name": "去流动性变化消融", "kind": "lgb", "features": "no_flow", "leaves": 7},
    {"name": "去路径寿命消融", "kind": "lgb", "features": "no_path", "leaves": 7},
]
ENSEMBLE_NAME = "固定四模型概率集成"
ENSEMBLE_MEMBERS = ["扩展因子直方图", "扩展因子LightGBM浅树", "扩展因子CatBoost", "两阶段动静与方向"]


def lgb_model(leaves=7):
    """统一的小规模树参数，不使用随机内部验证集或自动调参。"""
    return LGBMClassifier(n_estimators=180, learning_rate=.035, num_leaves=leaves,
                          max_depth=4 if leaves>7 else 3, min_child_samples=300,
                          reg_lambda=20, colsample_bytree=.85, n_jobs=4, verbosity=-1,
                          random_state=2026, deterministic=True, force_col_wise=True)


def training_weights(t, recent=False, legacy=False):
    """交易日等权后平衡类别；近期衰减只依赖训练日顺序。"""
    y = t.y8.to_numpy(int)
    if legacy:
        weight = np.ones(len(t))
    else:
        counts = t.trade_date.value_counts()
        weight = 1/t.trade_date.map(counts).to_numpy(float)
    if recent:
        dates = sorted(t.trade_date.unique())
        age = t.trade_date.map({d: len(dates)-1-i for i, d in enumerate(dates)}).to_numpy()
        weight *= .65**age
    priors = np.array([weight[y==c].sum() for c in CLASSES])
    priors /= priors.sum()
    weight /= priors[np.searchsorted(CLASSES, y)]
    return weight/weight.mean(), priors


def fit_model(spec, train, base_features, features, info):
    """分类只要求方向标签完整，不再附带未来可成交标签可用性条件。"""
    valid = train.y8.notna()
    if spec.get("legacy_filter"):
        valid &= train[["net_long", "net_short"]].notna().all(axis=1)
    t = train.loc[valid]
    used = base_features.copy() if spec["features"] == "base" else features.copy()
    if spec["features"] == "no_flow":
        used = [f for f in used if info[f]["类别"] != "流动性变化"]
    if spec["features"] == "no_path":
        used = [f for f in used if info[f]["类别"] not in ("价格路径", "报价寿命", "事件时间")]
    if spec["features"] == "selected":
        # 等间隔取训练样本排序，监督筛选绝不读取验证标签。
        from sc_features_v2 import spaced_sample
        small = spaced_sample(t)
        scores, _ = f_classif(small[used], small.y8)
        rank = np.argsort(-np.nan_to_num(scores, nan=-1))[:48]
        used = [used[i] for i in rank]
    lower, upper = t[used].quantile(.005), t[used].quantile(.995)
    scaler = StandardScaler().fit(t[used].clip(lower, upper, axis=1))
    x = scaler.transform(t[used].clip(lower, upper, axis=1))
    y = t.y8.to_numpy(int)
    weight, prior = training_weights(t, spec.get("recent", False),
                                     spec.get("legacy_filter", False) or spec.get("legacy_weights", False))
    kind = spec["kind"]
    spline = None
    if kind == "hist":
        model = HistGradientBoostingClassifier(max_iter=spec["iterations"], max_leaf_nodes=7,
                    max_depth=3, min_samples_leaf=200, learning_rate=.04,
                    l2_regularization=10, early_stopping=False, random_state=42)
        model.fit(x, y, sample_weight=weight)
    elif kind == "cat":
        model = CatBoostClassifier(iterations=240, depth=4, learning_rate=.045,
                    l2_leaf_reg=15, loss_function="MultiClass", thread_count=4,
                    random_seed=2026, verbose=False, allow_writing_files=False)
        model.fit(x, y, sample_weight=weight)
    elif kind == "extra":
        model = ExtraTreesClassifier(n_estimators=180, max_depth=10, min_samples_leaf=150,
                    max_features=.6, n_jobs=4, random_state=2026).fit(x, y, sample_weight=weight)
    elif kind == "hierarchical":
        # 相同三分类样本权重下分解联合概率，避免两次独立类别平衡扭曲先验。
        movement = lgb_model().fit(x, (y!=0).astype(int), sample_weight=weight)
        nonzero = y!=0
        direction = lgb_model().fit(x[nonzero], (y[nonzero]>0).astype(int), sample_weight=weight[nonzero])
        model = [movement, direction]
    elif kind == "ordinal":
        model = [lgb_model().fit(x, (y>=0).astype(int), sample_weight=weight),
                 lgb_model().fit(x, (y>0).astype(int), sample_weight=weight)]
    elif kind == "spline":
        spline = SplineTransformer(n_knots=4, degree=2, knots="quantile", include_bias=False)
        z = spline.fit_transform(x)
        model = LogisticRegression(C=.02, max_iter=500).fit(z, y, sample_weight=weight)
    else:
        model = lgb_model(spec.get("leaves", 7)).fit(x, y, sample_weight=weight)
    return {"spec": spec, "features": used, "lower": lower, "upper": upper, "scaler": scaler,
            "model": model, "spline": spline, "priors": prior, "train_rows": len(t),
            "training_dates": sorted(t.trade_date.unique())}


def predict_balanced(bundle, data):
    """返回平衡类别权重下的三类分数，列顺序固定为跌、平、涨。"""
    used = bundle["features"]
    x = bundle["scaler"].transform(data[used].clip(bundle["lower"], bundle["upper"], axis=1))
    model, kind = bundle["model"], bundle["spec"]["kind"]
    if kind == "hierarchical":
        moving, up = model[0].predict_proba(x)[:, 1], model[1].predict_proba(x)[:, 1]
        p = np.column_stack([moving*(1-up), 1-moving, moving*up])
    elif kind == "ordinal":
        ge0, gt0 = model[0].predict_proba(x)[:, 1], model[1].predict_proba(x)[:, 1]
        # 两个独立边界可能交叉，投影到合法顺序；无需未来标签。
        low, high = np.minimum(ge0, gt0), np.maximum(ge0, gt0)
        p = np.column_stack([1-high, high-low, low])
    else:
        if bundle["spline"] is not None:
            x = bundle["spline"].transform(x)
        p = model.predict_proba(x)
        p = p[:, [list(model.classes_).index(c) for c in CLASSES]]
    p = np.clip(p, 1e-9, 1)
    return p/p.sum(1, keepdims=True)


def natural_probabilities(p, priors):
    """撤回类别平衡先验，用于对数损失；仍不等于经过独立校准的实盘概率。"""
    result = p*np.asarray(priors)[None, :]
    return result/result.sum(1, keepdims=True)


def scored_frame(data, probabilities):
    """生成通用撮合器需要的信号，不读取标签构造预测。"""
    out = data.copy()
    score = probabilities[:, 2]-probabilities[:, 0]
    out["long_score"], out["short_score"] = score, -score
    out["class_prediction"] = CLASSES[probabilities.argmax(1)]
    for i, c in enumerate(("p_down", "p_flat", "p_up")):
        out[c] = probabilities[:, i]
    return out
