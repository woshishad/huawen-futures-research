"""按时间训练多种简单模型，并统一输出多空信号强度。"""

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMClassifier, LGBMRegressor
from sc_features_v2 import spaced_sample

# 固定小规模模型清单；只在验证数据上选阈值，不根据留出日表现修改模型。
MODELS = ["规则基线", "逻辑回归16因子", "逻辑回归全因子", "直方图提升分类",
          "LightGBM分类", "岭回归净收益", "LightGBM净收益", "极端随机树净收益"]
BASIC_FEATURES = ["spread", "imbalance_l1", "imbalance_cum5", "weighted_imbalance", "micro_offset",
                  "top_share", "bid_span", "ask_span", "momentum_1s", "momentum_3s", "momentum_10s",
                  "realized_vol_10s", "volume_3s", "oi_flow_10s", "ofi1_3s", "quote_rate_10s"]


def thresholds_for(name):
    """分类阈值为方向分数，回归阈值单位为扣费后的期望跳数。"""
    return [0, .25, .5, 1, 2] if "净收益" in name else [.1, .2, .3, .4, .5, .6]


def fit_candidate(name, train, features):
    """拟合预处理及模型；所有参数仅来自显式传入的训练样本。"""
    used = BASIC_FEATURES if name == "逻辑回归16因子" else features
    # 为各模型提供相同的可标记样本，避免样本覆盖差异干扰模型比较。
    valid = train[["y8", "net_long", "net_short"]].notna().all(axis=1)
    t = train.loc[valid]
    lower, upper = t[used].quantile(.005), t[used].quantile(.995)
    x = t[used].clip(lower, upper, axis=1)
    scaler = StandardScaler().fit(x)
    x = scaler.transform(x)
    y = t.y8.astype(int)
    common = dict(n_estimators=120, max_depth=3, num_leaves=7, min_child_samples=200,
                  learning_rate=.04, reg_lambda=10, verbosity=-1, n_jobs=4, random_state=42,
                  deterministic=True, force_col_wise=True)
    if name == "规则基线":
        model = None
    elif name.startswith("逻辑回归"):
        model = LogisticRegression(C=.2, class_weight="balanced", max_iter=600).fit(x, y)
    elif name == "直方图提升分类":
        # 关闭随机抽取的内部早停验证集，固定迭代次数。
        model = HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=7, max_depth=3,
                    min_samples_leaf=200, learning_rate=.04, l2_regularization=10,
                    class_weight="balanced", early_stopping=False, random_state=42).fit(x, y)
    elif name == "LightGBM分类":
        model = LGBMClassifier(class_weight="balanced", **common).fit(x, y)
    else:
        target = t[["net_long", "net_short"]]
        # 训练目标也只用训练分位点限制极端值，评估实际盈亏绝不截尾。
        target = target.clip(target.quantile(.005), target.quantile(.995), axis=1)
        if name == "岭回归净收益":
            model = Ridge(alpha=100).fit(x, target)
        elif name == "极端随机树净收益":
            model = ExtraTreesRegressor(n_estimators=120, max_depth=7, min_samples_leaf=150,
                                        max_features=.8, n_jobs=4, random_state=42).fit(x, target)
        else:
            model = [LGBMRegressor(**common).fit(x, target.iloc[:, i]) for i in range(2)]
    return {"name": name, "features": used, "lower": lower, "upper": upper,
            "scaler": scaler, "model": model, "train_rows": len(t)}


def predict_candidate(bundle, data):
    """只读取因子列进行预测；标签列即便存在也不会传入模型。"""
    out = data.copy()
    name, model = bundle["name"], bundle["model"]
    used = bundle["features"]
    x = bundle["scaler"].transform(out[used].clip(bundle["lower"], bundle["upper"], axis=1))
    if model is None:
        score = .5*out.imbalance_l1.to_numpy()+.3*out.imbalance_cum5.to_numpy()+.2*np.tanh(out.ofi1_3s.to_numpy()/3)
        out["long_score"], out["short_score"] = score, -score
        out["class_prediction"] = np.select([score>.1, score<-.1], [1, -1], 0)
    elif "净收益" in name:
        pred = np.column_stack([m.predict(x) for m in model]) if isinstance(model, list) else model.predict(x)
        out["long_score"], out["short_score"] = pred[:, 0], pred[:, 1]
        out["class_prediction"] = np.select([pred[:, 0]>pred[:, 1]+1, pred[:, 1]>pred[:, 0]+1], [1, -1], 0)
    else:
        p = model.predict_proba(x)
        cls = list(model.classes_)
        score = p[:, cls.index(1)]-p[:, cls.index(-1)]
        out["long_score"], out["short_score"] = score, -score
        out["class_prediction"] = np.asarray(cls)[p.argmax(1)]
    return out


def factor_diagnostics(training, features):
    """只在前三日计算因子秩相关与稳定性，真实间隔至少10秒。"""
    d = spaced_sample(training[training.move8.notna()].copy())
    rows = []
    for date, g in d.groupby("trade_date", sort=True):
        for name in features:
            rows.append({"date": date, "feature": name,
                         "rank_ic": g[name].corr(g.move8, method="spearman"), "samples": len(g)})
    day = pd.DataFrame(rows)
    summary = day.groupby("feature").rank_ic.agg(["mean", "std", "min", "max"]).reset_index()
    summary["same_sign_days"] = summary.feature.map(day.groupby("feature").rank_ic.apply(lambda s: max((s>0).sum(), (s<0).sum())))
    summary["abs_mean"] = summary["mean"].abs()
    return day, summary.sort_values("abs_mean", ascending=False)
