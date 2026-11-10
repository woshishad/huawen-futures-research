"""成交、盈利和盈亏幅度分解模型；所有拟合只读取当前折历史数据。"""

from common11 import *
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression


def component(kind, task, x, y, w, threads=4):
    """稀少收益幅度使用收缩常数，避免十几个正例拟合复杂回归树。"""
    if task == "classification":
        if len(np.unique(y)) < 2:
            return {"constant": float(np.average(y, weights=w))}
        if kind == "linear":
            model = LogisticRegression(C=.02, max_iter=600, solver="lbfgs", random_state=2026)
        elif kind == "lgb":
            from lightgbm import LGBMClassifier
            model = LGBMClassifier(n_estimators=220, num_leaves=15, max_depth=4, min_child_samples=120,
                                   reg_lambda=30., learning_rate=.04, n_jobs=threads, random_state=2026,
                                   deterministic=True, force_col_wise=True, verbosity=-1)
        else:
            from catboost import CatBoostClassifier
            model = CatBoostClassifier(iterations=240, depth=4, learning_rate=.04, l2_leaf_reg=25.,
                                       thread_count=threads, random_seed=2026, verbose=False, allow_writing_files=False)
    else:
        if kind == "linear" or len(y) < 160:
            return {"constant": float(np.average(y, weights=w))}
        if kind == "lgb":
            from lightgbm import LGBMRegressor
            model = LGBMRegressor(n_estimators=160, num_leaves=7, max_depth=3, min_child_samples=60,
                                  reg_lambda=50., learning_rate=.035, n_jobs=threads, random_state=2026,
                                  deterministic=True, force_col_wise=True, verbosity=-1)
        else:
            from catboost import CatBoostRegressor
            model = CatBoostRegressor(iterations=180, depth=3, learning_rate=.035, l2_leaf_reg=40.,
                                      thread_count=threads, random_seed=2026, verbose=False, allow_writing_files=False)
    model.fit(x, y, sample_weight=w)
    return model


def value(model, x, probability=False):
    """常数后备依然是训练期参数，预测时不读取目标。"""
    if isinstance(model, dict):
        return np.full(len(x), model["constant"])
    return model.predict_proba(x)[:, 1] if probability else model.predict(x)


def fit(config, data, labels, days, features, next_ns):
    """只拟合历史已完成的标签；成交和条件收益分开建模。"""
    last_exit = labels[["exit_long", "exit_short"]].max(axis=1).fillna(0).to_numpy(np.int64)
    yall = labels[["net_long", "net_short"]].to_numpy(float)
    mask = data.trade_date.isin(days).to_numpy() & eligible(data).to_numpy() & np.isfinite(yall).all(axis=1)
    mask &= (data.ts_ns.to_numpy() + int(10e9) < next_ns) & (last_exit < next_ns)
    rows = np.flatnonzero(mask)
    d, lab = data.iloc[rows], labels.iloc[rows]
    names = [f for f in features if d[f].std() > 1e-9]
    assert not any(f.startswith(("target_", "future_", "net_")) for f in names)
    pre = fitted_scale(d, names)
    x, w, y = transform(d, pre), weights(d), yall[rows]
    filled = lab.filled.to_numpy(bool)
    models = {"fill": component(config["kind"], "classification", x, filled.astype(int), w)}
    stats = {}
    for side, name in enumerate(SIDES):
        good = filled & (y[:, side] > 0)
        bad = filled & (y[:, side] <= 0)
        models[f"profit_{name}"] = component(config["kind"], "classification", x[filled], (y[filled, side] > 0).astype(int), w[filled])
        # 没有盈利样本时不凭空估计幅度，盈利概率常数0仍保证总体期望非正。
        models[f"gain_{name}"] = component(config["kind"], "regression", x[good], y[good, side], w[good]) if good.any() else {"constant": 0.}
        models[f"loss_{name}"] = component(config["kind"], "regression", x[bad], -y[bad, side], w[bad]) if bad.any() else {"constant": 0.}
        stats[name] = dict(positive=int(good.sum()), negative=int(bad.sum()))
    return dict(config=config, preprocess=pre, components=models, dates=days, training_rows=len(rows),
                last_decision_ns=int(d.ts_ns.max()), last_exit_ns=int(last_exit[rows].max()), next_ns=int(next_ns), counts=stats)


def predict(bundle, data):
    """仅根据冻结白名单特征合成净收益期望，取消订单收益为零。"""
    x = transform(data, bundle["preprocess"])
    models = bundle["components"]
    s = data[META].copy().reset_index(drop=True)
    s["p_fill"] = np.clip(value(models["fill"], x, True), 0, 1)
    for name in SIDES:
        s[f"p_{name}"] = np.clip(value(models[f"profit_{name}"], x, True), 0, 1)
        s[f"gain_{name}"] = np.maximum(value(models[f"gain_{name}"], x), 0)
        s[f"loss_{name}"] = np.maximum(value(models[f"loss_{name}"], x), 0)
    return compose(s)


def compose(s):
    """盈亏幅度已经是净跳数，不重复减手续费，双侧路径退出允许各自盈利。"""
    s = s.copy()
    for name in SIDES:
        s[f"pred_{name}"] = s.p_fill * (s[f"p_{name}"] * s[f"gain_{name}"] - (1-s[f"p_{name}"]) * s[f"loss_{name}"])
        s[f"event_{name}"] = s.p_fill * s[f"p_{name}"]
    return s


def calibrator(history, labels):
    """只用已经完成的更早日前推结果校准概率；小样本保留原概率。"""
    lab = labels.set_index("ts_ns").loc[history.ts_ns]
    keep = eligible(history).to_numpy() & np.isfinite(lab[["net_long", "net_short"]]).all(axis=1).to_numpy()
    s, lab = history.loc[keep].reset_index(drop=True), lab.loc[keep].reset_index(drop=True)
    result = {"last_ns": int(s.ts_ns.max()), "last_exit_ns": int(lab[["exit_long", "exit_short"]].max(axis=1).fillna(0).max()), "models": {}}
    for column, mask, truth in [("p_fill", np.ones(len(s), bool), lab.filled.to_numpy(bool))] + [
        (f"p_{name}", lab.filled.to_numpy(bool), (lab[f"net_{name}"] > 0).to_numpy()) for name in SIDES]:
        y = truth[mask].astype(int)
        if min(int(y.sum()), int((1-y).sum())) < 20:
            result["models"][column] = None
            continue
        x = logit(np.clip(s.loc[mask, column].to_numpy(), 1e-6, 1-1e-6))[:, None]
        model = LogisticRegression(C=.2, max_iter=300).fit(x, y)
        # 单调性不成立时停止使用该校准器，不能反向利用已经失效的分数。
        result["models"][column] = model if model.coef_[0, 0] > 0 else None
    result["tail"] = float(history[["pred_long", "pred_short"]].max(axis=1).quantile(.99))
    return result


def apply_calibration(scores, cal):
    """校准数据的实际退出时间必须早于当前预测，杜绝边界标签泄漏。"""
    if cal is None:
        return scores.copy()
    assert max(cal["last_ns"], cal["last_exit_ns"]) < int(scores.ts_ns.min())
    s = scores.copy()
    for name, model in cal["models"].items():
        if model is not None:
            x = logit(np.clip(s[name].to_numpy(), 1e-6, 1-1e-6))[:, None]
            s[name] = model.predict_proba(x)[:, 1]
    return compose(s)
