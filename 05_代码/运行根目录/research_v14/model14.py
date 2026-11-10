"""四类树对照：保持标签和概率分解一致，只改变树算法及历史输入。"""

from common14 import *
from sequence14 import MatrixBuilder, training_rows
from model11 import value, compose, calibrator, apply_calibration
import time


def configurations():
    """有限预设网格，不观察最后三日再添加胜出的参数。"""
    return [dict(id=f"{kind}_{seconds}s", kind=kind, seconds=seconds)
            for kind in ("lgb", "xgb", "cat", "extra") for seconds in (0, 60, 120)]


def classifier(kind, x, y, weights, threads=6):
    """稀有盈利样本不做测试期过采样；各树使用浅层、收缩和固定种子。"""
    if not len(y) or len(np.unique(y)) < 2:
        return {"constant": float(np.average(y, weights=weights)) if len(y) else 0.}
    if kind == "lgb":
        from lightgbm import LGBMClassifier
        model = LGBMClassifier(n_estimators=100, max_depth=4, num_leaves=15, learning_rate=.05,
                              min_child_samples=80, reg_lambda=30., max_bin=31, colsample_bytree=.35,
                              n_jobs=threads, random_state=2026, verbosity=-1, deterministic=True,
                              force_col_wise=True)
    elif kind == "xgb":
        from xgboost import XGBClassifier
        model = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=.05, min_child_weight=15,
                              reg_lambda=30., max_bin=32, colsample_bytree=.35, tree_method="hist",
                              n_jobs=threads, random_state=2026, eval_metric="logloss")
    elif kind == "cat":
        from catboost import CatBoostClassifier
        model = CatBoostClassifier(iterations=100, depth=4, learning_rate=.05, l2_leaf_reg=30.,
                                   border_count=32, rsm=.35, thread_count=threads, random_seed=2026,
                                   verbose=False, allow_writing_files=False)
    elif kind == "extra":
        from sklearn.ensemble import ExtraTreesClassifier
        model = ExtraTreesClassifier(n_estimators=120, max_depth=8, min_samples_leaf=60,
                                     max_features="sqrt", n_jobs=threads, random_state=2026)
    else:
        raise ValueError(kind)
    model.fit(x, y, sample_weight=weights)
    return model


def fit(config, builder, labels, days, next_ns):
    """所有表示使用相同的完整120秒样本及同一训练锚点，隔离窗口影响。"""
    ready = builder.indices[60][3] & builder.indices[120][3]
    rows = training_rows(builder.data, labels, ready, days, next_ns)
    d, lab = builder.data.iloc[rows], labels.iloc[rows]
    x = builder.matrix(rows, config["seconds"])
    # 常量列仅按当前训练折剔除；任何有变化的历史截面字段都不筛掉。
    selected = np.flatnonzero(np.ptp(x, axis=0) > 1e-9)
    if len(selected) < x.shape[1]:
        x = x[:, selected].copy()
    w = d.trade_date.map((len(d) / d.trade_date.nunique()) / d.trade_date.value_counts()).to_numpy(float)
    filled = lab.filled.to_numpy(bool)
    models = {"fill": classifier(config["kind"], x, filled.astype(int), w)}
    counts = {}
    for side in SIDES:
        y = lab[f"net_{side}"].to_numpy(float)
        models[f"profit_{side}"] = classifier(config["kind"], x[filled], (y[filled] > 0).astype(int), w[filled])
        good, bad = filled & (y > 0), filled & (y <= 0)
        # 本轮统一采用历史条件均值，避免长序列同时引入盈亏幅度模型变化。
        models[f"gain_{side}"] = {"constant": float(np.average(y[good], weights=w[good])) if good.any() else 0.}
        models[f"loss_{side}"] = {"constant": float(np.average(-y[bad], weights=w[bad])) if bad.any() else 0.}
        counts[side] = dict(positive=int(good.sum()), negative=int(bad.sum()))
    last_exit = lab[["exit_long", "exit_short"]].max(axis=1).fillna(0).max()
    return dict(config=config, components=models, selected=selected, training_rows=rows,
                feature_names=builder.feature_names(config["seconds"]), counts=counts,
                last_decision_ns=int(d.ts_ns.max()), last_exit_ns=int(last_exit), next_ns=int(next_ns), dates=days)


def predict(bundle, builder, rows):
    """验证逐条预测，分批仅控制内存，不改变决策频率或窗口内容。"""
    rows = np.asarray(rows, np.int64)
    parts = []
    for start in range(0, len(rows), 2048):
        r = rows[start:start + 2048]
        x = builder.matrix(r, bundle["config"]["seconds"])[:, bundle["selected"]]
        models = bundle["components"]
        s = builder.data.iloc[r][META].copy().reset_index(drop=True)
        s["p_fill"] = np.clip(value(models["fill"], x, True), 0, 1)
        for side in SIDES:
            s[f"p_{side}"] = np.clip(value(models[f"profit_{side}"], x, True), 0, 1)
            s[f"gain_{side}"] = value(models[f"gain_{side}"], x)
            s[f"loss_{side}"] = value(models[f"loss_{side}"], x)
        parts.append(compose(s))
    return pd.concat(parts, ignore_index=True)
