"""四类树接收相同的完整因子时间矩阵，非成交样本用零权重而非复制宽表。"""

from common15 import *
from sequence15 import training_rows, cache_matrix
from model14 import classifier
from model11 import value, compose, calibrator, apply_calibration
import gc


def configurations():
    """固定四类树及三个输入长度，不因最终收益扩展搜索范围。"""
    return [dict(id=f"{kind}_{seconds}s", kind=kind, seconds=seconds)
            for kind in ("lgb", "xgb", "cat", "extra") for seconds in CAPACITY]


def head(kind, x, y, w):
    """没有有效正反样本时回退训练期常数；不复制十万列成交子矩阵。"""
    active = w > 0
    if not active.any() or len(np.unique(y[active])) < 2:
        return {"constant": float(np.average(y[active], weights=w[active])) if active.any() else 0.}
    return classifier(kind, x, y, w, threads=12)


def fit(config, builder, labels, days, next_ns, suffix):
    """全部438因子在每个位置原样提供，模型内部自然不使用无变化列。"""
    ready = builder.indices[60][3] & builder.indices[120][3]
    rows = training_rows(builder.data, labels, ready, days, next_ns)
    d, lab = builder.data.iloc[rows], labels.iloc[rows]
    x = cache_matrix(builder, rows, config["seconds"], f"{config['seconds']}s_{suffix}")
    assert x.shape == (len(rows), CAPACITY[config["seconds"]] * len(CHANNELS))
    counts = d.trade_date.value_counts()
    w = d.trade_date.map((len(rows) / len(counts)) / counts).to_numpy(float)
    filled = lab.filled.to_numpy(bool)
    models = {"fill": head(config["kind"], x, filled.astype(int), w)}
    targets = {}
    for side in SIDES:
        y = lab[f"net_{side}"].to_numpy(float)
        models[f"profit_{side}"] = head(config["kind"], x, (y > 0).astype(int), w * filled)
        good, bad = filled & (y > 0), filled & (y <= 0)
        models[f"gain_{side}"] = {"constant": float(np.average(y[good], weights=w[good])) if good.any() else 0.}
        models[f"loss_{side}"] = {"constant": float(np.average(-y[bad], weights=w[bad])) if bad.any() else 0.}
        targets[side] = dict(positive=int(good.sum()), negative=int(bad.sum()))
        gc.collect()
    return dict(config=config, components=models, training_rows=rows, features=FEATURES,
                factors_per_step=len(FEATURES), channels=CHANNELS, capacity=CAPACITY[config["seconds"]],
                dimensions=x.shape[1], counts=targets, dates=days, last_decision_ns=int(d.ts_ns.max()),
                last_exit_ns=int(lab[["exit_long", "exit_short"]].max(axis=1).fillna(0).max()), next_ns=next_ns)


def predict(bundle, builder, rows):
    """每个有效决策点都输入完整因子序列；按字节大小自动控制预测批次。"""
    seconds = bundle["config"]["seconds"]
    assert bundle["features"] == builder.names and bundle["dimensions"] == builder.width(seconds)
    parts, batch = [], builder.batch_rows(seconds)
    for begin in range(0, len(rows), batch):
        r = rows[begin:begin + batch]
        x = builder.matrix(r, seconds)
        model = bundle["components"]
        s = builder.data.iloc[r][META].copy().reset_index(drop=True)
        s["p_fill"] = np.clip(value(model["fill"], x, True), 0, 1)
        for side in SIDES:
            s[f"p_{side}"] = np.clip(value(model[f"profit_{side}"], x, True), 0, 1)
            s[f"gain_{side}"] = value(model[f"gain_{side}"], x)
            s[f"loss_{side}"] = value(model[f"loss_{side}"], x)
        parts.append(compose(s))
    return pd.concat(parts, ignore_index=True)
