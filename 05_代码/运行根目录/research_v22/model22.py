"""Fixed-budget mean and quantile trees for each trade direction."""

from common22 import *
from catboost import CatBoostRegressor
from threadpoolctl import threadpool_limits
import resource
import time


def predict(bundle, x):
    p = bundle["model"].predict(x)
    return np.maximum(p, 0.) if bundle["task"].startswith("mae") else p


def train(task, phase):
    threadpool_limits(5)
    checkpoint = OUT / "checkpoints" / f"{task}_{phase}.json"
    if checkpoint.exists():
        record = read(checkpoint)
        assert record["plan_hash"] == digest(OUT / "plan.json")
        for name, h in record["files"].items():
            assert digest(OUT / name) == h
        return record
    started = time.monotonic()
    b, _, ready = context()
    labels = pd.read_parquet(OUT / "多空净空间标签.parquet")
    prior = pd.read_parquet(PRIOR21 / "方向振幅标签.parquet")
    np.testing.assert_array_equal(labels.ts_ns, b.times)
    np.testing.assert_array_equal(prior.ts_ns, b.times)
    days, test_days = FOLDS[phase]
    test = np.flatnonzero(b.data.trade_date.isin(test_days).to_numpy() & ready)
    boundary = int(b.times[test].min())
    valid = b.data.trade_date.isin(days).to_numpy() & ready & eligible(b.data).to_numpy() & labels.resolved.to_numpy()
    valid &= (b.times+10_000_000_000 < boundary) & (labels.last_label_ns.to_numpy(np.int64) < boundary)
    anchors = b.data.loc[valid, ["ts_ns", "session_id"]].copy()
    anchors["second"] = anchors.ts_ns // 1_000_000_000
    rows = anchors.drop_duplicates(["session_id", "second"]).index.to_numpy()
    x, weights = feature_matrix(b, prior, rows), day_weights(b.data.iloc[rows])
    cfg = TASKS[task]
    y = labels[cfg["target"]].iloc[rows].to_numpy(float)
    model = CatBoostRegressor(**PARAMS, loss_function=cfg["loss"])
    model.fit(x, y, sample_weight=weights)
    order = np.argsort(y)
    baseline = float(np.average(y, weights=weights)) if cfg["quantile"] is None else float(
        np.interp(cfg["quantile"], np.cumsum(weights[order])/weights.sum(), y[order]))
    bundle = dict(task=task, phase=phase, model=model, training_rows=rows, baseline=baseline,
        features=FEATURES+["past_range8", "past_rv8"], config=cfg,
        last_label_ns=int(labels.last_label_ns.iloc[rows].max()), next_ns=boundary)
    scores = b.data.iloc[test][META].copy().reset_index(drop=True)
    scores[task] = predict(bundle, feature_matrix(b, prior, test))
    joblib.dump(bundle, OUT / "models" / f"{task}_{phase}.joblib")
    scores.to_parquet(OUT / "predictions" / f"{task}_{phase}.parquet", index=False)
    csv(OUT / f"因子重要性_{task}_{phase}.csv", pd.DataFrame(dict(feature=bundle["features"],
        importance=model.feature_importances_)).sort_values("importance", ascending=False))
    record = dict(task=task, phase=phase, training_rows=len(rows), prediction_rows=len(test),
        seconds=time.monotonic()-started, rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
        last_label_ns=bundle["last_label_ns"], next_ns=boundary, plan_hash=digest(OUT / "plan.json"),
        files={f"{folder}/{task}_{phase}.{ext}": digest(OUT / folder / f"{task}_{phase}.{ext}")
               for folder, ext in (("models", "joblib"), ("predictions", "parquet"))})
    dump(checkpoint, record)
    print("TRAIN", task, phase, len(rows), round(record["seconds"], 2), flush=True)
    return record
