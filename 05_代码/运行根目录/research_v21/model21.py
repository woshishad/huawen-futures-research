"""Small current/past-factor trees; no future labels in the model matrix."""

from common21 import *
from catboost import CatBoostClassifier, CatBoostRegressor
from threadpoolctl import threadpool_limits
import time
import resource


def infer(bundle, x):
    if bundle["task"] == "range":
        return np.maximum(bundle["model"].predict(x), 0.)
    result = np.zeros((len(x), 3))
    result[:, np.asarray(bundle["model"].classes_, int)] = bundle["model"].predict_proba(x)
    return result


def train(task, phase):
    threadpool_limits(5)
    start = time.monotonic()
    stem = f"{task}_{phase}"
    checkpoint = OUT / "checkpoints" / f"{stem}.json"
    if checkpoint.exists():
        record = read(checkpoint)
        assert record["plan_hash"] == digest(OUT / "plan.json")
        for name, h in record["files"].items():
            assert digest(OUT / name) == h
        return record
    builder, _, ready = context()
    labels = pd.read_parquet(OUT / "方向振幅标签.parquet")
    np.testing.assert_array_equal(builder.data.ts_ns, labels.ts_ns)
    days, valid_days = FOLDS[phase]
    test = np.flatnonzero(builder.data.trade_date.isin(valid_days).to_numpy() & ready)
    boundary = int(builder.times[test].min())
    valid = (builder.data.trade_date.isin(days).to_numpy() & ready & eligible(builder.data).to_numpy() & labels.resolved.to_numpy())
    valid &= (builder.times+10_000_000_000 < boundary) & (labels.last_label_ns.to_numpy(np.int64) < boundary)
    anchors = builder.data.loc[valid, ["ts_ns", "session_id"]].copy()
    anchors["bucket"] = anchors.ts_ns // 1_000_000_000
    rows = anchors.drop_duplicates(["session_id", "bucket"]).index.to_numpy()
    x = feature_matrix(builder, labels, rows)
    w = day_weights(builder.data.iloc[rows])
    if task == "direction":
        model = CatBoostClassifier(**PARAMS, loss_function="MultiClass")
        y = labels.direction.iloc[rows].to_numpy(int)
    else:
        model = CatBoostRegressor(**PARAMS, loss_function="RMSE")
        y = labels.range8.iloc[rows].to_numpy(float)
    model.fit(x, y, sample_weight=w)
    bundle = dict(task=task, phase=phase, model=model, training_rows=rows, features=FEATURES+["past_range8", "past_rv8"],
        last_decision_ns=int(builder.times[rows].max()), last_label_ns=int(labels.last_label_ns.iloc[rows].max()),
        next_ns=boundary, baseline_range=float(np.average(labels.range8.iloc[rows], weights=w)),
        class_prior=np.bincount(labels.direction.iloc[rows].to_numpy(int), weights=w, minlength=3)/w.sum())
    scores = builder.data.iloc[test][META].copy().reset_index(drop=True)
    p = infer(bundle, feature_matrix(builder, labels, test))
    if task == "direction":
        scores[["p_down", "p_flat", "p_up"]] = p
    else:
        scores["predicted_range8"] = p
    scores[["past_range8", "past_rv8"]] = labels.iloc[test][["past_range8", "past_rv8"]].to_numpy()
    joblib.dump(bundle, OUT / "models" / f"{stem}.joblib")
    scores.to_parquet(OUT / "predictions" / f"{stem}.parquet", index=False)
    csv(OUT / f"因子重要性_{stem}.csv", pd.DataFrame(dict(feature=bundle["features"], importance=model.feature_importances_)).sort_values("importance", ascending=False))
    record = dict(task=task, phase=phase, training_rows=len(rows), prediction_rows=len(test), seconds=time.monotonic()-start,
        rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
        last_label_ns=bundle["last_label_ns"], next_ns=boundary, plan_hash=digest(OUT / "plan.json"),
        files={f"{folder}/{stem}.{ext}": digest(OUT / folder / f"{stem}.{ext}") for folder, ext in (("models", "joblib"), ("predictions", "parquet"))})
    dump(checkpoint, record)
    print("TRAIN", task, phase, len(rows), f"{record['seconds']:.1f}s", flush=True)
    return record
