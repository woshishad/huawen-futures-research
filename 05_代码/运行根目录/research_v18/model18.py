"""Stacking consumes only base predictions that were made out of time."""

from common18 import *
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression
from threadpoolctl import threadpool_limits
import time
import resource


def rows_for(frame, labels, phase):
    dates = DATES[2:3] if phase == DATES[3] else DATES[2:4]
    valid = DATES[3:4] if phase == DATES[3] else DATES[4:]
    test = np.flatnonzero(frame.trade_date.isin(valid).to_numpy())
    boundary = int(frame.ts_ns.iloc[test].min())
    exits = labels[["exit_long", "exit_short"]].max(axis=1).fillna(0)
    mask = frame.trade_date.isin(dates) & eligible(frame) & np.isfinite(labels[["net_long", "net_short"]]).all(axis=1)
    mask &= (frame.ts_ns + 10_000_000_000 < boundary) & (exits < boundary)
    anchors = frame.loc[mask, ["ts_ns", "session_id"]].copy()
    anchors["bucket"] = anchors.ts_ns // 1_000_000_000
    rows = anchors.drop_duplicates(["session_id", "bucket"]).index.to_numpy()
    return rows, test, boundary


def weights(frame):
    counts = frame.groupby([frame.trade_date, frame.session_id, frame.ts_ns // 8_000_000_000]).ts_ns.transform("size")
    w = 1. / counts.to_numpy(float)
    totals = pd.Series(w, index=frame.index).groupby(frame.trade_date).transform("sum").to_numpy()
    w /= totals
    return w / w.mean()


def fit_head(kind, task, x, y, w):
    if not len(y) or np.unique(y).size < 2:
        return {"constant": float(np.average(y, weights=w)) if len(y) else 0.}
    if kind == "linear":
        model = (LogisticRegression(C=.02, max_iter=1000, solver="liblinear", intercept_scaling=1000., random_state=SEED)
                 if task == "class" else Ridge(alpha=100., solver="lsqr", tol=1e-7))
    else:
        from catboost import CatBoostClassifier, CatBoostRegressor
        factory = CatBoostClassifier if task == "class" else CatBoostRegressor
        model = factory(iterations=180, depth=3, learning_rate=.035, l2_leaf_reg=40.,
                        thread_count=5, random_seed=SEED, verbose=False, allow_writing_files=False)
    model.fit(x, y, sample_weight=w)
    return model


def predict_head(model, x, probability=False):
    if isinstance(model, dict):
        return np.full(len(x), model["constant"])
    return model.predict_proba(x)[:, 1] if probability else model.predict(x)


def infer(bundle, frame):
    x = design(frame, MODELS[bundle["model"]]["rules"])
    assert x.columns.tolist() == bundle["features"]
    z = bundle["scaler"].transform(x) if bundle["scaler"] is not None else x.to_numpy()
    scores = frame[META].copy().reset_index(drop=True)
    for side in SIDES:
        scores[f"pred_{side}"] = predict_head(bundle["heads"][f"net_{side}"], z)
        scores[f"event_{side}"] = predict_head(bundle["heads"][f"event_{side}"], z, True)
        scores[f"opportunity_{side}"] = predict_head(bundle["heads"][f"opportunity_{side}"], z, True)
    return scores


def train(name, policy, phase):
    threadpool_limits(5)
    start = time.monotonic()
    stem = f"{name}_{policy}_{phase}"
    path = OUT / "checkpoints" / f"{stem}.json"
    if path.exists():
        r = read(path)
        assert r["plan_hash"] == digest(OUT / "plan.json")
        for p, expected in r["files"].items():
            assert digest(OUT / p) == expected
        return r
    frame, labels = load_frame(), labels_for(policy)
    opportunity = pd.read_parquet(OUT / "机会标签.parquet")
    np.testing.assert_array_equal(frame.ts_ns, labels.ts_ns)
    np.testing.assert_array_equal(frame.ts_ns, opportunity.ts_ns)
    rows, test, boundary = rows_for(frame, labels, phase)
    x = design(frame.iloc[rows], MODELS[name]["rules"])
    scaler = StandardScaler().fit(x) if MODELS[name]["kind"] == "linear" else None
    z = scaler.transform(x) if scaler is not None else x.to_numpy()
    w = weights(frame.iloc[rows])
    heads, counts = {}, {}
    for side in SIDES:
        y = labels[f"net_{side}"].iloc[rows].to_numpy(float)
        heads[f"net_{side}"] = fit_head(MODELS[name]["kind"], "reg", z, y, w)
        heads[f"event_{side}"] = fit_head(MODELS[name]["kind"], "class", z, (y > 0).astype(int), w)
        known = opportunity.label_resolved.iloc[rows].to_numpy(bool)
        target = opportunity[f"opportunity_{side}"].iloc[rows].to_numpy(bool)
        heads[f"opportunity_{side}"] = fit_head(MODELS[name]["kind"], "class", z[known], target[known].astype(int), w[known])
        counts[side] = dict(profit=int((y > 0).sum()), opportunity=int(target[known].sum()), mean_net=float(np.average(y, weights=w)))
    last_exit = int(labels.iloc[rows][["exit_long", "exit_short"]].max(axis=1).fillna(0).max())
    assert last_exit < boundary and int(frame.ts_ns.iloc[rows].max()) + 10_000_000_000 < boundary
    bundle = dict(model=name, policy=policy, phase=phase, features=x.columns.tolist(), scaler=scaler, heads=heads,
                  training_rows=rows, dates=sorted(frame.trade_date.iloc[rows].unique()), last_exit_ns=last_exit,
                  last_decision_ns=int(frame.ts_ns.iloc[rows].max()), next_ns=boundary, counts=counts)
    scores = infer(bundle, frame.iloc[test])
    joblib.dump(bundle, OUT / "models" / f"{stem}.joblib")
    scores.to_parquet(OUT / "predictions" / f"{stem}.parquet", index=False)
    record = dict(id=stem, model=name, policy=policy, phase=phase, seconds=time.monotonic()-start,
                  train_rows=len(rows), predict_rows=len(test), features=x.shape[1], counts=counts,
                  last_exit_ns=last_exit, next_ns=boundary,
                  rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
                  plan_hash=digest(OUT / "plan.json"), files={f"{folder}/{stem}.{ext}": digest(OUT / folder / f"{stem}.{ext}")
                  for folder, ext in (("models", "joblib"), ("predictions", "parquet"))})
    dump(path, record)
    print("TRAIN", stem, len(rows), f"{record['seconds']:.1f}s", flush=True)
    return record
