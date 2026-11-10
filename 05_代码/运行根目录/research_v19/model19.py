"""Small constrained fusion with held-forward intercept calibration."""

from common19 import *
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits
import time
import resource


def constrained_logistic(x, y, w, nonnegative=()):
    y, w = np.asarray(y, float), np.asarray(w, float)
    if np.unique(y).size < 2:
        return dict(constant=float(np.average(y, weights=w)))
    a = np.column_stack([np.ones(len(x)), x])
    initial = np.zeros(a.shape[1])
    initial[0] = logit(np.average(y, weights=w))
    penalty = np.r_[0., np.full(x.shape[1], 1/.02)]

    def objective(beta):
        z = a @ beta
        loss = (np.dot(w, np.logaddexp(0., z)-y*z)+.5*np.dot(penalty, beta**2))/w.sum()
        grad = (a.T @ (w*(expit(z)-y))+penalty*beta)/w.sum()
        return loss, grad

    bounds = [(None, None)] * len(initial)
    for index in nonnegative:
        bounds[index+1] = (0., None)
    result = minimize(objective, initial, method="SLSQP", jac=True, bounds=bounds,
                      options=dict(maxiter=500, ftol=1e-11))
    assert result.success, result.message
    return dict(beta=result.x, iterations=int(result.nit), objective=float(result.fun),
                nonnegative=list(nonnegative))


def probability(model, x):
    if isinstance(model, dict):
        if "constant" in model:
            return np.full(len(x), model["constant"])
        return expit(model["beta"][0]+x @ model["beta"][1:])
    return model.predict_proba(x)[:, 1]


def fit_offset(p, y, w):
    # A slope of one preserves ranking; a bounded, shrunk offset limits scale drift.
    z, y, w = logit(p), np.asarray(y, float), np.asarray(w, float)
    lo, hi = -1.5, 1.5
    for _ in range(70):
        mid = (lo+hi)/2
        gradient = np.dot(w, expit(z+mid)-y)+20.*mid
        if gradient > 0:
            hi = mid
        else:
            lo = mid
    return dict(offset=(lo+hi)/2, samples=len(y), positives=int(y.sum()),
                mean_before=float(np.average(p, weights=w)),
                observed=float(np.average(y, weights=w)))


def magnitude_table(frame, labels, rows):
    selected, lab = frame.iloc[rows], labels.iloc[rows]
    w = weights(selected)
    narrow = selected.spread.to_numpy() <= 1.000001
    result = {}
    for side in SIDES:
        y = lab[f"net_{side}"].to_numpy(float)
        for kind in ("gain", "loss"):
            mask = lab.filled.to_numpy(bool) & ((y > 0) if kind == "gain" else (y <= 0))
            target = y if kind == "gain" else -y
            global_mean = float(np.average(target[mask], weights=w[mask])) if mask.any() else 0.
            values = []
            for group in (narrow, ~narrow):
                local = mask & group
                episodes = episode_count(selected, local)
                shrink = episodes/(episodes+50.)
                mean = float(np.average(target[local], weights=w[local])) if local.any() else global_mean
                values.append(dict(value=shrink*mean+(1-shrink)*global_mean, episodes=episodes,
                                   rows=int(local.sum()), shrink=shrink, unshrunk_mean=mean))
            result[f"{kind}_{side}"] = dict(global_mean=global_mean, groups=values)
    return result


def transform(bundle, frame):
    x = design(frame, CONFIGS[bundle["name"]])
    assert x.columns.tolist() == bundle["features"]
    outside = ((x.to_numpy() < bundle["low"]) | (x.to_numpy() > bundle["high"]))
    if CONFIGS[bundle["name"]]["consistent"]:
        x = np.clip(x.to_numpy(), bundle["low"], bundle["high"])
    return bundle["scaler"].transform(np.asarray(x)), outside


def infer(bundle, frame):
    z, outside = transform(bundle, frame)
    scores = frame[META].copy().reset_index(drop=True)
    consistent = CONFIGS[bundle["name"]]["consistent"]
    if consistent:
        raw_fill = probability(bundle["heads"]["fill"], z)
        fill = expit(logit(raw_fill)+bundle["calibration"]["fill"]["offset"])
        scores["p_fill"] = fill
    for side in SIDES:
        direct = bundle["heads"][f"net_{side}"].predict(z)
        raw = probability(bundle["heads"][f"event_{side}"], z)
        scores[f"outside_{side}"] = outside.any(axis=1)
        scores[f"score_outside_{side}"] = outside[:, :5].any(axis=1)
        if consistent:
            p = expit(logit(raw)+bundle["calibration"][side]["offset"])
            scores[f"p_uncal_{side}"] = raw
            scores[f"p_profit_{side}"] = p
            group = (frame.spread.to_numpy() > 1.000001).astype(int)
            gain, loss = [np.array([v["value"] for v in bundle["magnitudes"][f"{kind}_{side}"]["groups"]])[group]
                          for kind in ("gain", "loss")]
            scores[f"gain_{side}"], scores[f"loss_{side}"] = gain, loss
            scores[f"breakeven_{side}"] = loss/np.maximum(gain+loss, 1e-12)
            scores[f"direct_{side}"] = direct
            scores[f"pred_{side}"] = fill*(p*gain-(1-p)*loss)
            scores[f"event_{side}"] = fill*p
        else:
            scores[f"pred_{side}"], scores[f"event_{side}"] = direct, raw
    return scores


def train(name, phase):
    threadpool_limits(5)
    start = time.monotonic()
    stem = f"{name}_{phase}"
    path = OUT / "checkpoints" / f"{stem}.json"
    if path.exists():
        record = read(path)
        assert record["plan_hash"] == digest(OUT / "plan.json")
        for p, h in record["files"].items():
            assert digest(OUT / p) == h
        return record
    frame, labels = load_frame(), load_labels()
    rows, test, boundary = rows_for(frame, labels, phase)
    config = CONFIGS[name]
    fit, calibration, inner_boundary = temporal_split(frame, labels, rows) if config["consistent"] else (rows, np.array([], int), None)
    x = design(frame.iloc[fit], config)
    scaler = StandardScaler().fit(x.to_numpy())
    z, w = scaler.transform(x.to_numpy()), weights(frame.iloc[fit])
    heads, counts = {}, {}
    filled = labels.filled.iloc[fit].to_numpy(bool)
    for side in SIDES:
        y = labels[f"net_{side}"].iloc[fit].to_numpy(float)
        heads[f"net_{side}"] = Ridge(alpha=100., solver="lsqr", tol=1e-7).fit(z, y, sample_weight=w)
        if config["consistent"]:
            nonnegative = [x.columns.get_loc(f"{base}_{side}") for base in ("cat", "gru")]
            heads[f"event_{side}"] = constrained_logistic(z[filled], y[filled] > 0, w[filled], nonnegative)
        else:
            model = LogisticRegression(C=.02, max_iter=1000, solver="liblinear", intercept_scaling=1000., random_state=SEED)
            heads[f"event_{side}"] = model.fit(z, y > 0, sample_weight=w)
        counts[side] = dict(profitable_rows=int((y > 0).sum()), profitable_episodes=episode_count(frame.iloc[fit], y > 0))
    bundle = dict(name=name, phase=phase, features=x.columns.tolist(), scaler=scaler, heads=heads,
                  low=x.min().to_numpy(), high=x.max().to_numpy(), training_rows=fit,
                  calibration_rows=calibration, all_historical_rows=rows, counts=counts,
                  next_ns=boundary, inner_boundary_ns=inner_boundary,
                  last_exit_ns=int(labels.iloc[rows][["exit_long", "exit_short", "occupied_ns"]].max(axis=1).max()))
    if config["consistent"]:
        heads["fill"] = constrained_logistic(z, filled, w)
        cz, _ = transform(bundle, frame.iloc[calibration])
        cw = weights(frame.iloc[calibration])
        cf = labels.filled.iloc[calibration].to_numpy(bool)
        cals = {"fill": fit_offset(probability(heads["fill"], cz), cf, cw)}
        for side in SIDES:
            cy = labels[f"net_{side}"].iloc[calibration].to_numpy(float) > 0
            cals[side] = fit_offset(probability(heads[f"event_{side}"], cz[cf]), cy[cf], cw[cf])
        bundle["calibration"] = cals
        bundle["magnitudes"] = magnitude_table(frame, labels, fit)
    scores = infer(bundle, frame.iloc[test])
    joblib.dump(bundle, OUT / "models" / f"{stem}.joblib")
    scores.to_parquet(OUT / "predictions" / f"{stem}.parquet", index=False)
    record = dict(id=stem, name=name, phase=phase, seconds=time.monotonic()-start,
                  train_rows=len(fit), calibration_rows=len(calibration), features=x.shape[1], counts=counts,
                  prediction_rows=len(test), last_exit_ns=bundle["last_exit_ns"], next_ns=boundary,
                  rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
                  plan_hash=digest(OUT / "plan.json"), files={f"{folder}/{stem}.{ext}": digest(OUT / folder / f"{stem}.{ext}")
                  for folder, ext in (("models", "joblib"), ("predictions", "parquet"))})
    dump(path, record)
    print("TRAIN", stem, record["train_rows"], f"{record['seconds']:.1f}s", flush=True)
    return record
