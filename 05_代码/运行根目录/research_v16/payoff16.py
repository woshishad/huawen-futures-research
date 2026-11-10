"""Conditional extension only after the predeclared early temporal gate passes."""

from common16 import *
from neural16 import infer_prob
from sklearn.linear_model import Ridge
import time


def train(suffix):
    stem = f"gru_60s_payoff_{suffix}"
    previous = cached(stem)
    if previous:
        return previous
    assert read(OUT / "extension_decision.json")["allowed"]
    start = time.monotonic()
    b, labels, ready = context()
    source = joblib.load(OUT / "models" / f"gru_60s_{suffix}.joblib")
    rows = source["probability_training_rows"]
    _, test, _ = fold_rows(b, labels, ready, suffix, source["stride"])
    z = infer_prob(source, b, rows, representations=True)
    test_z = infer_prob(source, b, test, representations=True)
    mean, std = z.mean(axis=0), np.maximum(z.std(axis=0), 1e-5)
    x, tx = (z-mean)/std, (test_z-mean)/std
    w = day_weights(b.data.iloc[rows])
    scores = pd.read_parquet(OUT / "predictions" / f"gru_60s_{suffix}.parquet")
    heads = {}
    for side in SIDES:
        y = labels[f"net_{side}"].iloc[rows].to_numpy(float)
        for kind, mask, target in (("gain", y > 0, y), ("loss", y <= 0, -y)):
            baseline = source["constants"][side][kind]
            count = int(mask.sum())
            if count < 160:
                heads[f"{kind}_{side}"] = dict(constant=baseline, samples=count)
                continue
            model = Ridge(alpha=1000.)
            sw = w[mask]/w[mask].mean()
            model.fit(x[mask], target[mask]-baseline, sample_weight=sw)
            shrink = count/(count+500.)
            upper = max(1., 2.*float(np.quantile(target[mask], .99)))
            scores[f"{kind}_{side}"] = np.clip(baseline+shrink*model.predict(tx), 0, upper)
            heads[f"{kind}_{side}"] = dict(model=model, baseline=baseline, shrink=shrink, upper=upper, samples=count)
    bundle = dict(kind="payoff", source=f"models/gru_60s_{suffix}.joblib", heads=heads,
                  mean=mean, std=std, training_rows=source["training_rows"], constants=source["constants"],
                  last_decision_ns=source["last_decision_ns"], last_exit_ns=source["last_exit_ns"], next_ns=source["next_ns"])
    return save_checkpoint(stem, bundle, compose(scores), start)


def extend_early(stride):
    for day in DATES[2:4]:
        train(day)
    return ["gru_60s_payoff"]


def extend_final(stride):
    train("final")
