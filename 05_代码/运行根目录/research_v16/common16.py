"""Shared inputs and predeclared comparisons for the v16 experiment."""

from pathlib import Path
import sys
import os

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
sys.path.insert(0, str(ROOT / "research_v15"))
from common15 import (DATES, META, SIDES, TICK, TICK_VALUE, FEES, EX, FOLDS,
                      FEATURES, eligible, read, dump, digest, csv, np, pd, joblib,
                      load_labels)
from sequence15 import load_builder, training_rows
from model11 import compose, calibrator, apply_calibration, value
from execution11 import simulate, outcomes, POLICIES
from policy_v10 import statistics
from run12 import score_metrics
from common11 import OLD

OUT = WORKSPACE / "04_实验结果/v16"
DOC = WORKSPACE / "02_研究文档/v16"
LOG = WORKSPACE / "06_运行日志/v16"
SOURCE = Path(__file__).parent
SEED = 20260918
NEURAL = dict(projection=32, hidden=32, batch=1024, epochs=12, patience=3,
              learning_rate=0.0006, weight_decay=0.03, positive_weight_cap=20.)


def context():
    b, labels = load_builder(), load_labels()
    np.testing.assert_array_equal(b.data.ts_ns, labels.ts_ns)
    ready = b.indices[60][3] & b.indices[120][3]
    return b, labels, ready


def fold_rows(b, labels, ready, suffix, stride):
    days, valid, _ = next(f for f in FOLDS if f[2] == suffix)
    next_ns = int(b.data.loc[b.data.trade_date.isin(valid), "ts_ns"].min())
    train = training_rows(b.data, labels, ready, days, next_ns, stride_seconds=stride)
    test = np.flatnonzero(b.data.trade_date.isin(valid).to_numpy() & ready)
    return train, test, next_ns


def day_weights(data):
    w = 1. / data.trade_date.map(data.trade_date.value_counts()).to_numpy(float)
    return w / w.mean()


def constants(data, labels, rows):
    lab = labels.iloc[rows]
    w = day_weights(data.iloc[rows])
    fill = lab.filled.to_numpy(bool)
    result = {}
    for side in SIDES:
        y = lab[f"net_{side}"].to_numpy(float)
        good, bad = fill & (y > 0), fill & (y <= 0)
        result[side] = dict(gain=float(np.average(y[good], weights=w[good])) if good.any() else 0.,
                            loss=float(np.average(-y[bad], weights=w[bad])) if bad.any() else 0.,
                            positive=int(good.sum()), negative=int(bad.sum()))
    return result


def save_checkpoint(stem, bundle, scores, started, **extra):
    import time
    import resource
    joblib.dump(bundle, OUT / "models" / f"{stem}.joblib")
    scores.to_parquet(OUT / "predictions" / f"{stem}.parquet", index=False)
    record = dict(id=stem, elapsed_seconds=time.monotonic()-started,
                  peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
                  training_rows=len(bundle["training_rows"]), prediction_rows=len(scores),
                  counts=bundle["constants"], last_decision_ns=bundle["last_decision_ns"],
                  last_exit_ns=bundle["last_exit_ns"], next_ns=bundle["next_ns"],
                  plan_hash=digest(OUT / "plan.json"), **extra)
    record["files"] = {f"{folder}/{stem}.{ext}": digest(OUT / folder / f"{stem}.{ext}")
                       for folder, ext in (("models", "joblib"), ("predictions", "parquet"))}
    dump(OUT / "checkpoints" / f"{stem}.json", record)
    return record


def cached(stem):
    path = OUT / "checkpoints" / f"{stem}.json"
    if not path.exists():
        return None
    r = read(path)
    assert r["plan_hash"] == digest(OUT / "plan.json")
    for name, expected in r["files"].items():
        assert digest(OUT / name) == expected, name
    return r


def boundaries(b, labels, rows, next_ns):
    exits = labels.iloc[rows][["exit_long", "exit_short"]].max(axis=1).fillna(0)
    result = dict(last_decision_ns=int(b.data.ts_ns.iloc[rows].max()),
                  last_exit_ns=int(exits.max()), next_ns=int(next_ns))
    assert result["last_decision_ns"] + 10_000_000_000 < next_ns
    assert result["last_exit_ns"] < next_ns
    return result


def valid_scores(scores, labels):
    lab = labels.set_index("ts_ns").loc[scores.ts_ns]
    mask = eligible(scores).to_numpy() & np.isfinite(lab[["net_long", "net_short"]]).all(axis=1).to_numpy()
    return scores.loc[mask].reset_index(drop=True), lab.loc[mask].reset_index(drop=True)
