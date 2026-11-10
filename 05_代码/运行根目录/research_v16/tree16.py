"""Paired current-factor CatBoost models with one/eight-second anchors."""

from common16 import *
from model14 import classifier
import time


def infer(bundle, b, rows):
    x = b.matrix(rows, 0)
    models = bundle["models"]
    s = b.data.iloc[rows][META].copy().reset_index(drop=True)
    s["p_fill"] = value(models["fill"], x, True)
    for side in SIDES:
        s[f"p_{side}"] = value(models[side], x, True)
        s[f"gain_{side}"] = bundle["constants"][side]["gain"]
        s[f"loss_{side}"] = bundle["constants"][side]["loss"]
    return compose(s)


def train(stride, suffix, threads=8):
    stem = f"cat_s{stride}_{suffix}"
    previous = cached(stem)
    if previous:
        return previous
    start = time.monotonic()
    b, lab, ready = context()
    rows, test, next_ns = fold_rows(b, lab, ready, suffix, stride)
    x = b.matrix(rows, 0)
    w = day_weights(b.data.iloc[rows])
    fill = lab.filled.iloc[rows].to_numpy(bool)
    models = {"fill": classifier("cat", x, fill.astype(int), w, threads=threads)}
    for side in SIDES:
        y = (lab[f"net_{side}"].iloc[rows].to_numpy() > 0).astype(int)
        models[side] = classifier("cat", x, y, w*fill, threads=threads)
    bundle = dict(kind="cat", stride=stride, seconds=0, models=models, features=FEATURES,
                  training_rows=rows, constants=constants(b.data, lab, rows),
                  **boundaries(b, lab, rows, next_ns))
    result = save_checkpoint(stem, bundle, infer(bundle, b, test), start, threads=threads)
    print(f"TREE {stem}: rows={len(rows)}, seconds={result['elapsed_seconds']:.1f}", flush=True)
    return result
