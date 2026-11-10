"""Prepare aligned OOF inputs; state thresholds are fitted before each base fold."""

from common18 import *
from dataclasses import asdict
import subprocess
import time


def freeze_plan():
    for folder in (OUT, DOC, LOG, OUT / "models", OUT / "predictions", OUT / "checkpoints", OUT / "trades"):
        folder.mkdir(parents=True, exist_ok=True)
    path = OUT / "plan.json"
    if path.exists():
        plan = read(path)
        for name, expected in plan["inputs"].items():
            assert digest(WORKSPACE / name) == expected, name
        code = dict(plan["code"])
        amendment_path = OUT / "runtime_amendment.json"
        if amendment_path.exists():
            amendment = read(amendment_path)
            assert amendment["original_plan_hash"] == digest(path)
            code.update(amendment["code_overrides"])
        for name, expected in code.items():
            assert digest(SOURCE / name) == expected, name
        return plan
    files = [ROOT / "output_v15/factors.npy", ROOT / "output_v15/metadata.parquet",
             ROOT / "output_v11/stage4/labels_take2_stop10.parquet", ROOT / OLD["books_path"],
             PROFILE / "机会画像样本.parquet"]
    files += [BASE / "adjusted" / f"{base}_{phase}.parquet" for base in ("cat_s8", "gru_60s") for phase in (*DATES[2:4], "final")]
    plan = dict(version="v18", seed=SEED, policies=POLICIES, models=MODELS,
                base_models=["cat_s8", "gru_60s"], rule_factors=FACTOR_NAMES,
                rule="training q10/q90 on 120s momentum, VWAP, 180s trend; OR state AND current momentum1/OFI1 reversal; no future entry or opportunity filters",
                thresholds="refit from causal base-fold training dates only; no reuse of v17 numeric cutoffs",
                meta_folds=[dict(train=DATES[2:3], test=DATES[3:4], phase=DATES[3]),
                            dict(train=DATES[2:4], test=DATES[4:], phase="final")],
                anchors="first known-eligible decision per session/1s bucket; completed actual labels before next day; day-balanced 8s-block weights",
                targets="direct executed net ticks (includes cancelled zero); executed profit probability; separate strict8 opportunity probability",
                linear=dict(ridge_alpha=100., logistic_C=.02, max_iter=1000),
                cat=dict(iterations=180, depth=3, learning_rate=.035, l2_leaf_reg=40., threads=5),
                selection="freeze highest June18 payoff AP lift among six learned model/policy pairs before final fit; threshold fixed zero; no deployment approval from one validation day",
                comparisons=["cat", "gru", "half", "cat_gate", "gru_gate", "half_gate", *MODELS],
                limitations="all seven dates and factor families previously inspected; temporal numeric fitting does not restore unseen status",
                independent_unseen=False, production_policy="cash", fees=asdict(FEES), execution=asdict(EX),
                resources=dict(workers=3, threads_per_worker=5, cpu_count=os.cpu_count(), gpu="reuse frozen 60s GRU predictions; no new GPU model"),
                inputs={str(p.relative_to(WORKSPACE)): digest(p) for p in files},
                protected={str(p.relative_to(WORKSPACE)): digest(p) for p in (BASE / "本轮最终清单.json", PROFILE / "本轮最终清单.json")},
                code={p.name: digest(p) for p in SOURCE.glob("*.py")})
    dump(path, plan)
    dump(OUT / "hardware.json", dict(cpu=subprocess.check_output(["lscpu"], text=True),
         gpu=subprocess.check_output(["nvidia-smi"], text=True), meminfo=Path("/proc/meminfo").read_text()))
    return plan


def prepare():
    freeze_plan()
    if (OUT / "prepared.json").exists():
        prepared = read(OUT / "prepared.json")
        for name, expected in prepared["files"].items():
            assert digest(OUT / name) == expected, name
        return
    started = time.monotonic()
    b, old_labels, ready = context()
    parts, fit_records = [], []
    for phase, days in ((*[(day, DATES[:i]) for i, day in enumerate(DATES[2:4], 2)], ("final", DATES[:4]))):
        cat = pd.read_parquet(BASE / "adjusted" / f"cat_s8_{phase}.parquet")
        gru = pd.read_parquet(BASE / "adjusted" / f"gru_60s_{phase}.parquet")
        np.testing.assert_array_equal(cat.ts_ns, gru.ts_ns)
        ix = pd.Index(b.times).get_indexer(cat.ts_ns)
        assert (ix >= 0).all() and ready[ix].all()
        past = np.flatnonzero(b.data.trade_date.isin(days).to_numpy() & ready & eligible(b.data).to_numpy())
        assert int(b.times[past].max()) < int(cat.ts_ns.min())
        thresholds = {f: np.quantile(b.values[past, FEATURES.index(f)], [.1, .9]).tolist() for f in STATE_FACTORS}
        raw = pd.DataFrame(np.asarray(b.values[ix])[:, [FEATURES.index(f) for f in FACTOR_NAMES]], columns=FACTOR_NAMES)
        features = rule_features(raw, thresholds)
        frame = pd.concat([cat[META].reset_index(drop=True), features], axis=1)
        frame["factor_row"] = ix
        for base, scores in (("cat", cat), ("gru", gru)):
            for field in BASE_FIELDS:
                frame[f"{base}_{field}"] = scores[field].to_numpy()
        parts.append(frame)
        fit_records.append(dict(phase=phase, dates=days, last_ns=int(b.times[past].max()), next_ns=int(cat.ts_ns.min()), thresholds=thresholds))
    frame = pd.concat(parts, ignore_index=True).sort_values("ts_ns").reset_index(drop=True)
    assert frame.ts_ns.is_unique
    frame.to_parquet(OUT / "模型输入.parquet", index=False)
    dump(OUT / "状态阈值.json", fit_records)
    old_labels.set_index("ts_ns").loc[frame.ts_ns].reset_index().to_parquet(OUT / "labels_take2.parquet", index=False)
    books = joblib.load(ROOT / OLD["books_path"])
    new_labels = outcomes(frame[META], books, POLICIES["take02"])
    new_labels.to_parquet(OUT / "labels_take02.parquet", index=False)
    source = pd.read_parquet(PROFILE / "机会画像样本.parquet").set_index("ts_ns")
    opportunity = source.reindex(frame.ts_ns)[["label_resolved", "opportunity_long", "opportunity_short"]].copy()
    opportunity = opportunity.fillna(False).infer_objects(copy=False).reset_index()
    opportunity.to_parquet(OUT / "机会标签.parquet", index=False)
    records = []
    for policy in POLICIES:
        lab = labels_for(policy)
        for day in DATES[2:]:
            for side in SIDES:
                mask = frame.trade_date.eq(day) & eligible(frame) & np.isfinite(lab[f"net_{side}"])
                y = lab.loc[mask, f"net_{side}"]
                records.append(dict(policy=policy, date=day, side=side, samples=int(mask.sum()), positives=int((y > 0).sum()),
                                    mean_net=float(y.mean()), mean_profit=float(y[y > 0].mean())))
    csv(OUT / "退出标签对照.csv", pd.DataFrame(records))
    outputs = ["模型输入.parquet", "状态阈值.json", "labels_take2.parquet", "labels_take02.parquet", "机会标签.parquet", "退出标签对照.csv"]
    dump(OUT / "prepared.json", dict(rows=len(frame), base_input_features=design(frame.iloc[:1], False).shape[1],
         rule_input_features=design(frame.iloc[:1], True).shape[1], seconds=time.monotonic()-started,
         files={p: digest(OUT / p) for p in outputs}, independent_unseen=False))
    print("PREPARED", read(OUT / "prepared.json"), flush=True)


if __name__ == "__main__":
    prepare()
