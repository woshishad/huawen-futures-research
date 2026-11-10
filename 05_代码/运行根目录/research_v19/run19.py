"""Freeze limited comparisons, then fit and evaluate temporal phases."""

from common19 import *
from model19 import train
from common18 import base_scores
from run18 import measure
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import multiprocessing
import subprocess
import os


def freeze():
    for folder in (OUT, DOC, LOG, OUT / "models", OUT / "predictions", OUT / "checkpoints", OUT / "trades"):
        folder.mkdir(parents=True, exist_ok=True)
    path = OUT / "plan.json"
    if path.exists():
        plan = read(path)
        for name, h in plan["code"].items():
            assert digest(SOURCE / name) == h, name
        for name, h in plan["inputs"].items():
            assert digest(WORKSPACE / name) == h, name
        return plan
    manifests = [WORKSPACE / f"04_实验结果/{folder}/{name}" for folder, name in (
        ("v16", "本轮最终清单.json"), ("v17_盈利机会画像", "本轮最终清单.json"),
        ("v18_规则模型融合", "本轮最终清单.json"), ("v18_改进诊断", "归档清单.json"))]
    protected = {}
    for manifest in manifests:
        protected[str(manifest.relative_to(WORKSPACE))] = digest(manifest)
        for name, h in read(manifest).items():
            assert digest(WORKSPACE / name) == h, name
            protected[name] = h
    inputs = [PREVIOUS / name for name in ("模型输入.parquet", "labels_take2.parquet", "机会标签.parquet")]
    inputs += [BASE / "predictions" / f"{base}_{phase}.parquet" for base in ("cat_s8", "gru_60s") for phase in (*DATES[2:4], "final")]
    inputs += [ROOT / OLD["books_path"]]
    plan = dict(version="v19", seed=SEED, configs=CONFIGS, comparisons=COMPARISONS,
        policy=POLICY, deadline_seconds=8, execution=asdict(EX), fees=asdict(FEES), threshold=0.,
        folds=[dict(train=DATES[2:3], test=DATES[3:4]), dict(train=DATES[2:4], test=DATES[4:])],
        anchors="same v18 causal one-second anchors, day-balanced eight-second block weights; actual exit/occupied timestamp purge",
        A="six adjusted-score inputs vs frozen v18 19-input stack_base; same Ridge100 and liblinear C.02",
        B="six raw-score inputs vs A; identical training method/scaling; no magnitude or derived-return input",
        C="70% earliest historical anchors fit; latest30% calibrate; purge10s plus actual resolution before calibration; constrained logistic C.02, same-side coefficients>=0; clip to FIT min/max before inference; StandardScaler FIT only",
        calibration="conditional-on-fill profit probabilities plus fill; slope fixed1, offset bounded[-1.5,1.5], penalty20; temporal holdout only",
        magnitudes="fit-only conditional net gain/loss means, spread<=1 or >1; shrink toward global using episode_count/(episode_count+50); episodes are descriptive not independent",
        C_control="C_direct reuses exact C heads, fit/calibration data and bounded inputs; only final net score differs from C_ev",
        D="C_ev plus seven frozen causal factor inputs to probability heads; same spread-only magnitude tables; no rule hard gate",
        rules=RULES, rank_threshold="99th percentile each direction of SAME frozen model on historical temporal calibration rows, diagnostic only; no ranking on test to set thresholds",
        stress=["latency500ms", "one extra tick EACH side", "extra round-trip fee40"],
        selection="all predeclared contrasts retained as research; no parameter search, no new policy selection by final outcome; production cash",
        promotion="active profit needs net-positive trades across>=2 evaluation dates plus nonnegative aggregate stress results; zero trades never passes; all seven dates already researched",
        independent_unseen=False, production_policy="cash", resources=dict(workers=3, threads_per_worker=5, cpu_count=os.cpu_count(), gpu="reuse full60s GRU"),
        code={p.name: digest(p) for p in SOURCE.glob("*.py")},
        inputs={str(p.relative_to(WORKSPACE)): digest(p) for p in inputs}, protected=protected)
    dump(path, plan)
    dump(OUT / "hardware.json", dict(cpu=subprocess.check_output(["lscpu"], text=True),
         gpu=subprocess.check_output(["nvidia-smi"], text=True), memory=Path("/proc/meminfo").read_text()))
    return plan


def predictions(name, phase, frame):
    if name in ("cat", "gru"):
        days = DATES[3:4] if phase == DATES[3] else DATES[4:]
        return base_scores(frame[frame.trade_date.isin(days)], name)
    if name in ("stack_base", "stack_rules"):
        return pd.read_parquet(PREVIOUS / "predictions" / f"{name}_take2_{phase}.parquet")
    stem = {"C_direct": "C_stable", "C_ev": "C_stable", "D_ev": "D_rules"}.get(name, name)
    scores = pd.read_parquet(OUT / "predictions" / f"{stem}_{phase}.parquet")
    if name == "C_direct":
        for side in SIDES:
            scores[f"pred_{side}"] = scores[f"direct_{side}"]
    return scores


def evaluate(phase):
    frame, labels = load_frame(), load_labels()
    opportunity = pd.read_parquet(PREVIOUS / "机会标签.parquet")
    metrics, strategies, daily, sides, bins = [], [], [], [], []
    from sklearn.metrics import average_precision_score
    for name in COMPARISONS:
        scores = predictions(name, phase, frame)
        metrics.append(measure(name, "take2", phase, scores, labels, opportunity))
        trades, audit = simulate(scores, labels, 0.)
        csv(OUT / "trades" / f"{name}_{phase}.csv", trades)
        dump(OUT / "trades" / f"{name}_{phase}.json", audit)
        strategies.append(dict(model=name, phase=phase, **statistics(trades, audit)))
        for day, group in scores.groupby("trade_date", sort=True):
            r = measure(name, "take2", day, group, labels, opportunity)
            t = trades[trades.trade_date.eq(day)]
            r.update(trades=len(t), net_cny=float(t.net_cny.sum()), wins=int(t.net_cny.gt(0).sum()))
            daily.append(r)
        lab = labels.set_index("ts_ns").loc[scores.ts_ns].reset_index(drop=True)
        valid = eligible(scores).to_numpy() & np.isfinite(lab[["net_long", "net_short"]]).all(axis=1).to_numpy()
        for side, sign in (("long", 1), ("short", -1)):
            y, p, net = [f[col].to_numpy(float) for f, col in ((lab, f"net_{side}"), (scores, f"event_{side}"), (scores, f"pred_{side}"))]
            positive = valid & (net > 0)
            t = trades[trades.direction.eq(sign)]
            sides.append(dict(model=name, phase=phase, side=side, samples=int(valid.sum()),
                event_ap=float(average_precision_score(y[valid] > 0, p[valid])),
                positive_predictions=int(positive.sum()), positive_episodes=episode_count(scores, positive),
                mean_positive_prediction=float(net[positive].mean()) if positive.any() else None,
                mean_positive_actual=float(y[positive].mean()) if positive.any() else None,
                max_prediction=float(net[valid].max()), trades=len(t), net_cny=float(t.net_cny.sum()),
                outside_on_positive=int(scores.loc[positive, f"outside_{side}"].sum()) if f"outside_{side}" in scores else None))
            for lo, hi in ((0., .01), (.01, .05), (.05, .2), (.2, .5), (.5, 1.000001)):
                mask = valid & (p >= lo) & (p < hi)
                if mask.any():
                    bins.append(dict(model=name, phase=phase, side=side, low=lo, high=hi, samples=int(mask.sum()),
                        episodes=episode_count(scores, mask), predicted=float(p[mask].mean()),
                        actual=float((y[mask] > 0).mean()), actual_net=float(y[mask].mean())))
    for label, records in (("预测指标", metrics), ("策略结果", strategies), ("逐日结果", daily), ("多空诊断", sides), ("概率可靠性", bins)):
        csv(OUT / f"{label}_{phase}.csv", pd.DataFrame(records))
    print(pd.DataFrame(metrics)[["model", "event_ap", "payoff_lift", "positive_predictions", "net_rmse"]].to_string(index=False), flush=True)
    print(pd.DataFrame(strategies)[["model", "trades", "net_cny", "mtm_drawdown"]].to_string(index=False), flush=True)


def main():
    freeze()
    for phase in (DATES[3], "final"):
        with ProcessPoolExecutor(max_workers=3, max_tasks_per_child=1, mp_context=multiprocessing.get_context("spawn")) as pool:
            tasks = [pool.submit(train, name, phase) for name in CONFIGS]
            for future in as_completed(tasks):
                print("COMPLETE", future.result()["id"], flush=True)
        evaluate(phase)
        if phase == DATES[3]:
            dump(OUT / "early_review.json", dict(policy="cash", no_selection_change=True,
                 metrics_hash=digest(OUT / f"预测指标_{phase}.csv"), plan_hash=digest(OUT / "plan.json")))
    records = [read(p) for p in sorted((OUT / "checkpoints").glob("*.json"))]
    csv(OUT / "资源与耗时.csv", pd.DataFrame([{k: v for k, v in r.items() if k not in ("counts", "files")} for r in records]))
    dump(OUT / "complete.json", dict(completed=True, model_bundles=len(records), independent_unseen=False))


if __name__ == "__main__":
    main()
