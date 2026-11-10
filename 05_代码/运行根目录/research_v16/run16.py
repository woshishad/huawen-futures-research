"""Freeze early choices before final fitting/scoring; preregister all extensions."""

from common16 import *
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import multiprocessing
import subprocess


def plan_experiment():
    for name in ("models", "predictions", "adjusted", "calibration", "checkpoints", "trades"):
        (OUT / name).mkdir(parents=True, exist_ok=True)
    LOG.mkdir(parents=True, exist_ok=True)
    DOC.mkdir(parents=True, exist_ok=True)
    path = OUT / "plan.json"
    if path.exists():
        plan = read(path)
        for name, expected in {**plan["inputs"], **plan["code"]}.items():
            assert digest(ROOT / name) == expected, name
        return plan
    import torch
    names = ["output_v15/factors.npy", "output_v15/metadata.parquet", "output_v15/prepared.json",
             "output_v11/stage4/labels_take2_stop10.parquet"]
    protected = {}
    for version in (11, 12, 13, 14, 15):
        manifest = ROOT / f"output_v{version}/本轮最终清单.json"
        protected[str(manifest.relative_to(ROOT))] = digest(manifest)
    plan = dict(version="v16", folds=FOLDS, features=FEATURES, neural=NEURAL,
                tree_strides=[8, 1], neural_windows=[0, 60], thresholds=[0., .5, 1.],
                sampling_selection="17/18 payoff lift mean - 0.25 sample std; ties choose 8 seconds",
                extension_gate="BOTH early days: 60s payoff lift >= 1.10 * max(tree, GRU0); historical-tail mean > tree on 18",
                optional_extensions="120s and conditional payoff only after extension gate passes; freeze before final",
                trade_gate="17 and 18 each >=5 trades, positive net, no unresolved positions; thresholds chosen on 17 only",
                label="take2_stop10; exit order at decision+8s unless earlier causal trigger",
                fixed8_reference="same anchors, same delayed executable entry/exit; diagnostics only",
                scope="v15 common complete-120-second domain; no label-based signal filtering",
                fees=asdict(FEES), execution=asdict(EX), independent_unseen=False,
                resources=dict(cpu_workers=2, threads_per_tree=8, neural_cpu_threads=2,
                               gpu=torch.cuda.get_device_name(0), gpu_batch=NEURAL["batch"],
                               torch=torch.__version__, cuda=torch.version.cuda, total_cpu=os.cpu_count()),
                inputs={name: digest(ROOT / name) for name in names}, protected=protected,
                code={str(p.relative_to(ROOT)): digest(p) for p in SOURCE.glob("*.py")
                      if p.name in ("common16.py", "tree16.py", "neural16.py", "run16.py", "payoff16.py")})
    dump(path, plan)
    dump(OUT / "hardware.json", dict(cpu=subprocess.check_output(["lscpu"], text=True),
         gpu=subprocess.check_output(["nvidia-smi"], text=True), meminfo=Path("/proc/meminfo").read_text()))
    return plan


def tree_task(stride, suffix):
    from tree16 import train
    return train(stride, suffix, threads=8)


def trees(tasks):
    with ProcessPoolExecutor(max_workers=2, max_tasks_per_child=1,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(tree_task, stride, suffix) for stride, suffix in tasks]
        for future in as_completed(futures):
            print("TREE DONE", future.result()["id"], flush=True)


def adjusted(name, suffix, labels):
    earlier = [day for day in DATES[2:4] if suffix == "final" or day < suffix]
    history = [pd.read_parquet(OUT / "predictions" / f"{name}_{day}.parquet") for day in earlier]
    cal = calibrator(pd.concat(history, ignore_index=True), labels) if history else None
    raw = pd.read_parquet(OUT / "predictions" / f"{name}_{suffix}.parquet")
    s = apply_calibration(raw, cal)
    joblib.dump(cal, OUT / "calibration" / f"{name}_{suffix}.joblib")
    s.to_parquet(OUT / "adjusted" / f"{name}_{suffix}.parquet", index=False)
    return s


def past_tail(name, suffix, scores, labels):
    earlier = [day for day in DATES[2:4] if suffix == "final" or day < suffix]
    if not earlier:
        return dict(tail_threshold=None, tail_samples=0, tail_mean=None, tail_profit_rate=None)
    history = pd.concat([pd.read_parquet(OUT / "adjusted" / f"{name}_{day}.parquet") for day in earlier], ignore_index=True)
    history, _ = valid_scores(history, labels)
    threshold = float(history[["pred_long", "pred_short"]].max(axis=1).quantile(.99))
    s, lab = valid_scores(scores, labels)
    p = s[["pred_long", "pred_short"]].to_numpy()
    y = lab[["net_long", "net_short"]].to_numpy()
    side, best = p.argmax(axis=1), p.max(axis=1)
    picked = y[np.arange(len(y)), side][best > threshold]
    return dict(tail_threshold=threshold, tail_samples=len(picked),
                tail_mean=float(picked.mean()) if len(picked) else None,
                tail_profit_rate=float((picked > 0).mean()) if len(picked) else None)


def metric(name, phase, s, lab, **extra):
    result = dict(model=name, phase=phase, **score_metrics(s, lab), **extra)
    result["payoff_lift"] = result["payoff_ap"] / result["payoff_base"]
    return result


def early_metrics(names, labels):
    records = []
    for name in names:
        for day in DATES[2:4]:
            s = adjusted(name, day, labels)
            records.append(metric(name, day, s, labels, **past_tail(name, day, s, labels)))
    return pd.DataFrame(records)


def rank_metrics(frame):
    r = frame.groupby("model").payoff_lift.agg(["mean", "std"]).reset_index()
    r["selection_score"] = r["mean"] - .25*r["std"].fillna(0)
    return r.sort_values(["selection_score", "model"], ascending=[False, False], kind="stable")


def select_sampling(labels):
    path = OUT / "sampling_selection.json"
    if path.exists():
        return read(path)
    early = early_metrics(["cat_s8", "cat_s1"], labels)
    rank = rank_metrics(early)
    chosen = int(str(rank.iloc[0].model).removeprefix("cat_s"))
    result = dict(stride=chosen, rank=rank.to_dict("records"), rule=read(OUT / "plan.json")["sampling_selection"])
    csv(OUT / "采样早期对照.csv", early)
    dump(path, result)
    print("SAMPLING FROZEN", result, flush=True)
    return result


def extension_decision(early, stride):
    checks = []
    for day in DATES[2:4]:
        table = early[early.phase == day].set_index("model")
        seq, current, tree = table.loc["gru_60s"], table.loc["gru_0s"], table.loc[f"cat_s{stride}"]
        payoff_ok = seq.payoff_lift >= 1.10*max(current.payoff_lift, tree.payoff_lift)
        tail_ok = (day == DATES[2] or (pd.notna(seq.tail_mean) and pd.notna(tree.tail_mean) and seq.tail_mean > tree.tail_mean))
        checks.append(dict(day=day, payoff_ok=bool(payoff_ok), historical_tail_ok=bool(tail_ok),
                           seq_lift=float(seq.payoff_lift), tree_lift=float(tree.payoff_lift), current_lift=float(current.payoff_lift)))
    return dict(allowed=all(c["payoff_ok"] and c["historical_tail_ok"] for c in checks), checks=checks)


def choose_policy(name, labels):
    s17 = pd.read_parquet(OUT / "adjusted" / f"{name}_{DATES[2]}.parquet")
    grid = []
    for threshold in (0., .5, 1.):
        t, a = simulate(s17, labels, threshold)
        grid.append(dict(threshold=threshold, **statistics(t, a)))
    active = [g for g in grid if g["trades"] >= 5 and g["unresolved_positions"] == 0]
    chosen = max(active, key=lambda g: (g["utility"], -g["threshold"])) if active else grid[0]
    s18 = pd.read_parquet(OUT / "adjusted" / f"{name}_{DATES[3]}.parquet")
    t, a = simulate(s18, labels, chosen["threshold"])
    check = statistics(t, a)
    approved = (chosen["trades"] >= 5 and check["trades"] >= 5 and chosen["net_cny"] > 0 and check["net_cny"] > 0
                and chosen["unresolved_positions"] == 0 and check["unresolved_positions"] == 0)
    return dict(model=name, threshold=chosen["threshold"], approved=bool(approved), grid17=grid, check18=check)


def freeze(names, labels, extension):
    path = OUT / "frozen_selection.json"
    if path.exists():
        return read(path)
    early = early_metrics(names, labels)
    rank = rank_metrics(early)
    choices = [choose_policy(name, labels) for name in names]
    result = dict(candidate=str(rank.iloc[0].model), rank=rank.to_dict("records"), choices=choices,
                  extension=extension, models=names, independent_unseen=False,
                  production_policy="cash" if not any(c["approved"] for c in choices) else "需核验获批候选")
    csv(OUT / "早期预测指标.csv", early)
    dump(path, result)
    print("FINAL SELECTION FROZEN", result["candidate"], flush=True)
    return result


def evaluate(selection, labels):
    metrics, strategies, daily, sides = [], [], [], []
    for choice in selection["choices"]:
        name = choice["model"]
        for suffix in [*DATES[2:4], "final"]:
            s = adjusted(name, suffix, labels)
            groups = [(suffix, s)] + (list(s.groupby("trade_date", sort=True)) if suffix == "final" else [])
            for phase, group in groups:
                metrics.append(metric(name, phase, group, labels, **past_tail(name, suffix, group, labels)))
                valid, lab = valid_scores(group, labels)
                for side in SIDES:
                    p, truth = valid[f"pred_{side}"], lab[f"net_{side}"]
                    sides.append(dict(model=name, phase=phase, side=side, samples=len(valid),
                                      true_profit=int((truth > 0).sum()), positive_predictions=int((p > 0).sum()),
                                      max_prediction=float(p.max()), mean_prediction=float(p.mean()), mean_label=float(truth.mean()),
                                      preferred=int((valid.pred_long >= valid.pred_short).sum()) if side == "long" else int((valid.pred_short > valid.pred_long).sum())))
            trades, audit = simulate(s, labels, choice["threshold"])
            csv(OUT / "trades" / f"{name}_{suffix}.csv", trades)
            dump(OUT / "trades" / f"{name}_{suffix}.json", audit)
            strategies.append(dict(model=name, phase=suffix, threshold=choice["threshold"], approved=choice["approved"], **statistics(trades, audit)))
            if suffix == "final":
                for day in DATES[4:]:
                    g = trades[trades.trade_date == day]
                    daily.append(dict(model=name, date=day, trades=len(g), net_cny=float(g.net_cny.sum()),
                                      long_trades=int((g.direction == 1).sum()), short_trades=int((g.direction == -1).sum()), wins=int((g.net_cny > 0).sum())))
    csv(OUT / "预测指标.csv", pd.DataFrame(metrics))
    csv(OUT / "多空诊断.csv", pd.DataFrame(sides))
    csv(OUT / "策略结果.csv", pd.DataFrame(strategies))
    csv(OUT / "逐日策略.csv", pd.DataFrame(daily))
    dump(OUT / "training_complete.json", dict(completed=True, selection_hash=digest(OUT / "frozen_selection.json"),
          final_prediction_metrics=[r for r in metrics if r["phase"] == "final"],
          final_strategies=[r for r in strategies if r["phase"] == "final"], independent_unseen=False))
    print(pd.DataFrame(metrics).query("phase=='final'")[["model", "event_ap", "payoff_lift", "max_net", "positive_predictions"]].to_string(index=False), flush=True)
    print(pd.DataFrame(strategies).query("phase=='final'")[["model", "trades", "net_cny", "approved"]].to_string(index=False), flush=True)


def main():
    from neural16 import train as neural_train
    plan_experiment()
    labels = load_labels()
    trees([(stride, suffix) for stride in (8, 1) for suffix in DATES[2:4]])
    stride = select_sampling(labels)["stride"]
    for seconds in (0, 60):
        for suffix in DATES[2:4]:
            neural_train(seconds, stride, suffix)
    names = ["cat_s8", "cat_s1", "gru_0s", "gru_60s"]
    extension = extension_decision(early_metrics(names, labels), stride)
    dump(OUT / "extension_decision.json", extension)
    print("EXTENSION GATE", extension, flush=True)
    if extension["allowed"]:
        for suffix in DATES[2:4]:
            neural_train(120, stride, suffix)
        names.append("gru_120s")
        from payoff16 import extend_early
        names += extend_early(stride)
    selection = freeze(names, labels, extension)
    trees([(s, "final") for s in (8, 1)])
    for seconds in (0, 60) + ((120,) if extension["allowed"] else ()):
        neural_train(seconds, stride, "final")
    if extension["allowed"]:
        from payoff16 import extend_final
        extend_final(stride)
    evaluate(selection, labels)


if __name__ == "__main__":
    main()
