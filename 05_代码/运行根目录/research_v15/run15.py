"""完整438因子序列的有限前推实验，串行模型任务避免宽矩阵耗尽内存。"""

from common15 import *
from sequence15 import load_builder
from model15 import configurations, fit, predict, calibrator, apply_calibration
from run12 import score_metrics
from policy_v10 import statistics
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import multiprocessing
import time
import argparse


def plan_experiment():
    """训练前固定全因子白名单、抽锚与评估规则，旧版结果不覆盖。"""
    for folder in ("models", "predictions", "adjusted", "calibration", "checkpoints", "trades"):
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    path = OUT / "plan.json"
    if path.exists():
        plan = read(path)
        for name, expected in {**plan["inputs"], **plan["code"]}.items():
            assert digest(ROOT / name) == expected, name
        return plan
    inputs = ["output_v15/factors.npy", "output_v15/metadata.parquet", "output_v15/prepared.json",
              "output_v11/stage4/labels_take2_stop10.parquet", "output_v14/本轮最终清单.json"]
    plan = dict(configs=configurations(), features=FEATURES, channels=CHANNELS, capacity=CAPACITY,
                folds=FOLDS, workers=1, threads=12, train_anchor_seconds=8,
                dimensions=read(OUT / "prepared.json")["dimensions"],
                representation="每条历史快照全部438因子+age/gap/present，不追加只有当前才有的因子",
                prediction_sampling="每条完整因子窗口决策点", independent_unseen=False,
                shared_scope="完整120秒因子历史，每个时点均覆盖438因子且未跨异常/断流/缺行",
                selection="17/18日金额AP/基准均值减0.25标准差，每种窗口只选一模型进入后三日",
                thresholds=[0., .5, 1.], label="take2_stop10，决策后8秒到期", fees=asdict(FEES), execution=asdict(EX),
                early_model_folds=24, final_model_folds=3,
                inputs={name: digest(ROOT / name) for name in inputs},
                code={str(p.relative_to(ROOT)): digest(p) for p in Path(__file__).parent.glob("*.py")},
                reused_classifier_hash=digest(ROOT / "research_v14/model14.py"))
    dump(path, plan)
    return plan


def task(config, suffix):
    """每折独立进程释放本地训练库缓存，保存输入宽度与实际时间边界。"""
    stem = f"{config['id']}_{suffix}"
    checkpoint = OUT / "checkpoints" / f"{stem}.json"
    if checkpoint.exists():
        saved = read(checkpoint)
        assert saved["plan_hash"] == digest(OUT / "plan.json")
        for name, expected in saved["files"].items():
            assert digest(OUT / name) == expected, name
        return saved
    start = time.monotonic()
    builder, labels = load_builder(), load_labels()
    d = builder.data
    np.testing.assert_array_equal(d.ts_ns, labels.ts_ns)
    days, valid, _ = next(f for f in FOLDS if f[2] == suffix)
    first = int(d.loc[d.trade_date.isin(valid), "ts_ns"].min())
    print(f"开始 {stem}，每个时间步438因子，输入{builder.width(config['seconds'])}列", flush=True)
    b = fit(config, builder, labels, days, first, suffix)
    rows = np.flatnonzero(d.trade_date.isin(valid).to_numpy() & builder.indices[60][3] & builder.indices[120][3])
    scores = predict(b, builder, rows)
    joblib.dump(b, OUT / "models" / f"{stem}.joblib")
    scores.to_parquet(OUT / "predictions" / f"{stem}.parquet", index=False)
    import resource
    saved = dict(id=stem, training_rows=len(b["training_rows"]), prediction_rows=len(rows), dimensions=b["dimensions"],
                 factors_per_step=438, counts=b["counts"], seconds=time.monotonic() - start,
                 peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
                 last_decision_ns=b["last_decision_ns"], last_exit_ns=b["last_exit_ns"], next_ns=first,
                 plan_hash=digest(OUT / "plan.json"),
                 files={f"{folder}/{stem}.{ext}": digest(OUT / folder / f"{stem}.{ext}")
                        for folder, ext in (("models", "joblib"), ("predictions", "parquet"))})
    dump(checkpoint, saved)
    return saved


def train_tasks(tasks, title):
    """只有一个宽模型同时拟合，利用模型内部线程，不并发多份大矩阵。"""
    with ProcessPoolExecutor(max_workers=1, max_tasks_per_child=1,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(task, c, suffix) for c, suffix in tasks]
        for i, future in enumerate(futures, 1):
            r = future.result()
            print(f"{title} {i}/{len(tasks)} {r['id']}，{r['seconds']:.1f}秒，峰值RSS {r['peak_rss_gib']:.2f}GiB", flush=True)


def adjusted(name, suffix, labels):
    """当前折的校准只接收更早日的前推结果和已经完成的标签。"""
    earlier = [day for day in DATES[2:4] if suffix == "final" or day < suffix]
    history = [pd.read_parquet(OUT / "predictions" / f"{name}_{day}.parquet") for day in earlier]
    cal = calibrator(pd.concat(history, ignore_index=True), labels) if history else None
    raw = pd.read_parquet(OUT / "predictions" / f"{name}_{suffix}.parquet")
    result = apply_calibration(raw, cal)
    joblib.dump(cal, OUT / "calibration" / f"{name}_{suffix}.joblib")
    result.to_parquet(OUT / "adjusted" / f"{name}_{suffix}.parquet", index=False)
    return result


def record_strategy(name, suffix, scores, labels, threshold, approved):
    """沿用真实盘口与费用撮合，未获批方案只作诊断。"""
    trades, audit = simulate(scores, labels, threshold)
    csv(OUT / "trades" / f"{name}_{suffix}.csv", trades)
    dump(OUT / "trades" / f"{name}_{suffix}.json", audit)
    return dict(model=name, phase=suffix, threshold=threshold, approved=approved, **statistics(trades, audit))


def select(plan):
    """先按17/18日对照固定候选，不用最后三日反向选窗口或模型。"""
    if (OUT / "frozen_selection.json").exists():
        return read(OUT / "frozen_selection.json")
    lab = load_labels()
    metrics, results, choices = [], [], []
    for config in plan["configs"]:
        name = config["id"]
        scores = {day: adjusted(name, day, lab) for day in DATES[2:4]}
        for day, s in scores.items():
            metrics.append(dict(model=name, seconds=config["seconds"], phase=day, **score_metrics(s, lab)))
        grid = []
        for threshold in plan["thresholds"]:
            t, a = simulate(scores[DATES[2]], lab, threshold)
            grid.append(dict(threshold=threshold, **statistics(t, a)))
        active = [g for g in grid if g["trades"] >= 5 and g["unresolved_positions"] == 0]
        chosen = max(active, key=lambda g: (g["utility"], -g["threshold"])) if active else grid[0]
        t, a = simulate(scores[DATES[3]], lab, chosen["threshold"])
        check = statistics(t, a)
        approved = (chosen["trades"] >= 5 and check["trades"] >= 5 and chosen["net_cny"] > 0 and check["net_cny"] > 0
                    and chosen["unresolved_positions"] == 0 and check["unresolved_positions"] == 0)
        choices.append(dict(model=name, seconds=config["seconds"], threshold=chosen["threshold"], approved=bool(approved),
                            grid17=grid, check18=check))
        results += [record_strategy(name, day, s, lab, chosen["threshold"], bool(approved)) for day, s in scores.items()]
    early = pd.DataFrame(metrics)
    early["payoff_lift"] = early.payoff_ap / early.payoff_base
    rank = early.groupby(["seconds", "model"]).payoff_lift.agg(["mean", "std"]).reset_index()
    rank["selection_score"] = rank["mean"] - .25 * rank["std"]
    rank = rank.sort_values(["selection_score", "model"], ascending=[False, True], kind="stable")
    selected = rank.groupby("seconds", sort=True).head(1).model.tolist()
    freeze = dict(selected=selected, rank=rank.to_dict("records"), choices=choices, independent_unseen=False,
                  production_policy="cash" if not any(c["approved"] for c in choices if c["model"] in selected) else "需核验候选")
    csv(OUT / "早期预测指标.csv", early)
    csv(OUT / "早期策略回测.csv", pd.DataFrame(results))
    dump(OUT / "frozen_selection.json", freeze)
    print("冻结候选", selected, flush=True)
    return freeze


def evaluate(plan, selection):
    """在相同完整因子窗口上评估后三日，旧版分数只读作参考。"""
    lab = load_labels()
    metrics, results = [], []
    for config in plan["configs"]:
        name = config["id"]
        if name not in selection["selected"]:
            continue
        s = adjusted(name, "final", lab)
        choice = next(c for c in selection["choices"] if c["model"] == name)
        results.append(record_strategy(name, "final", s, lab, choice["threshold"], choice["approved"]))
        for phase, g in [("final", s)] + list(s.groupby("trade_date", sort=True)):
            metrics.append(dict(model=name, seconds=config["seconds"], phase=phase, **score_metrics(g, lab)))
    for name, source in (("v11_cat_reference", reference("final")),
                         ("v14_extra_current_reference", pd.read_parquet(ROOT / "output_v14/adjusted/extra_0s_final.parquet"))):
        old = source.set_index("ts_ns").loc[s.ts_ns].reset_index()
        for phase, g in [("final", old)] + list(old.groupby("trade_date", sort=True)):
            metrics.append(dict(model=name, seconds=-1, phase=phase, **score_metrics(g, lab)))
        results.append(record_strategy(name, "final", old, lab, 0., False))
    csv(OUT / "最终预测指标.csv", pd.DataFrame(metrics))
    csv(OUT / "最终策略回测.csv", pd.DataFrame(results))
    dump(OUT / "complete.json", dict(completed=True, early_model_folds=24, final_model_folds=3,
                                     selected=selection["selected"], production_policy=selection["production_policy"], independent_unseen=False))
    print(pd.DataFrame(metrics).query("phase=='final'")[["model", "event_ap", "payoff_ap", "max_net", "positive_predictions"]].to_string(index=False), flush=True)
    print(pd.DataFrame(results)[["model", "trades", "net_cny", "approved"]].to_string(index=False), flush=True)


def main():
    """只跑冻结的有限配置，任务结束后停止所有训练进程。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    plan = plan_experiment()
    if not args.evaluate_only:
        train_tasks([(c, day) for c in plan["configs"] for day in DATES[2:4]], "早期对照")
    selection = select(plan)
    if not args.evaluate_only:
        train_tasks([(c, "final") for c in plan["configs"] if c["id"] in selection["selected"]], "最终前推")
    evaluate(plan, selection)


if __name__ == "__main__":
    main()
