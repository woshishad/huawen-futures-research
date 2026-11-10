"""先完成早期树模型/完整窗口对照，再冻结每种输入表示的最终候选。"""

from common14 import *
from model14 import configurations, fit, predict, calibrator, apply_calibration
from sequence14 import MatrixBuilder, CAPACITY, CHANNELS
from run12 import score_metrics
from policy_v10 import statistics
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import multiprocessing
import time
import argparse


def plan_experiment():
    """冻结原始输入、维度、模型配置和评估门槛，结果不用于反向改计划。"""
    for name in ("models", "predictions", "adjusted", "calibration", "checkpoints", "trades"):
        (OUT / name).mkdir(parents=True, exist_ok=True)
    path = OUT / "plan.json"
    if path.exists():
        plan = read(path)
        for name, expected in {**plan["inputs"], **plan["code"]}.items():
            assert digest(ROOT / name) == expected, name
        return plan
    inputs = ["output_v14/stream.parquet", "output_v14/prepared.json", "output_v13/data.parquet",
              "output_v11/stage4/labels_take2_stop10.parquet", "output_v13/本轮最终清单.json"]
    plan = dict(configs=configurations(), folds=FOLDS, windows=[0, 60, 120], capacity=CAPACITY,
                channels=CHANNELS, workers=2, threads_per_worker=6, train_anchor_seconds=2,
                prediction_stride="每个完整窗口的原始决策点", dimensions=read(OUT / "prepared.json")["dimensions"],
                common_scope="60和120秒历史均完整且容量未溢出；不足时不预测、不交易",
                label="原8秒到期/净止盈2跳/净止损10跳路径净收益", fees=asdict(FEES), execution=asdict(EX),
                payoff_amplitude="各侧训练成交后盈利/亏损的日平衡加权均值，四类树一致",
                selection="17/18日金额AP/基准均值减0.25倍样本标准差，每种窗口选一模型进入最后三日",
                thresholds=[0., .5, 1.], qualification="17日和18日各至少5笔且净收益均正，无未平仓异常",
                calibration="17日无历史校准；18日仅用17日前推；最后三日仅用17/18日前推",
                independent_unseen=False, final_training_count=3, early_training_count=24,
                inputs={name: digest(ROOT / name) for name in inputs},
                raw_inputs=read(ROOT / "output_v13/audit.json")["raw_inputs"],
                code={str(p.relative_to(ROOT)): digest(p) for p in Path(__file__).parent.glob("*.py")})
    dump(path, plan)
    return plan


def task(config, suffix):
    """按模型折独立进程运行，完整窗口矩阵不在父进程复制。"""
    stem = f"{config['id']}_{suffix}"
    path = OUT / "checkpoints" / f"{stem}.json"
    if path.exists():
        result = read(path)
        assert result["plan_hash"] == digest(OUT / "plan.json")
        for name, expected in result["files"].items():
            assert digest(OUT / name) == expected, name
        return result
    start = time.monotonic()
    data, labels = load_data(), load_labels()
    np.testing.assert_array_equal(data.ts_ns, labels.ts_ns)
    builder = MatrixBuilder(pd.read_parquet(OUT / "stream.parquet"), data)
    ready = builder.indices[60][3] & builder.indices[120][3]
    days, valid, _ = next(f for f in FOLDS if f[2] == suffix)
    rows = np.flatnonzero(data.trade_date.isin(valid).to_numpy() & ready)
    next_ns = int(data.loc[data.trade_date.isin(valid), "ts_ns"].min())
    bundle = fit(config, builder, labels, days, next_ns)
    scores = predict(bundle, builder, rows)
    joblib.dump(bundle, OUT / "models" / f"{stem}.joblib")
    scores.to_parquet(OUT / "predictions" / f"{stem}.parquet", index=False)
    result = dict(id=stem, rows=len(bundle["training_rows"]), prediction_rows=len(rows), counts=bundle["counts"],
                  dimensions=len(bundle["feature_names"]), active_dimensions=len(bundle["selected"]),
                  last_decision_ns=bundle["last_decision_ns"], last_exit_ns=bundle["last_exit_ns"], next_ns=next_ns,
                  seconds=time.monotonic() - start, plan_hash=digest(OUT / "plan.json"),
                  files={f"{folder}/{stem}.{ext}": digest(OUT / folder / f"{stem}.{ext}")
                         for folder, ext in (("models", "joblib"), ("predictions", "parquet"))})
    dump(path, result)
    return result


def train_tasks(tasks, label):
    """限制两个工作进程，避免宽矩阵并行造成内存交换。"""
    with ProcessPoolExecutor(max_workers=2, max_tasks_per_child=1,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(task, config, suffix) for config, suffix in tasks]
        for i, future in enumerate(as_completed(futures), 1):
            r = future.result()
            print(f"{label} {i}/{len(tasks)} {r['id']} 训练{r['rows']}行，输入{r['dimensions']}列，耗时{r['seconds']:.1f}秒", flush=True)


def calibrated_scores(config, suffix):
    """只读更早日前推输出拟合校准器，预测当日不提供拟合标签。"""
    earlier = [key for _, _, key in FOLDS if key != "final" and (suffix == "final" or key < suffix)]
    past = [pd.read_parquet(OUT / "predictions" / f"{config['id']}_{key}.parquet") for key in earlier]
    cal = calibrator(pd.concat(past, ignore_index=True), load_labels()) if past else None
    stem = f"{config['id']}_{suffix}"
    raw = pd.read_parquet(OUT / "predictions" / f"{stem}.parquet")
    scores = apply_calibration(raw, cal)
    joblib.dump(cal, OUT / "calibration" / f"{stem}.joblib")
    scores.to_parquet(OUT / "adjusted" / f"{stem}.parquet", index=False)
    return scores


def save_backtest(name, suffix, scores, labels, threshold, approved):
    """沿用盘口、跳动、费用与延迟口径，未获批候选仅作为影子诊断。"""
    trades, audit = simulate(scores, labels, threshold)
    csv(OUT / "trades" / f"{name}_{suffix}.csv", trades)
    dump(OUT / "trades" / f"{name}_{suffix}.json", audit)
    return dict(model=name, phase=suffix, threshold=threshold, approved=approved,
                result_type="候选诊断" if not approved else "历史门控通过候选", **statistics(trades, audit))


def select(plan):
    """最终三日训练和评价之前，按早期对照固定每个窗口的模型。"""
    path = OUT / "frozen_selection.json"
    if path.exists():
        return read(path)
    labels = load_labels()
    metrics, backtests, choices = [], [], []
    for config in plan["configs"]:
        scores = {suffix: calibrated_scores(config, suffix) for suffix in DATES[2:4]}
        for suffix, s in scores.items():
            metrics.append(dict(model=config["id"], seconds=config["seconds"], phase=suffix, **score_metrics(s, labels)))
        grid = []
        for threshold in plan["thresholds"]:
            t, a = simulate(scores[DATES[2]], labels, threshold)
            grid.append(dict(threshold=threshold, **statistics(t, a)))
        active = [g for g in grid if g["trades"] >= 5 and g["unresolved_positions"] == 0]
        chosen = max(active, key=lambda g: (g["utility"], -g["threshold"])) if active else grid[0]
        t, a = simulate(scores[DATES[3]], labels, chosen["threshold"])
        check = statistics(t, a)
        approved = chosen["trades"] >= 5 and check["trades"] >= 5 and chosen["net_cny"] > 0 and check["net_cny"] > 0
        approved &= chosen["unresolved_positions"] == 0 and check["unresolved_positions"] == 0
        choices.append(dict(model=config["id"], seconds=config["seconds"], threshold=chosen["threshold"],
                            grid17=grid, check18=check, approved=bool(approved)))
        for suffix, s in scores.items():
            backtests.append(save_backtest(config["id"], suffix, s, labels, chosen["threshold"], bool(approved)))
    early = pd.DataFrame(metrics)
    early["payoff_lift"] = early.payoff_ap / early.payoff_base
    rank = early.groupby(["seconds", "model"]).payoff_lift.agg(["mean", "std"]).reset_index()
    rank["selection_score"] = rank["mean"] - .25 * rank["std"]
    rank = rank.sort_values(["selection_score", "model"], ascending=[False, True], kind="stable")
    selected = rank.groupby("seconds", sort=True).head(1).model.tolist()
    result = dict(selected=selected, rank=rank.to_dict("records"), choices=choices, independent_unseen=False,
                  production_policy="cash" if not any(c["approved"] for c in choices if c["model"] in selected) else "需核验候选")
    csv(OUT / "早期预测指标.csv", early)
    csv(OUT / "早期策略回测.csv", pd.DataFrame(backtests))
    dump(path, result)
    print("已冻结各窗口候选", selected, flush=True)
    return result


def evaluate_final(plan, selection):
    """只评价历史选出的三组，并在相同决策点提供旧Cat参考。"""
    labels = load_labels()
    metrics, stats = [], []
    for config in plan["configs"]:
        if config["id"] not in selection["selected"]:
            continue
        s = calibrated_scores(config, "final")
        choice = next(c for c in selection["choices"] if c["model"] == config["id"])
        stats.append(save_backtest(config["id"], "final", s, labels, choice["threshold"], choice["approved"]))
        for phase, scores in [("final", s)] + list(s.groupby("trade_date", sort=True)):
            metrics.append(dict(model=config["id"], seconds=config["seconds"], phase=phase, **score_metrics(scores, labels)))
    old = reference("final").set_index("ts_ns").loc[s.ts_ns].reset_index()
    for phase, scores in [("final", old)] + list(old.groupby("trade_date", sort=True)):
        metrics.append(dict(model="v11_cat_reference", seconds=-1, phase=phase, **score_metrics(scores, labels)))
    stats.append(save_backtest("v11_cat_reference", "final", old, labels, 0., False))
    csv(OUT / "最终预测指标.csv", pd.DataFrame(metrics))
    csv(OUT / "最终策略回测.csv", pd.DataFrame(stats))
    dump(OUT / "complete.json", dict(completed=True, early_model_folds=24, final_model_folds=3,
                                     selected=selection["selected"], independent_unseen=False,
                                     production_policy=selection["production_policy"]))
    print(pd.DataFrame(metrics).query("phase=='final'")[["model", "event_ap", "payoff_ap", "max_net", "positive_predictions"]].to_string(index=False), flush=True)
    print(pd.DataFrame(stats)[["model", "trades", "net_cny", "approved"]].to_string(index=False), flush=True)


def main():
    """完成有限实验后退出，不遗留后台训练、不无限搜索盈利参数。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    plan = plan_experiment()
    if not args.evaluate_only:
        train_tasks([(c, key) for c in plan["configs"] for key in DATES[2:4]], "早期对照")
    selection = select(plan)
    if not args.evaluate_only:
        train_tasks([(c, "final") for c in plan["configs"] if c["id"] in selection["selected"]], "最终前推")
    evaluate_final(plan, selection)


if __name__ == "__main__":
    main()
