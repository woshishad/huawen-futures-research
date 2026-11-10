"""用户手动启动：CPU树模型并行、单GPU小网络、固定组合和日期前推回测。"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from dataclasses import replace
from importlib.metadata import version
import multiprocessing
import time

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from common import ROOT, OUT, DATES, HORIZONS, Fees, Execution, read, dump, digest
from learners import configurations, ensembles, NEURAL, fit, predict, combine
from scoring import THRESHOLDS, evaluate_search, prediction_metrics, simulate, statistics
from benchmarks import relative
from sc_data_research import md_table

_CACHE = None


def context():
    """每个工作进程缓存一次输入，只保留序列索引，避免复制三维宽表。"""
    global _CACHE
    if _CACHE is None:
        p = read(OUT / "prepared.json")
        sequence = np.load(OUT / "sequence_index.npz")
        _CACHE = (pd.read_parquet(OUT / "dataset.parquet"), joblib.load(ROOT / p["books_path"]),
                  sequence["indexes"], sequence["ages"])
    return _CACHE


def plan(args):
    """只核查计划；plan-only不拟合模型、不做优化器更新。"""
    if args.threads < 1 or args.workers < 1 or args.epochs < 1:
        raise ValueError("线程、进程和训练轮数必须为正。")
    import torch
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA不可用，请检查环境或显式传--device cpu。")
    if (args.workers + int(device == "cuda")) * args.threads > (os.cpu_count() or 1):
        raise ValueError("CPU与GPU预处理线程预算超过逻辑CPU数。")
    p = read(OUT / "prepared.json")
    for group in (p["manifest"], p["upstream_manifest"]):
        for name, value in group.items():
            if digest(ROOT / name) != value:
                raise ValueError(f"冻结输入变化：{name}")
    return {"prepared": p, "prepared_sha256": digest(OUT / "prepared.json"), "configs": configurations(),
            "ensembles": ensembles(), "device": device, "threads": args.threads, "max_epochs": args.epochs,
            "thresholds": list(THRESHOLDS), "training_dates": DATES[:3], "gate_date": DATES[3], "retrospective_dates": DATES[4:],
            "code": {str(f.relative_to(ROOT)): digest(f) for f in sorted((ROOT / "research_v7").glob("*.py"))},
            "versions": {p: version(p) for p in ("torch", "numpy", "pandas", "lightgbm", "catboost", "scikit-learn", "joblib")},
            "objective": "预测按共同当前可交易样本评价；16日门槛、17日相对持有选主动候选；现金单列且可胜出",
            "boundary": "全部7日已见；本次为回溯研发，账户加收未知时只计算交易所成本下界"}


def task(config, experiment, phase, destination):
    """一个模型任务顺序处理自身折次，CPU与GPU分别限流。"""
    started = time.monotonic()
    data, _, indexes, ages = context()
    device = experiment["device"] if config["kind"] in NEURAL else "cpu"
    splits = [(DATES[:1], [DATES[1]]), (DATES[:2], [DATES[2]])] if phase == "search" else [(DATES[:3], DATES[3:])]
    files, records = {}, []
    with threadpool_limits(limits=experiment["threads"]):
        for dates, validation_dates in splits:
            assert max(dates) < min(validation_dates)
            bundle = fit(config, data, dates, experiment["prepared"], indexes, ages, device,
                         experiment["threads"], experiment["max_epochs"])
            suffix = validation_dates[0] if phase == "search" else "final"
            path = destination / "models" / f"{config['id']}_{suffix}.joblib"
            joblib.dump(bundle, path)
            files[str(path.relative_to(destination))] = digest(path)
            stages = [(validation_dates[0], validation_dates)] if phase == "search" else [("检查18", DATES[3:4]), ("后三日", DATES[4:])]
            for stage, days in stages:
                rows = np.flatnonzero(data.trade_date.isin(days).to_numpy())
                scores = predict(bundle, data, rows, indexes, ages, device)
                path = destination / "predictions" / f"{config['id']}_{stage}.parquet"
                scores.to_parquet(path, index=False)
                files[str(path.relative_to(destination))] = digest(path)
            records.append({"training_dates": bundle["training_dates"], "training_rows": bundle["training_rows"],
                            "training_last_ns": bundle["training_last_ns"], "training_net_mean": bundle["training_net_mean"].tolist(),
                            "features": bundle["preprocess"]["current"]["features"], "chosen_epochs": bundle.get("chosen_epochs"),
                            "validation_dates": validation_dates})
            print(f"{phase} {config['id']} 前推完成：{dates} → {validation_dates}，实际因子{len(records[-1]['features'])}", flush=True)
    result = {"config": config, "phase": phase, "folds": records, "files": files, "elapsed_seconds": time.monotonic() - started}
    dump(destination / "checkpoints" / f"{phase}_{config['id']}.json", result)
    return result


def execute(experiment, phase, destination, workers, resume):
    """最多workers个CPU任务加一个GPU任务；同一GPU不并发跑多个网络。"""
    records, pending = {}, []
    for config in experiment["configs"]:
        path = destination / "checkpoints" / f"{phase}_{config['id']}.json"
        if resume and path.exists():
            r = read(path)
            assert r["config"] == config and r["phase"] == phase
            for name, value in r["files"].items():
                assert digest(destination / name) == value, name
            records[config["id"]] = r
        else:
            pending.append(config)
    print(f"{phase} 已复用{len(records)}/14，待执行{len(pending)}；不重复拟合已完整完成任务。", flush=True)
    if not pending:
        return records
    with ExitStack() as stack:
        cpu = stack.enter_context(ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")))
        gpu = stack.enter_context(ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"))) if experiment["device"] == "cuda" else cpu
        futures = {}
        for config in pending:
            pool = gpu if config["kind"] in NEURAL else cpu
            futures[pool.submit(task, config, experiment, phase, destination)] = config
        for future in as_completed(futures):
            r = future.result()
            records[r["config"]["id"]] = r
            print(f"{phase} 完成{len(records)}/14：{r['config']['id']}，耗时{r['elapsed_seconds']:.1f}秒", flush=True)
    return records


def load_predictions(destination, stages, experiment, checkpoints):
    """对已经保存的前推预测做固定组合，不在组合时训练或拟合权重。"""
    predictions = {c["id"]: [pd.read_parquet(destination / "predictions" / f"{c['id']}_{s}.parquet") for s in stages]
                   for c in experiment["configs"]}
    means = {name: [f["training_net_mean"] for f in checkpoints[name]["folds"]] for name in predictions}
    for recipe in experiment["ensembles"]:
        name = recipe["id"]
        predictions[name] = [combine(recipe, {m: predictions[m][i] for m in recipe["members"]}) for i in range(len(stages))]
        # 各模型实际训练覆盖相同，用其共同的训练标签均值作为常量基线。
        means[name] = means[recipe["members"][0]]
        for stage, scores in zip(stages, predictions[name], strict=True):
            scores.to_parquet(destination / "predictions" / f"{name}_{stage}.parquet", index=False)
    return predictions, means


def export_search(records, frozen, destination):
    """预测改善与交易改善单列；不把少交易或空仓当模型主动贡献。"""
    rows, grids = [], []
    for r in records:
        rows.append({"模型": r["id"], "周期秒": r["horizon"], "16日RMSE": r["metric16"]["rmse"],
                     "17日RMSE": r["metric17"]["rmse"], "17日相对常量RMSE": r["metric17"]["rmse_ratio"],
                     "主动门槛": r["active_threshold"], "16日主动笔数": r["active16"]["trades"],
                     "17日主动笔数": r["active17"]["trades"], "17日主动净收益": r["active17"]["net_cny"],
                     "17日相对持有": r["active17"]["excess_hold_cny"], "17日相对空仓": r["active17"]["excess_cash_cny"]})
        grids += [{"id": r["id"], "horizon": r["horizon"], **g} for g in r["grid16"]]
    pd.DataFrame(rows).to_csv(destination / "前推比较.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(grids).to_csv(destination / "16日门槛诊断.csv", index=False, encoding="utf-8-sig")
    dump(destination / "search_evaluation.json", records)
    dump(destination / "frozen_selection.json", frozen)


def final_evaluation(experiment, predictions, means, records, frozen, destination):
    """冻结后18日只检查，后三日只评价；输出主动候选、持有和现金三种结果。"""
    data, books, _, _ = context()
    fees, ex = Fees(**experiment["prepared"]["fees"]), Execution(**experiment["prepared"]["execution"])
    baselines = read(OUT / "持有基准.json")
    metric_rows, trade_rows, checks18 = [], [], {}
    for name, scores_by_stage in predictions.items():
        for i, (stage, days) in enumerate((("检查18", DATES[3:4]), ("后三日", DATES[4:]))):
            for h in HORIZONS:
                j = 2 * HORIZONS.index(h)
                metric = prediction_metrics(scores_by_stage[i], data[data.trade_date.isin(days)], h, np.asarray(means[name][0])[j:j + 2])
                metric_rows.append({"模型": name, "周期秒": h, "阶段": stage,
                                    "前推冻结预测赢家": frozen["forecast"][str(h)] == name, **metric})
    for stage in ("检查18", "后三日"):
        b = baselines[stage]
        trade_rows.extend([{"策略": "买入持有1手", "周期秒": 0, "阶段": stage, "场景": "默认", **b, **relative(b, b)},
                           {"策略": "全程空仓", "周期秒": 0, "阶段": stage, "场景": "默认", "net_cny": 0., "fee_cny": 0.,
                            "trades": 0, "mtm_drawdown": 0., "unresolved_positions": 0,
                            **relative({"net_cny": 0., "trades": 0, "mtm_drawdown": 0.}, b)}])
    for h in HORIZONS:
        choice = frozen["relative_active"][str(h)]
        if choice is None:
            continue
        name, threshold = choice["id"], choice["threshold"]
        previous = next(r for r in records if r["id"] == name and r["horizon"] == h)
        for i, stage in enumerate(("检查18", "后三日")):
            variants = {"默认": ex}
            if stage == "后三日":
                variants.update({"延迟500毫秒": replace(ex, latency=.5), "双边各2跳": replace(ex, slip_ticks=2)})
            for scenario, execution in variants.items():
                trades, audit = simulate(predictions[name][i], books, fees, execution, h, threshold)
                stat = statistics(trades, audit)
                stem = f"{stage}_{h}_{scenario}"
                trades.to_csv(destination / "trades" / f"{stem}.csv", index=False, encoding="utf-8-sig")
                dump(destination / "trades" / f"{stem}_审计.json", audit)
                # 压力场景必须同步计算持有基准成本，不能拿不同滑点口径相比。
                if scenario == "默认":
                    benchmark = baselines[stage]
                else:
                    from benchmarks import holding
                    benchmark = holding(data, books, fees, DATES[4:], execution)
                rel = relative(stat, benchmark)
                trade_rows.append({"策略": name, "周期秒": h, "阶段": stage, "场景": scenario, "threshold": threshold,
                                   **stat, **rel, "cash_preferred_at_selection": frozen["cash_preferred"][str(h)]})
                if stage == "检查18":
                    checks18[str(h)] = {"relative_pass": all(x["beats_hold"] and x["unresolved_positions"] == 0
                                                          for x in (previous["active16"], previous["active17"], {**stat, **rel})),
                                        "trades_16_17_18": previous["active16"]["trades"] + previous["active17"]["trades"] + stat["trades"],
                                        "not_worse_cash_18": rel["not_worse_cash"], "account_fee_confirmed": fees.account_confirmed}
    forecasts, trades = pd.DataFrame(metric_rows), pd.DataFrame(trade_rows)
    forecasts.to_csv(destination / "预测结果.csv", index=False, encoding="utf-8-sig")
    trades.to_csv(destination / "策略与基准.csv", index=False, encoding="utf-8-sig")
    dump(destination / "检查18.json", checks18)
    return forecasts, trades, checks18


def main(args):
    """用户不带plan-only显式运行才进入训练；没有任何后台自动训练。"""
    experiment = plan(args)
    if args.plan_only:
        print({"training_started": False, "基础模型": len(experiment["configs"]), "固定组合": len(experiment["ensembles"]),
               "预测期限": HORIZONS, "device": experiment["device"], "CPU并行": args.workers,
               "GPU并行": int(experiment["device"] == "cuda"), "最长早停轮数": args.epochs}, flush=True)
        return
    destination = OUT / "train"
    destination.mkdir(exist_ok=True)
    import fcntl
    with (destination / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan_path = destination / "experiment_plan.json"
        if plan_path.exists():
            if not args.resume:
                raise FileExistsError("已有第七版训练计划，请使用--resume。")
            if read(plan_path) != experiment:
                raise ValueError("模型参数、代码、数据、费用、线程或依赖变化，不能复用检查点。")
        dump(plan_path, experiment)
        for folder in ("models", "predictions", "checkpoints", "trades"):
            (destination / folder).mkdir(exist_ok=True)
        checkpoints = execute(experiment, "search", destination, args.workers, args.resume)
        predictions, means = load_predictions(destination, DATES[1:3], experiment, checkpoints)
        data, books, _, _ = context()
        prepared = experiment["prepared"]
        print("基础前推完成，开始固定组合和门槛评价；不使用18日或后三日选参数。", flush=True)
        records, frozen = evaluate_search(predictions, data, books, Fees(**prepared["fees"]), Execution(**prepared["execution"]),
                                          read(OUT / "持有基准.json"), means)
        export_search(records, frozen, destination)
        final = execute(experiment, "final", destination, args.workers, args.resume)
        later, means = load_predictions(destination, ("检查18", "后三日"), experiment, final)
        forecasts, trades, checks = final_evaluation(experiment, later, means, records, frozen, destination)
        dump(destination / "summary.json", {"completed": True, "base_models": 14, "ensembles": 4, "frozen": frozen,
                                            "checks18": checks, "account_fee_confirmed": prepared["account_fee_confirmed"],
                                            "model_training_performed": True, "independent_unseen": False})
        feature_rows = []
        for phase, source in (("search", checkpoints), ("final", final)):
            for name, item in source.items():
                for fold in item["folds"]:
                    feature_rows += [{"阶段": phase, "模型": name, "训练截至": fold["training_dates"][-1], "因子": f}
                                     for f in fold["features"]]
        pd.DataFrame(feature_rows).to_csv(destination / "实际入模因子.csv", index=False, encoding="utf-8-sig")
        winners = forecasts[forecasts.前推冻结预测赢家]
        report = f"""# 第七版小型深度模型、组合与扩展因子结果

14个基础模型（多期限联合预测）及4个固定组合完成。因子池190→262，精选组在每折训练内部选最多96项。
输入含当前历史统计单行，以及8/16帧真实时间序列。模型、均值/中位数组合与分歧折扣均预先声明。
预测赢家只用16/17日相对训练常量基线RMSE选出；主动门槛只用16日选，17日选主动候选，18日不调参。
负门槛只用于允许亏损的相对持有研究；不要求绝对盈利，同时报告空仓0收益，空仓不是主动贡献。
费用口径：{prepared['fee_basis']}。每次一手、历史日内交易所费280元，默认每边1跳与100毫秒延迟。
本金、保证金和强平未建模，只报告元数。全部7日均已见，这些结果不是新的独立样本外表现。

## 冻结预测赢家

{md_table(winners[['模型', '周期秒', '阶段', 'samples', 'rmse', 'constant_rmse', 'rmse_ratio', 'direction_balanced_accuracy']])}

## 冻结主动候选及两个基准

{md_table(trades[['策略', '周期秒', '阶段', '场景', 'trades', 'net_cny', 'mtm_drawdown', 'excess_hold_cny', 'excess_cash_cny', 'unresolved_positions']])}

仅比较同一阶段；后三日持有基准跨日平昨，短周期策略仍按平今收费。
cash_preferred表示16/17日选型时现金是否更优，不能靠事后选择更好基准宣称有效。
未平仓与迟到退出详见逐笔审计；日内触线停止新增，当前单按期限退出。
模型及预测训练后仍需运行独立审计命令。原始第六版源码和产物未被覆盖。
"""
        (OUT / "策略报告.md").write_text(report, encoding="utf-8")
        manifest = {str(p.relative_to(destination)): digest(p) for p in destination.rglob("*")
                    if p.is_file() and p.name not in ("run.lock", "output_manifest.json", "独立审计.json")}
        dump(destination / "output_manifest.json", manifest)
        print("第七版完成。请运行research_v7/audit_v7.py复核。", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="用户启动第七版，支持小型深度模型和固定组合")
    p.add_argument("--workers", type=int, default=2, help="CPU并行模型数")
    p.add_argument("--threads", type=int, default=4, help="每任务CPU线程数")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--epochs", type=int, default=12, help="神经网络内部早停最多轮数")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--plan-only", action="store_true")
    main(p.parse_args())
