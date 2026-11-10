"""用户手动启动的第六版训练：净收益目标、30配置并行、日期前推与冻结回测。"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace, asdict
from importlib.metadata import version
import json
import multiprocessing
import time
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from fees import Fees
from market import ROOT, DATES, Execution, backtest
from models import SPECS, fit, predict
from prepare import OUT, digest, dump
from sc_backtest_v2 import summarize
from sc_features_v2 import spaced_sample
from sc_data_research import md_table

THRESHOLDS = (.5, 1., 2.)
MINIMUM_TRADES = 20
_CACHE = None


def configurations(prepared):
    """两组因子×三个周期×五个配置，固定预算30组，不循环扩展直至盈利。"""
    import hashlib
    result = []
    for h in (5, 8, 10):
        for name in prepared["features"]:
            for spec in SPECS:
                config = {"horizon": h, "feature_set": name, "spec": spec}
                payload = json.dumps(config, sort_keys=True, ensure_ascii=False).encode()
                result.append({"id": hashlib.sha256(payload).hexdigest()[:16], **config})
    return result


def plan(threads):
    """只检查计划与哈希；不加载或拟合任何模型。"""
    if not (OUT / "prepared.json").exists():
        raise FileNotFoundError("请先运行research_v6/prepare.py准备数据；不会自动准备或训练。")
    prepared = json.loads((OUT / "prepared.json").read_text())
    for name, expected in prepared["manifest"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"准备输入或代码已变化：{name}")
    return {"prepared": prepared, "prepared_hash": digest(OUT / "prepared.json"), "configs": configurations(prepared),
            "threads_per_model": threads, "thresholds": list(THRESHOLDS), "minimum_trades": MINIMUM_TRADES,
            "search_dates": DATES[:3], "gate_date": DATES[3], "retrospective_dates": DATES[4:],
            "code": {str(p.relative_to(ROOT)): digest(p) for p in sorted((ROOT / "research_v6").glob("*.py"))},
            "versions": {p: version(p) for p in ("numpy", "pandas", "lightgbm", "catboost", "xgboost", "joblib")},
            "selection": "16日选择收益缓冲，17日检验并选型；18日只门控，不换模型参数；后三日只回溯",
            "boundary": "7日已见，不能声称独立样本外；账户未知时只能报告交易所成本下界"}


def load_context():
    """每个工作进程只加载一次数据，避免每配置复制完整宽表。"""
    global _CACHE
    if _CACHE is None:
        _CACHE = (pd.read_parquet(OUT / "dataset.parquet"), joblib.load(OUT / "books.joblib"))
    return _CACHE


def statistics(trades, audit):
    """未平仓与迟到退出显式写入汇总，不虚构年化收益。"""
    return summarize(trades, {k: v for k, v in audit.items() if k != "open_positions"})


def metrics(scores, data, bundle):
    """预测评价使用至少13秒间隔，回测不按这些稀疏点过滤。"""
    h = bundle["config"]["horizon"]
    labels = [f"target_{h}_{side}" for side in ("long", "short")]
    keep = spaced_sample(data[data[labels].notna().all(axis=1)], seconds=13)
    p = scores.set_index("ts_ns").loc[keep.ts_ns]
    result = {"samples": len(keep)}
    for side, label in zip(("long", "short"), labels, strict=True):
        y, estimate = keep[label].to_numpy(), p[f"pred_{side}"].to_numpy()
        result[f"rmse_{side}"] = float(np.sqrt(np.mean((y - estimate) ** 2)))
        result[f"constant_rmse_{side}"] = float(np.sqrt(np.mean((y - bundle["training_means"][side]) ** 2)))
        positive = estimate > .5
        result[f"positive_count_{side}"] = int(positive.sum())
        result[f"positive_precision_{side}"] = float((y[positive] > 0).mean()) if positive.any() else None
    return result


def choose_threshold(rows):
    """只用16日结果，至少20笔才具备校准样本量；无交易不算盈利。"""
    if not rows:
        raise ValueError("没有阈值结果。")
    ranked = sorted(rows, key=lambda r: (-(r["trades"] >= MINIMUM_TRADES and r["unresolved_positions"] == 0),
                                        -(r["net_cny"] - .25 * r["mtm_drawdown"]), -r["threshold"]))
    return float(ranked[0]["threshold"])


def rank(records):
    """先检查两日样本量和盈利，再按17日扣费收益及回撤排序。"""
    def key(r):
        a, b = r["checks16"], r["checks17"]
        enough = all(x["trades"] >= MINIMUM_TRADES and x["unresolved_positions"] == 0 for x in (a, b))
        profitable = enough and min(a["net_cny"], b["net_cny"]) > 0
        return (-profitable, -enough, -(b["net_cny"] - .25 * b["mtm_drawdown"]), r["config"]["id"])
    return sorted(records, key=key)


def search(config, prepared, threads, destination):
    """单配置在一个进程内顺序训练两折，父进程独占汇总表写入。"""
    start = time.monotonic()
    data, books = load_context()
    features = prepared["features"][config["feature_set"]]
    fees, execution = Fees(**prepared["fees"]), Execution(**prepared["execution"])
    h, identifier = config["horizon"], config["id"]
    folds, file_hashes, fold_scores = [], {}, []
    with threadpool_limits(limits=threads):
        for dates, day in [(DATES[:1], DATES[1]), (DATES[:2], DATES[2])]:
            train_data = data[data.trade_date.isin(dates)]
            validation = data[data.trade_date == day]
            assert max(train_data.trade_date) < day
            bundle = fit(config, train_data, features, threads)
            scores = predict(bundle, validation)
            path = destination / "search" / f"{identifier}_{day}.parquet"
            scores.to_parquet(path, index=False)
            file_hashes[path.name] = digest(path)
            fold_scores.append(scores)
            folds.append({"training_dates": bundle["training_dates"], "validation_date": day,
                          "training_rows": bundle["training_rows"], "training_means": bundle["training_means"],
                          **metrics(scores, validation, bundle)})
            print(f"两折进度 {identifier} / {day} / {config['spec']['name']} / {h}秒", flush=True)
    grid, audits16 = [], {}
    for threshold in THRESHOLDS:
        t, a = backtest(fold_scores[0], books, fees, h, threshold, execution)
        grid.append({"threshold": threshold, **statistics(t, a)})
        audits16[str(threshold)] = a
    threshold = choose_threshold(grid)
    check16 = next(r for r in grid if r["threshold"] == threshold)
    t17, a17 = backtest(fold_scores[1], books, fees, h, threshold, execution)
    result = {"config": config, "threshold": threshold, "grid16": grid, "checks16": check16,
              "checks17": statistics(t17, a17), "folds": folds, "prediction_hashes": file_hashes,
              "execution_audits16": audits16, "execution_audit17": a17,
              "elapsed_seconds": time.monotonic() - start}
    dump(destination / "search" / f"{identifier}.json", result)
    return result


def save_table(records, destination):
    """总表由父进程写入，配置完成顺序不会影响排名。"""
    rows = []
    for r in rank(records):
        c = r["config"]
        rows.append({"id": c["id"], "模型": c["spec"]["name"], "输入": c["feature_set"], "预测秒": c["horizon"],
                     "净跳缓冲": r["threshold"], "16日笔数": r["checks16"]["trades"], "16日净收益": r["checks16"]["net_cny"],
                     "17日笔数": r["checks17"]["trades"], "17日净收益": r["checks17"]["net_cny"],
                     "17日盯市回撤": r["checks17"]["mtm_drawdown"], "配置耗时秒": r["elapsed_seconds"]})
    pd.DataFrame(rows).to_csv(destination / "搜索比较.csv", index=False, encoding="utf-8-sig")


def passed(checks):
    """盈利必须是有足够成交且无未平仓的扣费正收益。"""
    return all(c["trades"] >= MINIMUM_TRADES and c["net_cny"] > 0 and c["unresolved_positions"] == 0 for c in checks)


def finalize(records, experiment, destination):
    """三周期各冻结赢家，18日仅验证，最后评估后三日，不根据后三日调参。"""
    data, books = load_context()
    prepared = experiment["prepared"]
    fees, execution = Fees(**prepared["fees"]), Execution(**prepared["execution"])
    selected = {str(h): rank([r for r in records if r["config"]["horizon"] == h])[0] for h in (5, 8, 10)}
    primary = rank(records)[0]["config"]["id"]
    dump(destination / "frozen_selection.json", {"winners": selected, "primary_id": primary, "used_dates": DATES[1:3]})
    rows, bundles, gates, thresholds = [], {}, {}, {}
    for horizon, result in selected.items():
        c = result["config"]
        identifier, h = c["id"], c["horizon"]
        threshold = result["threshold"]
        thresholds[identifier] = threshold
        train_data, check_data = data[data.trade_date.isin(DATES[:3])], data[data.trade_date == DATES[3]]
        with threadpool_limits(limits=experiment["threads_per_model"]):
            bundle = fit(c, train_data, prepared["features"][c["feature_set"]], experiment["threads_per_model"])
            scores = predict(bundle, check_data)
        bundles[identifier] = bundle
        joblib.dump(bundle, destination / "models" / f"{identifier}.joblib")
        scores.to_parquet(destination / "predictions" / f"检查18_{identifier}.parquet", index=False)
        t, a = backtest(scores, books, fees, h, threshold, execution)
        check18 = statistics(t, a)
        t.to_csv(destination / "trades" / f"检查18_{identifier}.csv", index=False, encoding="utf-8-sig")
        dump(destination / "trades" / f"检查18_{identifier}_审计.json", a)
        research_pass = passed([result["checks16"], result["checks17"], check18])
        gates[identifier] = {"research_pass": research_pass, "account_fee_confirmed": fees.account_confirmed,
                             "account_gate": research_pass and fees.account_confirmed,
                             "independent_unseen_validation": False}
        rows.append({"id": identifier, "周期": h, "模型": c["spec"]["name"], "阶段": "检查18", "场景": "默认双边各1跳",
                     **check18, **metrics(scores, check_data, bundle)})
    dump(destination / "frozen_gates.json", {"gates": gates, "thresholds": thresholds, "used_dates": DATES[1:4]})
    print("模型、缓冲和18日门控已冻结，开始后三日回溯；不会继续搜索至盈利。", flush=True)
    for identifier, bundle in bundles.items():
        c, threshold = bundle["config"], thresholds[identifier]
        later = data[data.trade_date.isin(DATES[4:])]
        with threadpool_limits(limits=experiment["threads_per_model"]):
            scores = predict(bundle, later)
        scores.to_parquet(destination / "predictions" / f"后三日_{identifier}.parquet", index=False)
        variants = {"默认双边各1跳": execution, "仅价差无额外滑点": replace(execution, slip_ticks=0),
                    "延迟500毫秒": replace(execution, latency=.5), "双边各2跳": replace(execution, slip_ticks=2)}
        for scenario, ex in variants.items():
            # 压力场景改变实际执行，不重新拟合或修改冻结预测与交易门槛。
            t, a = backtest(scores, books, fees, c["horizon"], threshold, ex)
            t.to_csv(destination / "trades" / f"后三日_{scenario}_{identifier}.csv", index=False, encoding="utf-8-sig")
            dump(destination / "trades" / f"后三日_{scenario}_{identifier}_审计.json", a)
            rows.append({"id": identifier, "周期": c["horizon"], "模型": c["spec"]["name"], "阶段": "后三日", "场景": scenario,
                         **statistics(t, a)})
        actual, checks = backtest(scores, books, fees, c["horizon"], threshold, execution, enabled=gates[identifier]["account_gate"])
        actual.to_csv(destination / "trades" / f"账户门控_{identifier}.csv", index=False, encoding="utf-8-sig")
        dump(destination / "trades" / f"账户门控_{identifier}_审计.json", checks)
        rows.append({"id": identifier, "周期": c["horizon"], "模型": c["spec"]["name"], "阶段": "账户门控", "场景": "默认双边各1跳",
                     **statistics(actual, checks)})
    table = pd.DataFrame(rows)
    table.to_csv(destination / "最终策略比较.csv", index=False, encoding="utf-8-sig")
    summary = {"completed": True, "configs": len(records), "primary_id": primary, "gates": gates,
               "fee_basis": prepared["fee_basis"], "account_confirmed": fees.account_confirmed,
               "boundary": experiment["boundary"], "model_training_performed": True}
    dump(destination / "summary.json", summary)
    report = f"""# 第六版执行净收益预测与交易结果

完成30配置，每配置16/17日两折前推，18日只检查门控，后三日仅回溯。
费用口径：{prepared['fee_basis']}。历史SC2608日内交易所成本为开仓40元+平今240元。
模型目标为实际bid/ask、100毫秒后首条报价、每边额外1跳、真实费用后的多空净跳数。
固定净收益缓冲0.5/1/2跳只用16日选，17日检验并在30配置中选型；没有反复扩大搜索直到历史盈利。
原方向BA与净收益RMSE不是同一任务，不能用不同指标直接声称准确率提高。
两组输入为176和190因子，增强项仅包含已到达的盘口和历史快照间隔，标签不入模。
全部交易日以前均被研究过，即使回溯盈利，也不能称独立样本外或实盘可盈利。

{md_table(table[['周期', '模型', '阶段', '场景', 'trades', 'gross_cny', 'fee_cny', 'net_cny', 'mtm_drawdown', 'unresolved_positions']])}

门控：{json.dumps(gates, ensure_ascii=False)}。
零笔零收益是停手，不是盈利。账户未知时不能把交易所成本下界冒充实际账户收益。
日内触线仅停止新增开仓，当前持仓按固定预测期限平仓，损失可因跳空与断流超过限额。
压力测试不重新训练，可能改变成交和风控路径；未平仓另行列账，不当作零收益。
逐笔及模型文件位于output_v6/train，独立审计命令见第六版运行说明。
"""
    (ROOT / "第六版净收益策略报告.md").write_text(report, encoding="utf-8")
    # 连同冻结选择、门控和汇总一并校验，防止只保护逐笔文件而遗漏决策记录。
    outputs = {str(p.relative_to(destination)): digest(p) for folder in ("search", "models", "predictions", "trades")
               for p in sorted((destination / folder).iterdir()) if p.is_file()}
    for name in ("experiment_plan.json", "frozen_selection.json", "frozen_gates.json", "summary.json", "搜索比较.csv", "最终策略比较.csv"):
        outputs[name] = digest(destination / name)
    dump(destination / "output_manifest.json", outputs)
    print(table[["周期", "阶段", "场景", "trades", "net_cny"]].to_string(index=False), flush=True)


def main(args):
    """只有用户不带plan-only显式运行本入口，才允许拟合模型。"""
    if args.workers < 1 or args.threads < 1 or args.workers * args.threads > (os.cpu_count() or 1):
        raise ValueError("并发与线程数必须为正，且总线程预算不能超过逻辑CPU数。")
    experiment = plan(args.threads)
    if args.plan_only:
        print(json.dumps({"training_started": False, "configs": len(experiment["configs"]), "workers": args.workers,
                          "threads_per_model": args.threads, "feature_counts": {k: len(v) for k, v in experiment["prepared"]["features"].items()},
                          "fee_basis": experiment["prepared"]["fee_basis"], "execution": experiment["prepared"]["execution"]}, ensure_ascii=False, indent=2))
        return
    destination = OUT / "train"
    destination.mkdir(exist_ok=True)
    # 文件锁防止两个命令同时写同一输出；进程退出由操作系统释放，不留死锁。
    import fcntl
    with (destination / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("同一训练目录已有进程运行，禁止并发覆盖。") from error
        existing = destination / "experiment_plan.json"
        if existing.exists():
            if not args.resume:
                raise FileExistsError("已有计划，请使用--resume；不会覆盖旧训练结果。")
            if json.loads(existing.read_text()) != experiment:
                raise ValueError("代码、数据、费率、依赖或模型线程数已变化，拒绝复用检查点。")
        dump(existing, experiment)
        for folder in ("search", "models", "predictions", "trades"):
            (destination / folder).mkdir(exist_ok=True)
        records, pending = [], []
        for config in experiment["configs"]:
            path = destination / "search" / f"{config['id']}.json"
            if args.resume and path.exists():
                r = json.loads(path.read_text())
                assert r["config"] == config
                for name, value in r["prediction_hashes"].items():
                    assert digest(destination / "search" / name) == value
                records.append(r)
            else:
                pending.append(config)
        print(f"已复用{len(records)}组，待训练{len(pending)}组；{args.workers}配置并行，每模型{args.threads}线程。", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = {pool.submit(search, c, experiment["prepared"], args.threads, destination): c for c in pending}
            for future in as_completed(futures):
                result = future.result()
                records.append(result)
                save_table(records, destination)
                print(f"完成{len(records)}/30 {result['config']['spec']['name']} {result['config']['horizon']}秒，"
                      f"17日{result['checks17']['trades']}笔，净收益{result['checks17']['net_cny']:.0f}元", flush=True)
        finalize(records, experiment, destination)
        print("第六版训练和回溯完成；请运行独立审计，不以单次回溯盈利视为实盘结论。", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="用户手动训练执行净收益模型")
    parser.add_argument("--workers", type=int, default=2, help="同时训练的配置数，默认2")
    parser.add_argument("--threads", type=int, default=4, help="单模型线程数，默认4")
    parser.add_argument("--resume", action="store_true", help="哈希一致时复用已完成两折的配置")
    parser.add_argument("--plan-only", action="store_true", help="只检查计划，绝不训练")
    main(parser.parse_args())
