"""第十版可恢复并行研究：CPU树模型与GPU小网络同时运行，逐任务进程隔离。"""

import os
# 必须先于数值库导入；避免多进程叠加BLAS线程和上一轮段错误。
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "5"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from dataclasses import replace
import multiprocessing
import time
import joblib
from threadpoolctl import threadpool_limits
from common_v10 import *
from models_v10 import fit, predict
from policy_v10 import calibrate, metrics, policies, simulate, statistics, select


def plan_experiment():
    """先写不可变计划，再启动训练；前期参数搜索不使用后三日标签。"""
    old = read(ROOT/"output_v9/experiment_plan.json")
    selected, provenance = {}, {}
    for suffix in DATES[1:4]+["final"]:
        path = ROOT/"output_v9/models"/f"lgb96_{suffix}.joblib"
        bundle = joblib.load(path)
        expected = DATES[:4] if suffix=="final" else DATES[:DATES.index(suffix)]
        assert bundle["training_dates"]==expected
        selected[suffix] = bundle["preprocess"]["current"]["features"]
        provenance[str(path.relative_to(ROOT))] = digest(path)
    return dict(configs=configurations(), policies=policies(), pool_features=old["pool_features"],
                selected_by_fold=selected, horizon=8, quantiles=QUANTILES, fees=old["fees"], execution=old["execution"],
                dataset_path="output_v9/dataset.parquet", books_path=old["books_path"],
                cpu_workers=3, cpu_threads=5, gpu_workers=1, gpu_cpu_threads=2, blas_threads=1,
                epochs=16, batch_size=1024, device="cuda", fit_dates=DATES[:4], final_dates=DATES[4:],
                independent_unseen=False, selection_days=DATES[2:4], calibration_dates=DATES[1:4],
                strategy_gate=dict(min_trades_each_day=5, profitable_each_day=True, unresolved=0),
                label_description="决策后100毫秒入场，决策后8秒加100毫秒退出；bid/ask、额外每边1跳、历史实际交易所费用下界；取消零标签",
                inputs={**{p: digest(ROOT/p) for p in ("output_v9/dataset.parquet", old["books_path"],
                                                       "output_v9/experiment_plan.json", "output_v9/独立审计.json")}, **provenance},
                code={str(p.relative_to(ROOT)): digest(p) for p in Path(__file__).parent.glob("*.py")},
                upstream_code={**old["code"], **old["upstream_code"]})


def check_plan(plan):
    """恢复前核对输入与源码，禁止参数变化后混用检查点。"""
    for section in ("inputs", "code", "upstream_code"):
        for name, expected in plan[section].items():
            assert digest(ROOT/name)==expected, f"冻结哈希变化：{name}"


def train_task(config, suffix, plan):
    """每折一个独立进程，日志、模型、预测和完整检查点逐个落盘。"""
    import contextlib
    stem = f"{config['id']}_{suffix}"
    checkpoint = OUT/"checkpoints"/f"{stem}.json"
    if checkpoint.exists():
        record = read(checkpoint)
        assert record["plan_hash"]==digest(OUT/"experiment_plan.json")
        for name, value in record["files"].items():
            assert digest(OUT/name)==value, name
        return dict(stem=stem, reused=True)
    with (OUT/"logs"/f"{stem}.log").open("a", encoding="utf-8") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        start = time.monotonic()
        data = pd.read_parquet(ROOT/plan["dataset_path"])
        days = DATES[:4] if suffix=="final" else DATES[:DATES.index(suffix)]
        validation = DATES[4:] if suffix=="final" else [suffix]
        assert max(days) < min(validation)
        threads = plan["gpu_cpu_threads"] if config["kind"] in NEURAL else plan["cpu_threads"]
        with ExitStack() as limits:
            limits.enter_context(threadpool_limits(limits=threads))
            limits.enter_context(threadpool_limits(limits=1, user_api="blas"))
            bundle = fit(config, data, days, plan, suffix)
            rows = np.flatnonzero(data.trade_date.isin(validation).to_numpy())
            scores = predict(bundle, data, rows, device="cpu")
        model_path = OUT/"models"/f"{stem}.joblib"
        joblib.dump(bundle, str(model_path)+".tmp", compress=3)
        Path(str(model_path)+".tmp").replace(model_path)
        score_path = OUT/"predictions"/f"{stem}.parquet"
        scores.to_parquet(str(score_path)+".tmp", index=False)
        Path(str(score_path)+".tmp").replace(score_path)
        result = dict(stem=stem, elapsed=time.monotonic()-start, training_dates=days, validation_dates=validation,
                      features=len(bundle["preprocess"]["current"]["features"]), pid=os.getpid(),
                      plan_hash=digest(OUT/"experiment_plan.json"),
                      files={str(p.relative_to(OUT)): digest(p) for p in (model_path, score_path)})
        dump(checkpoint, result)
        return result


def execute(plan, stages):
    """独立CPU/GPU任务池同时排队，避免多网络互抢显存和CPU过度订阅。"""
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=plan["cpu_workers"], max_tasks_per_child=1, mp_context=context) as cpu, \
         ProcessPoolExecutor(max_workers=plan["gpu_workers"], max_tasks_per_child=1, mp_context=context) as gpu:
        futures = {}
        for config in plan["configs"]:
            pool = gpu if config["kind"] in NEURAL else cpu
            for suffix in stages:
                futures[pool.submit(train_task, config, suffix, plan)] = (config["id"], suffix)
        for i, future in enumerate(as_completed(futures), 1):
            result = future.result()
            print(f"训练完成 {i}/{len(futures)} {result}", flush=True)


def evaluate_task(config, plan):
    """16日校准→17日选规则→18日核验；完整保存网格便于复核。"""
    data = pd.read_parquet(ROOT/plan["dataset_path"])
    books = joblib.load(ROOT/plan["books_path"])
    fees, execution = Fees(**plan["fees"]), Execution(**plan["execution"])
    name = config["id"]
    scores = [pd.read_parquet(OUT/"predictions"/f"{name}_{day}.parquet") for day in DATES[1:4]]
    cals = {key: calibrate(pd.concat(scores[:n], ignore_index=True), data)
            for key, n in (("before17", 1), ("before18", 2), ("final", 3))}
    dump(OUT/"calibration"/f"{name}.json", cals)
    record = dict(id=name, family=config["kind"] if config["kind"] not in NEURAL else "neural")
    for k, day in enumerate((16, 17, 18)):
        bundle = joblib.load(OUT/"models"/f"{name}_{DATES[k+1]}.joblib")
        cal = None if day==16 else cals[f"before{day}"]
        record[f"metric{day}"] = metrics(scores[k], data, bundle, cal)
        record[f"raw{day}"] = metrics(scores[k], data, bundle)
    grid = []
    for policy in plan["policies"]:
        trades, audit = simulate(scores[1], books, fees, policy, cals["before17"], execution)
        grid.append(dict(policy=policy, **statistics(trades, audit)))
    # 门控前可以展示少量诊断交易，但不把零交易胜率或小样本收益当成资格。
    enough = [g for g in grid if g["trades"]>=5 and g["unresolved_positions"]==0]
    active = [g for g in grid if g["trades"]>0 and g["unresolved_positions"]==0]
    choice = max(enough or active or grid, key=lambda g: (g["utility"], -g["trades"], g["policy"]["id"]))
    trades, audit = simulate(scores[2], books, fees, choice["policy"], cals["before18"], execution)
    stat18 = statistics(trades, audit)
    record.update(grid17=grid, selected17=choice, stat18=stat18,
                  gate=all(s["trades"]>=5 and s["net_cny"]>0 and s["unresolved_positions"]==0 for s in (choice, stat18)))
    dump(OUT/"search"/f"{name}.json", record)
    return record


def final_evaluation(plan, records, frozen):
    """全方案后三日透明对照，但禁止依据最终三日重新选型。"""
    data = pd.read_parquet(ROOT/plan["dataset_path"])
    books = joblib.load(ROOT/plan["books_path"])
    fees, ex = Fees(**plan["fees"]), Execution(**plan["execution"])
    forecasts, strategies, daily = [], [], []
    for record in records:
        name = record["id"]
        bundle = joblib.load(OUT/"models"/f"{name}_final.joblib")
        scores = pd.read_parquet(OUT/"predictions"/f"{name}_final.parquet")
        cal = read(OUT/"calibration"/f"{name}.json")["final"]
        for day in ["后三日"]+DATES[4:]:
            s = scores if day=="后三日" else scores[scores.trade_date==day]
            for label, calibration in (("原始", None), ("历史校准", cal)):
                forecasts.append(dict(模型=name, 家族=record["family"], 阶段=day, 口径=label,
                                      **metrics(s, data, bundle, calibration)))
        policy = record["selected17"]["policy"]
        for scenario, execution in (("默认", ex), ("延迟500ms", replace(ex, latency=.5)),
                                     ("每边2跳", replace(ex, slip_ticks=2))):
            trades, audit = simulate(scores, books, fees, policy, cal, execution)
            stem = f"{name}_{scenario}"
            trades.to_csv(OUT/"trades"/f"{stem}.csv", index=False, encoding="utf-8-sig")
            dump(OUT/"trades"/f"{stem}.json", audit)
            strategies.append(dict(模型=name, 规则=policy["id"], 场景=scenario, **statistics(trades, audit)))
            if scenario=="默认":
                for day in DATES[4:]:
                    t = trades[trades.trade_date==day]
                    daily.append(dict(模型=name, 日期=day, 笔数=len(t), 净收益元=float(t.net_cny.sum()),
                                      胜率=float((t.net_cny>0).mean()) if len(t) else None))
    pd.DataFrame(forecasts).to_csv(OUT/"预测结果.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(strategies).to_csv(OUT/"策略结果.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(daily).to_csv(OUT/"逐日策略.csv", index=False, encoding="utf-8-sig")
    dump(OUT/"summary.json", dict(completed=True, models=len(records), horizon=8, frozen=frozen,
                                  independent_unseen=False, account_fee_confirmed=fees.account_confirmed))


def main(prepare_only=False):
    """计划可单独准备，所有完整模型任务支持中断恢复。"""
    OUT.mkdir(exist_ok=True)
    for folder in ("models", "predictions", "logs", "checkpoints", "calibration", "search", "trades"):
        (OUT/folder).mkdir(exist_ok=True)
    path = OUT/"experiment_plan.json"
    if not path.exists():
        dump(path, plan_experiment())
    plan = read(path)
    check_plan(plan)
    if prepare_only:
        print("第十版计划已冻结，尚未训练。", flush=True)
        return
    print("开始A/B和深度模型并行：3个CPU任务×5线程 + 1个GPU任务，BLAS单线程。", flush=True)
    execute(plan, DATES[1:4])
    records = []
    with ProcessPoolExecutor(max_workers=3, max_tasks_per_child=1, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(evaluate_task, config, plan) for config in plan["configs"]]
        for future in as_completed(futures):
            record = future.result()
            records.append(record)
            print(f"前推评价完成 {record['id']} 门控={record['gate']}", flush=True)
    records.sort(key=lambda r: r["id"])
    dump(OUT/"search_evaluation.json", records)
    frozen = select(records)
    dump(OUT/"frozen_selection.json", frozen)
    print(f"冻结选择：{frozen}", flush=True)
    execute(plan, ["final"])
    final_evaluation(plan, records, frozen)
    dump(OUT/"output_manifest.json", {str(p.relative_to(OUT)): digest(p) for p in OUT.rglob("*")
                                      if p.is_file() and p.name!="output_manifest.json" and p.parent.name!="logs"})
    print("第十版训练和回测全部完成，下一步运行独立审计。", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="第十版8秒净收益并行研究")
    parser.add_argument("--prepare-only", action="store_true")
    main(parser.parse_args().prepare_only)
