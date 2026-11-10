"""数值库崩溃后的可追溯恢复：复用完整检查点，BLAS单线程并隔离工作进程。"""

import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="3"

from contextlib import ExitStack
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing
import time
import joblib
import pandas as pd
from threadpoolctl import threadpool_limits as original_limits
import run_v9 as runner
from env_v9 import *


def limits(limits):
    """保持树模型线程预算，单独把BLAS内核约束为1，避免混合库段错误。"""
    stack=ExitStack()
    stack.enter_context(original_limits(limits=limits))
    stack.enter_context(original_limits(limits=1,user_api="blas"))
    return stack


# 原训练函数只替换运行时线程上下文，冻结源码和模型参数不改写。
runner.threadpool_limits=limits


def task(config,plan,phase):
    """新进程内执行单个原版任务，执行后进程退出释放所有数值库状态。"""
    return runner.task(config,plan,phase)


def execute(configs,plan,phase):
    """先验证完整检查点，再按任务隔离恢复未完成模型。"""
    pending=[]
    for config in configs:
        checkpoint=OUT/"checkpoints"/f"{phase}_{config['id']}.json"
        if checkpoint.exists():
            records=read(checkpoint)
            assert len(records)==(3 if phase=="search" else 1)
            suffixes=DATES[1:4] if phase=="search" else ["final"]
            for suffix in suffixes:
                bundle=joblib.load(OUT/"models"/f"{config['id']}_{suffix}.joblib")
                assert bundle["config"]==config
                scores=pd.read_parquet(OUT/"predictions"/f"{config['id']}_{suffix}.parquet")
                assert len(scores)>0 and scores.ts_ns.is_unique
            print(f"复用完整检查点 {phase} {config['id']}",flush=True)
        else:
            pending.append(config)
            # 只有尚无完整检查点的半成品才移至归档，不删除或覆盖旧实验。
            archive=OUT/"recovery_partial"/f"{time.time_ns()}_{config['id']}"
            for folder,extension in (("models","joblib"),("predictions","parquet")):
                suffixes=DATES[1:4] if phase=="search" else ["final"]
                for suffix in suffixes:
                    path=OUT/folder/f"{config['id']}_{suffix}.{extension}"
                    if path.exists():
                        archive.mkdir(parents=True,exist_ok=True)
                        path.rename(archive/path.name)
    if not pending:
        return
    with ProcessPoolExecutor(max_workers=plan["workers"],max_tasks_per_child=1,mp_context=multiprocessing.get_context("spawn")) as pool:
        futures=[pool.submit(task,c,plan,phase) for c in pending]
        for i,future in enumerate(as_completed(futures),1):
            print(f"恢复 {phase} {i}/{len(futures)} {future.result()}",flush=True)


def main():
    """记录恢复前哈希及线程变更原因，全部统计仍调用冻结原版函数。"""
    plan=read(OUT/"experiment_plan.json")
    for manifest in (plan["inputs"],plan["code"],plan["upstream_code"]):
        for name,value in manifest.items():
            assert digest(ROOT/name)==value,name
    recovery=OUT/"recovery.json"
    if not recovery.exists():
        dump(recovery,{"reason":"dmesg记录SciPy OpenBLAS段错误，原进程池BrokenProcessPool，无OOM证据",
                       "blas_threads":1,"max_tasks_per_child":1,"model_parameters_changed":False,
                       "source_sha256":digest(__file__),"kept_files":{str(p.relative_to(OUT)):digest(p) for folder in ("models","predictions","checkpoints") for p in (OUT/folder).glob("*")}})
    execute(plan["configs"],plan,"search")
    runner.make_ensembles(plan["ensembles"],DATES[1:4])
    records=[]
    names=[c["id"] for c in plan["configs"]+plan["ensembles"]]
    with ProcessPoolExecutor(max_workers=plan["workers"],max_tasks_per_child=1,mp_context=multiprocessing.get_context("spawn")) as pool:
        futures=[pool.submit(runner.evaluate_model,name,plan) for name in names]
        for i,future in enumerate(as_completed(futures),1):
            result=future.result()
            records.extend(result)
            print(f"恢复搜索回测 {i}/{len(names)} {result[0]['id']}",flush=True)
    records.sort(key=lambda r:(r["horizon"],r["id"]))
    dump(OUT/"search_evaluation.json",records)
    frozen=runner.selection(records)
    dump(OUT/"frozen_selection.json",frozen)
    pd.DataFrame([{"模型":r["id"],"期限秒":r["horizon"],"17日平衡准确率":r["metric17"]["balanced_accuracy"],
        "18日平衡准确率":r["metric18"]["balanced_accuracy"],"17日RMSE":r["metric17"]["rmse"],"18日RMSE":r["metric18"]["rmse"],
        "规则":r["selected17"]["policy"]["id"],"17日笔数":r["selected17"]["trades"],"17日净收益":r["selected17"]["net_cny"],
        "18日笔数":r["stat18"]["trades"],"18日净收益":r["stat18"]["net_cny"],"通过门控":r["gate"]} for r in records]).to_csv(OUT/"前推比较.csv",index=False,encoding="utf-8-sig")
    needed={item[k] for item in frozen.values() for k in ("direction","net","candidate","policy")}-{"cash"}
    recipes=[r for r in plan["ensembles"] if r["id"] in needed]
    for recipe in recipes:
        needed.update(recipe["members"])
    # 最终小网络逐个执行，保证GPU仍只有一项任务；CPU任务继续进程隔离并行。
    selected=[c for c in plan["configs"] if c["id"] in needed]
    execute([c for c in selected if c["kind"] not in runner.NEURAL],plan,"final")
    for config in selected:
        if config["kind"] in runner.NEURAL:
            execute([config],plan,"final")
    runner.make_ensembles(recipes,["final"])
    with limits(plan["threads"]):
        runner.final_evaluation(plan,frozen)
    dump(OUT/"output_manifest.json",{str(p.relative_to(OUT)):digest(p) for p in OUT.rglob("*") if p.is_file() and p.name!="output_manifest.json"})
    print("恢复训练、冻结选型和最终回测全部完成。",flush=True)


if __name__=="__main__":
    main()
