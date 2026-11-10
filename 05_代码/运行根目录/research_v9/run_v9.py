"""第九版固定预算前推训练入口：CPU模型并行，单GPU串行训练小网络。"""

import os
os.environ.setdefault("OMP_NUM_THREADS","3")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("MKL_NUM_THREADS","1")

import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from contextlib import ExitStack
import multiprocessing
from dataclasses import replace
import time
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from env_v9 import *
from data_v9 import prepare
from model_v9 import configurations,NEURAL,fit,predict
from policy_v9 import policies,calibrate,metrics,simulate,statistics

ENSEMBLES=[{"id":"tree_mean","members":["lgb96","cat96","extra96"],"discount":0.},
           {"id":"sequence_mean","members":["gru32","tcn64","attention128"],"discount":0.},
           {"id":"hybrid_cautious","members":["lgb96","cat96","extra96","gru32","tcn64","attention128"],"discount":.5}]
_DATA=None


def data():
    """每工作进程只加载一次数据，避免每模型重读宽表。"""
    global _DATA
    if _DATA is None:
        _DATA=pd.read_parquet(OUT/"dataset.parquet")
    return _DATA


def task(config,plan,phase):
    """一个模型内顺序处理各折，所有冻结预测统一CPU推理保存。"""
    d=data()
    splits=[(DATES[:i],[DATES[i]]) for i in (1,2,3)] if phase=="search" else [(DATES[:4],DATES[4:])]
    records=[]
    with threadpool_limits(limits=plan["threads"]):
        for days,validation in splits:
            suffix=validation[0] if phase=="search" else "final"
            start=time.monotonic()
            bundle=fit(config,d,days,plan,plan["threads"])
            joblib.dump(bundle,OUT/"models"/f"{config['id']}_{suffix}.joblib")
            rows=np.flatnonzero(d.trade_date.isin(validation).to_numpy())
            scores=predict(bundle,d,rows,device="cpu")
            scores.to_parquet(OUT/"predictions"/f"{config['id']}_{suffix}.parquet",index=False)
            records.append({"training_dates":bundle["training_dates"],"validation_dates":validation,"training_rows":bundle["training_rows"],
                            "training_last_ns":bundle["training_last_ns"],"features":bundle["preprocess"]["current"]["features"],
                            "epochs":bundle.get("epochs"),"elapsed_seconds":time.monotonic()-start})
            print(f"{phase} {config['id']} {days} → {validation}，{len(records[-1]['features'])}因子，{time.monotonic()-start:.1f}秒",flush=True)
    dump(OUT/"checkpoints"/f"{phase}_{config['id']}.json",records)
    return config["id"]


def execute(configs,plan,phase):
    """3个CPU任务加1个GPU任务，总计最多12线程，不并发占用同一GPU。"""
    with ExitStack() as stack:
        cpu=stack.enter_context(ProcessPoolExecutor(max_workers=plan["workers"],mp_context=multiprocessing.get_context("spawn")))
        gpu=stack.enter_context(ProcessPoolExecutor(max_workers=1,mp_context=multiprocessing.get_context("spawn")))
        futures=[]
        for config in configs:
            pool=gpu if config["kind"] in NEURAL else cpu
            futures.append(pool.submit(task,config,plan,phase))
        for i,future in enumerate(as_completed(futures),1):
            print(f"{phase} 完成{i}/{len(futures)}：{future.result()}",flush=True)


def combine(recipe,scores):
    """固定概率均值及净收益分歧折扣，不在最终日训练集成权重。"""
    reference=scores[0]
    value_columns=[c for c in reference if c.startswith(("p_","net_"))]
    meta=[c for c in reference if c not in value_columns]
    result=reference[meta].copy()
    for s in scores[1:]:
        pd.testing.assert_frame_equal(reference[meta],s[meta])
    values=np.stack([s[value_columns].to_numpy() for s in scores])
    result[value_columns]=values.mean(0)
    net_cols=[c for c in value_columns if c.startswith("net_")]
    result[net_cols]-=recipe["discount"]*np.stack([s[net_cols].to_numpy() for s in scores]).std(0)
    return result


def make_ensembles(recipes,stages):
    """保存完整组合预测，元数据覆盖必须一致。"""
    for recipe in recipes:
        for suffix in stages:
            scores=[pd.read_parquet(OUT/"predictions"/f"{m}_{suffix}.parquet") for m in recipe["members"]]
            combined=combine(recipe,scores)
            combined.to_parquet(OUT/"predictions"/f"{recipe['id']}_{suffix}.parquet",index=False)


def evaluate_model(name,plan):
    """16日前推预测校准→17日选规则→18日核验；参数不读22～24日。"""
    d=data()
    books=joblib.load(ROOT/plan["books_path"])
    fees,ex=Fees(**plan["fees"]),Execution(**plan["execution"])
    scores=[pd.read_parquet(OUT/"predictions"/f"{name}_{day}.parquet") for day in DATES[1:4]]
    rows=[]
    with threadpool_limits(limits=plan["threads"]):
        for h in HS:
            cal16=calibrate(scores[0],d,h)
            cal17=calibrate(pd.concat(scores[:2],ignore_index=True),d,h)
            cal18=calibrate(pd.concat(scores,ignore_index=True),d,h)
            dump(OUT/"calibration"/f"{name}_{h}.json",{"before17":cal16,"before18":cal17,"final":cal18})
            measured=[metrics(s,d,h,c) for s,c in zip(scores,[None,cal16,cal17],strict=True)]
            raw=[metrics(s,d,h,None) for s in scores]
            grid=[]
            for policy in plan["policies"]:
                t,a=simulate(scores[1],books,fees,h,policy,cal16,ex)
                grid.append({"policy":policy,**statistics(t,a)})
            enough=[g for g in grid if g["trades"]>=5 and g["unresolved_positions"]==0]
            active=[g for g in grid if g["trades"]>0 and g["unresolved_positions"]==0]
            choice=max(enough or active or grid,key=lambda g:(g["utility"],-g["trades"],g["policy"]["id"]))
            t,a=simulate(scores[2],books,fees,h,choice["policy"],cal17,ex)
            stat18=statistics(t,a)
            gate=all(s["net_cny"]>0 and s["trades"]>=5 and s["unresolved_positions"]==0 for s in (choice,stat18))
            rows.append({"id":name,"horizon":h,"metric16":measured[0],"metric17":measured[1],"metric18":measured[2],
                         "raw16":raw[0],"raw17":raw[1],"raw18":raw[2],"grid17":grid,"selected17":choice,"stat18":stat18,"gate":gate})
    dump(OUT/"search"/f"{name}.json",rows)
    return rows


def selection(records):
    """预测方向赢家、收益预测赢家、诊断候选、通过门控策略分别冻结。"""
    chosen={}
    for h in HS:
        group=[r for r in records if r["horizon"]==h]
        def score(r):
            values=[r["metric17"]["balanced_accuracy"],r["metric18"]["balanced_accuracy"]]
            return np.mean(values)-.25*np.std(values)
        direction=max(group,key=lambda r:(score(r),-r["metric18"]["log_loss"],r["id"]))
        net=min(group,key=lambda r:(np.mean([r["metric17"]["rmse"],r["metric18"]["rmse"]]),r["id"]))
        active=[r for r in group if r["selected17"]["trades"]>0]
        candidate=max(active or group,key=lambda r:(r["stat18"]["utility"],r["selected17"]["utility"],r["id"]))
        approved=[r for r in group if r["gate"]]
        policy=max(approved,key=lambda r:(min(r["stat18"]["utility"],r["selected17"]["utility"]),r["id"])) if approved else None
        chosen[str(h)]={"direction":direction["id"],"net":net["id"],"candidate":candidate["id"],
                       "candidate_policy":candidate["selected17"]["policy"],"policy":policy["id"] if policy else "cash",
                       "policy_rule":policy["selected17"]["policy"] if policy else None}
    return chosen


def final_evaluation(plan,frozen):
    """最终三日只使用已冻结模型、校准和规则，另报成本压力及逐日盈亏。"""
    d=data()
    books=joblib.load(ROOT/plan["books_path"])
    fees,ex=Fees(**plan["fees"]),Execution(**plan["execution"])
    forecast_rows,trade_rows,daily_rows=[],[],[]
    for h in HS:
        choice=frozen[str(h)]
        names={choice[k] for k in ("direction","net","candidate","policy")}-{"cash"}
        for name in names:
            scores=pd.read_parquet(OUT/"predictions"/f"{name}_final.parquet")
            calibration=read(OUT/"calibration"/f"{name}_{h}.json")["final"]
            for stage,days in [("后三日",DATES[4:])]+[(day,[day]) for day in DATES[4:]]:
                s=scores[scores.trade_date.isin(days)]
                forecast_rows.append({"模型":name,"期限秒":h,"阶段":stage,"方向赢家":name==choice["direction"],
                                      "收益赢家":name==choice["net"],**metrics(s,d,h,calibration)})
        for label,name,policy in (("诊断候选",choice["candidate"],choice["candidate_policy"]),("冻结策略",choice["policy"],choice["policy_rule"])):
            if name=="cash":
                trade_rows.append({"期限秒":h,"口径":label,"模型":name,"场景":"默认","trades":0,"net_cny":0.,"fee_cny":0.,
                                   "win_rate":None,"mtm_drawdown":0.,"unresolved_positions":0})
                continue
            scores=pd.read_parquet(OUT/"predictions"/f"{name}_final.parquet")
            calibration=read(OUT/"calibration"/f"{name}_{h}.json")["final"]
            for scenario,execution in (("默认",ex),("延迟500ms",replace(ex,latency=.5)),("每边2跳",replace(ex,slip_ticks=2))):
                trades,audit=simulate(scores,books,fees,h,policy,calibration,execution)
                stem=f"{h}_{label}_{scenario}"
                trades.to_csv(OUT/"trades"/f"{stem}.csv",index=False,encoding="utf-8-sig")
                dump(OUT/"trades"/f"{stem}.json",audit)
                trade_rows.append({"期限秒":h,"口径":label,"模型":name,"规则":policy["id"],"场景":scenario,**statistics(trades,audit)})
                if scenario=="默认":
                    for day in DATES[4:]:
                        t=trades[trades.trade_date==day]
                        daily_rows.append({"期限秒":h,"口径":label,"模型":name,"日期":day,"trades":len(t),"net_cny":float(t.net_cny.sum()),
                                           "win_rate":float((t.net_cny>0).mean()) if len(t) else None})
    pd.DataFrame(forecast_rows).to_csv(OUT/"预测结果.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(trade_rows).to_csv(OUT/"策略结果.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(daily_rows).to_csv(OUT/"逐日策略.csv",index=False,encoding="utf-8-sig")
    dump(OUT/"summary.json",{"completed":True,"base_configurations":len(plan["configs"]),"ensembles":len(ENSEMBLES),
        "horizons":HS,"factor_pool":400,"frozen":frozen,"model_training_performed":True,"independent_unseen":False,
        "account_fee_confirmed":fees.account_confirmed,"final_fit_dates":DATES[:4],"evaluation_dates":DATES[4:]})
    print(pd.DataFrame(trade_rows).to_string(index=False),flush=True)


def main(args):
    """先保存不可变计划，再启动已获授权训练；异常后保留所有检查点。"""
    if (OUT/"experiment_plan.json").exists():
        raise FileExistsError("第九版已存在，不允许静默覆盖；请检查已有运行或创建新版本。")
    started=time.monotonic()
    plan=prepare()
    import torch
    plan.update({"configs":configurations(),"ensembles":ENSEMBLES,"policies":policies(),"workers":args.workers,"threads":args.threads,
                 "epochs":args.epochs,"device":"cuda" if torch.cuda.is_available() else "cpu","horizons":HS,
                 "calibration_start":DATES[1],"rule_selection_day":DATES[2],"model_selection_day":DATES[3],
                 "final_fit_dates":DATES[:4],"final_dates":DATES[4:],"independent_unseen":False,
                 "code":{str(p.relative_to(ROOT)):digest(p) for p in (ROOT/"research_v9").glob("*.py")},
                 "upstream_code":{str(p.relative_to(ROOT)):digest(p) for folder in ("research_v6","research_v7","src") for p in (ROOT/folder).glob("*.py")},
                 "inputs":{str(p.relative_to(ROOT)):digest(p) for p in [OUT/"dataset.parquet",ROOT/plan["books_path"],ROOT/"output_v8/dataset.parquet"]}})
    dump(OUT/"experiment_plan.json",plan)
    for folder in ("models","predictions","checkpoints","calibration","search","trades"):
        (OUT/folder).mkdir(exist_ok=True)
    execute(plan["configs"],plan,"search")
    make_ensembles(ENSEMBLES,DATES[1:4])
    names=[c["id"] for c in plan["configs"]+ENSEMBLES]
    records=[]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context("spawn")) as pool:
        tasks=[pool.submit(evaluate_model,name,plan) for name in names]
        for i,future in enumerate(as_completed(tasks),1):
            rows=future.result()
            records.extend(rows)
            print(f"搜索回测完成{i}/{len(names)}：{rows[0]['id']}",flush=True)
    records.sort(key=lambda r:(r["horizon"],r["id"]))
    dump(OUT/"search_evaluation.json",records)
    frozen=selection(records)
    dump(OUT/"frozen_selection.json",frozen)
    pd.DataFrame([{"模型":r["id"],"期限秒":r["horizon"],"17日平衡准确率":r["metric17"]["balanced_accuracy"],
        "18日平衡准确率":r["metric18"]["balanced_accuracy"],"17日RMSE":r["metric17"]["rmse"],"18日RMSE":r["metric18"]["rmse"],
        "规则":r["selected17"]["policy"]["id"],"17日笔数":r["selected17"]["trades"],"17日净收益":r["selected17"]["net_cny"],
        "18日笔数":r["stat18"]["trades"],"18日净收益":r["stat18"]["net_cny"],"通过门控":r["gate"]} for r in records]).to_csv(OUT/"前推比较.csv",index=False,encoding="utf-8-sig")
    needed={item[k] for item in frozen.values() for k in ("direction","net","candidate","policy")}-{"cash"}
    recipes=[r for r in ENSEMBLES if r["id"] in needed]
    for recipe in recipes:
        needed.update(recipe["members"])
    execute([c for c in plan["configs"] if c["id"] in needed],plan,"final")
    make_ensembles(recipes,["final"])
    final_evaluation(plan,frozen)
    dump(OUT/"output_manifest.json",{str(p.relative_to(OUT)):digest(p) for p in OUT.rglob("*") if p.is_file() and p.name!="output_manifest.json"})
    print(f"第九版完成，总耗时{time.monotonic()-started:.1f}秒",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description="第九版固定预算前推训练与回测")
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--threads",type=int,default=3)
    parser.add_argument("--epochs",type=int,default=10)
    args=parser.parse_args()
    if min(args.workers,args.threads,args.epochs)<1 or (args.workers+1)*args.threads>(os.cpu_count() or 1):
        raise ValueError("并行预算或轮数无效。")
    main(args)
