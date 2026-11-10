"""先冻结四组模型和六条规则，再完成训练、历史选型与同成本回测。"""

from common13 import *
from model13 import configurations, train, infer, calibrate, adjust
from rules13 import RULES, directions, scores as rule_scores
from run12 import score_metrics
from policy_v10 import statistics
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import multiprocessing
import argparse
import time


def plan_experiment():
    """看过七日图像后形成的假设属于回溯研究，不能标成独立样本外。"""
    for directory in ("models", "predictions", "adjusted", "calibration", "checkpoints", "trades"):
        (OUT/directory).mkdir(parents=True, exist_ok=True)
    if (OUT/"plan.json").exists():
        plan = read(OUT/"plan.json")
        for name, h in {**plan["inputs"], **plan["code"]}.items():
            assert digest(ROOT/name) == h, name
        return plan
    prepared = read(OUT/"prepared.json")
    assert prepared["dataset_hash"] == digest(OUT/"data.parquet")
    assert prepared["source_code_hash"] == digest(Path(__file__).with_name("features13.py"))
    files = ["output_v13/data.parquet", "output_v13/prepared.json", "output_v11/stage4/labels_take2_stop10.parquet",
             "output_v11/本轮最终清单.json", "output_v12/本轮最终清单.json"]
    plan = dict(configs=configurations(),rules=RULES,new_features=prepared["new_features"],base_features=PLAN11["features"],
                folds=FOLDS,workers=3,threads=4,policy="take2_stop10",fees=asdict(FEES),execution=asdict(EX),thresholds=[0.,.5,1.],
                event_gate="本次买卖一报价变化，且历史5秒成交速率/前55秒速率>=2，或5秒绝对位移>=2跳，或时段开盘5分钟内；片段历史>=30秒",
                hypothesis=["分钟趋势和增减仓耦合", "放量突破和衰竭区分", "开盘状态与事件专家"],
                prediction_selection="17/18日金额AP除以金额基准的均值减0.25倍样本标准差",
                strategy_selection="17日选择非负门槛，18日验证；两日各至少5笔且扣费净收益均正才允许主动交易",
                rules_selection="规则固定，无阈值搜索；17/18日净收益减0.25倍盯市回撤的均值排序，部署仍需两日门控",
                selection_days=DATES[2:4],evaluation_days=DATES[4:],independent_unseen=False,
                visual_hypotheses_used_all_seven_days=True,
                inputs={f:digest(ROOT/f) for f in files},
                code={str(p.relative_to(ROOT)):digest(p) for p in Path(__file__).parent.glob("*.py")})
    dump(OUT/"plan.json", plan)
    return plan


def task(config, suffix):
    """每个任务只拟合对应历史折，检查点绑定计划与模型哈希。"""
    stem = f"{config['id']}_{suffix}"
    checkpoint = OUT/"checkpoints"/f"{stem}.json"
    if checkpoint.exists():
        c = read(checkpoint)
        assert c["plan_hash"] == digest(OUT/"plan.json")
        for name, h in c["files"].items():
            assert digest(OUT/name) == h
        return c
    start = time.monotonic()
    plan = read(OUT/"plan.json")
    d, lab = load_data(), load_labels()
    days, valid, _ = next(f for f in FOLDS if f[2] == suffix)
    future = d[d.trade_date.isin(valid)]
    b = train(config, d, lab, days, int(future.ts_ns.min()), plan["new_features"])
    s = infer(b, future, reference(suffix, raw=True))
    joblib.dump(b, OUT/"models"/f"{stem}.joblib")
    s.to_parquet(OUT/"predictions"/f"{stem}.parquet", index=False)
    c = dict(id=stem,seconds=time.monotonic()-start,rows=b["training_rows"],counts=b["counts"],
             features=len(b["preprocess"]["features"]),last_decision_ns=b["last_decision_ns"],last_exit_ns=b["last_exit_ns"],
             plan_hash=digest(OUT/"plan.json"),files={f"{folder}/{stem}.{ext}":digest(OUT/folder/f"{stem}.{ext}")
                                                    for folder,ext in (("models","joblib"),("predictions","parquet"))})
    dump(checkpoint,c)
    return c


def conditional_study(data, labels):
    """在冻结规则下按状态报告机会率、方向收益和独立片段数，不反向调参。"""
    records = []
    signal_map = directions(data)
    label = labels.set_index("ts_ns").loc[data.ts_ns]
    finite = np.isfinite(label[["net_long","net_short"]]).all(axis=1).to_numpy()
    known = eligible(data).to_numpy() & finite
    for day, g in data.groupby("trade_date", sort=True):
        ix = g.index.to_numpy()
        for name, active in (("全部", np.ones(len(data),bool)), ("事件", data.v13_event.to_numpy(bool)),
                             ("非事件", ~data.v13_event.to_numpy(bool)),
                             ("开盘5分钟",data.v13_opening.to_numpy(bool))):
            selected = ix[known[ix]&active[ix]]
            if not len(selected):
                continue
            y = label[["net_long","net_short"]].to_numpy(float)[selected]
            records.append(dict(交易日=day,状态=name,时点数=len(selected),盈利方向数=int((y>0).sum()),
                                盈利方向比例=float((y>0).mean()),两侧平均净跳=float(y.mean())))
        for name, direction in signal_map.items():
            selected = ix[known[ix]&(direction[ix]!=0)]
            if not len(selected):
                continue
            direction_y = np.where(direction[selected]>0, label.net_long.to_numpy()[selected],label.net_short.to_numpy()[selected])
            times = data.ts_ns.to_numpy()[selected]
            sessions = data.session_id.to_numpy()[selected]
            cluster = np.r_[True,(np.diff(times)>8*10**9)|(sessions[1:]!=sessions[:-1])|(direction[selected][1:]!=direction[selected][:-1])]
            records.append(dict(交易日=day,状态=name,时点数=len(selected),盈利方向数=int((direction_y>0).sum()),
                                盈利方向比例=float((direction_y>0).mean()),两侧平均净跳=float(direction_y.mean()),同向信号片段=int(cluster.sum())))
    csv(OUT/"条件形态诊断.csv",pd.DataFrame(records))


def evaluate(plan):
    """先做早期选型并冻结，再看后三日；规则诊断和获批策略严格分开。"""
    d, labels = load_data(), load_labels()
    measures, models, choices = [], {}, []
    for config in plan["configs"]:
        past, scores = [], {}
        for _, _, suffix in FOLDS:
            raw = pd.read_parquet(OUT/"predictions"/f"{config['id']}_{suffix}.parquet")
            cal = calibrate(pd.concat(past,ignore_index=True),labels) if past else None
            joblib.dump(cal,OUT/"calibration"/f"{config['id']}_{suffix}.joblib")
            s = adjust(raw,cal,reference(suffix))
            s.to_parquet(OUT/"adjusted"/f"{config['id']}_{suffix}.parquet",index=False)
            scores[suffix] = s
            if suffix != "final":
                past.append(raw)
        models[config["id"]] = scores
    models["v11_cat"] = {suffix:reference(suffix) for _,_,suffix in FOLDS}
    for name, scores in models.items():
        for suffix in DATES[1:4]:
            measures.append(dict(model=name,phase=suffix,scope="全部",**score_metrics(scores[suffix],labels)))
    early = pd.DataFrame(measures)
    early = early[early.phase.isin(DATES[2:4])].copy()
    early["lift"] = early.payoff_ap/early.payoff_base
    rank = early.groupby("model").lift.agg(["mean","std"])
    rank["selection_score"] = rank["mean"]-.25*rank["std"]
    rank = rank.sort_values("selection_score",ascending=False,kind="stable")
    strategies = {name:dict(kind="model",scores=scores) for name,scores in models.items()}
    for name, direction in directions(d).items():
        all_scores = rule_scores(d,direction)
        strategies[name] = dict(kind="rule",scores={suffix:all_scores[all_scores.trade_date.isin(valid)].reset_index(drop=True) for _,valid,suffix in FOLDS})
    for name, item in strategies.items():
        grid = []
        for threshold in (plan["thresholds"] if item["kind"]=="model" else [0.]):
            t,a = simulate(item["scores"][DATES[2]],labels,threshold)
            grid.append(dict(threshold=threshold,**statistics(t,a)))
        active = [g for g in grid if g["trades"]>=5 and g["unresolved_positions"]==0]
        selected = max(active,key=lambda x:(x["utility"],-x["threshold"])) if active else grid[0]
        t,a = simulate(item["scores"][DATES[3]],labels,selected["threshold"])
        checked = statistics(t,a)
        approved = selected["trades"]>=5 and checked["trades"]>=5 and selected["net_cny"]>0 and checked["net_cny"]>0 and checked["unresolved_positions"]==0
        choices.append(dict(name=name,kind=item["kind"],threshold=selected["threshold"],grid17=grid,chosen17=selected,check18=checked,approved=approved,
                            historical_utility=(selected["utility"]+checked["utility"])/2))
    rule_rank = sorted([c for c in choices if c["kind"]=="rule"],key=lambda c:(-c["historical_utility"],c["name"]))
    approved = [c for c in choices if c["approved"]]
    selection = dict(prediction_candidate=str(rank.index[0]),prediction_rank=rank.reset_index().to_dict("records"),
                     rule_candidate=rule_rank[0]["name"],choices=choices,independent_unseen=False,
                     production_policy=max(approved,key=lambda c:c["historical_utility"])["name"] if approved else "cash")
    dump(OUT/"frozen_selection.json",selection)
    trades_rows,daily_rows = [],[]
    for choice in choices:
        name = choice["name"]
        for suffix,s in strategies[name]["scores"].items():
            t,a = simulate(s,labels,choice["threshold"])
            if choice["kind"]=="rule":
                t["predicted_net_ticks"] = np.nan
                t["signal_interpretation"] = "规则方向指令，非模型净收益预测"
            csv(OUT/"trades"/f"{name}_{suffix}.csv",t)
            dump(OUT/"trades"/f"{name}_{suffix}.json",a)
            trades_rows.append(dict(strategy=name,kind=choice["kind"],phase=suffix,approved=choice["approved"],threshold=choice["threshold"],
                                    result_type="候选诊断，非获批交易" if not choice["approved"] else "历史门控通过候选",**statistics(t,a)))
            for day in sorted(s.trade_date.unique()):
                z = t[t.trade_date==day]
                daily_rows.append(dict(strategy=name,kind=choice["kind"],date=day,trades=len(z),net_cny=float(z.net_cny.sum()),
                                       wins=int((z.net_cny>0).sum()),win_rate=float((z.net_cny>0).mean()) if len(z) else None))
            if choice["kind"]=="model":
                current = d.set_index("ts_ns").loc[s.ts_ns]
                event = current.v13_event.to_numpy(bool)
                if suffix=="final":
                    measures.append(dict(model=name,phase=suffix,scope="全部",**score_metrics(s,labels)))
                    for day,g in s.groupby("trade_date",sort=True):
                        measures.append(dict(model=name,phase=day,scope="全部",**score_metrics(g,labels)))
                for scope,mask in (("事件",event),("非事件",~event)):
                    if mask.any():
                        measures.append(dict(model=name,phase=suffix,scope=scope,**score_metrics(s[mask],labels)))
    csv(OUT/"预测指标.csv",pd.DataFrame(measures))
    csv(OUT/"策略回测.csv",pd.DataFrame(trades_rows))
    csv(OUT/"逐日回测.csv",pd.DataFrame(daily_rows))
    conditional_study(d,labels)
    dump(OUT/"complete.json",dict(completed=True,trained_models=16,prediction_candidate=selection["prediction_candidate"],
                                  rule_candidate=selection["rule_candidate"],production_policy=selection["production_policy"],independent_unseen=False))
    print("早期预测候选",selection["prediction_candidate"],"规则候选",selection["rule_candidate"],"门控",selection["production_policy"],flush=True)
    print(pd.DataFrame(measures).query("phase=='final' and scope=='全部'")[["model","event_ap","payoff_ap","max_net","positive_predictions"]].to_string(index=False),flush=True)
    print(pd.DataFrame(trades_rows).query("phase=='final'")[["strategy","trades","net_cny","win_rate","approved"]].to_string(index=False),flush=True)


def main():
    """按用户授权直接训练，最多三进程，每进程四线程，结束后立即回测。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluate-only",action="store_true")
    args = parser.parse_args()
    plan = plan_experiment()
    if not args.evaluate_only:
        with ProcessPoolExecutor(max_workers=3,max_tasks_per_child=1,mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = [pool.submit(task,c,suffix) for c in plan["configs"] for _,_,suffix in FOLDS]
            for i,future in enumerate(as_completed(jobs),1):
                r = future.result()
                print(f"完成 {i}/16 {r['id']}，训练样本 {r['rows']}，耗时 {r['seconds']:.1f}秒",flush=True)
    evaluate(plan)


if __name__ == "__main__":
    main()
