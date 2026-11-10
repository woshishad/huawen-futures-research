"""分阶段训练和评价；当前阶段完成后由研究结论决定下一阶段配置。"""

from common11 import *
import argparse
import time
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from sklearn.metrics import average_precision_score, brier_score_loss
from execution11 import outcomes, simulate, POLICIES
from model11 import fit, predict, calibrator, apply_calibration
from policy_v10 import calibrated


def metrics(scores, labels):
    """方向准确率不等价于盈利识别；同时报告概率排序、预期收益及分数尾部。"""
    lab = labels.set_index("ts_ns").loc[scores.ts_ns]
    keep = eligible(scores).to_numpy() & np.isfinite(lab[["net_long", "net_short"]]).all(axis=1).to_numpy()
    s, lab = scores.loc[keep].reset_index(drop=True), lab.loc[keep].reset_index(drop=True)
    y = lab[["net_long", "net_short"]].to_numpy(float)
    pred = s[["pred_long", "pred_short"]].to_numpy(float)
    positive = y > 0
    # 条件概率合成的事件分数与收益排序分开，参考模型没有盈利概率输出。
    event = s[["event_long", "event_short"]].to_numpy(float) if "event_long" in s else pred
    best = pred.max(axis=1); side = pred.argmax(axis=1)
    actual = y[np.arange(len(y)), side]
    top = np.argsort(-best, kind="stable")[:max(1,int(np.ceil(len(s)*.01)))]
    result = dict(samples=len(s), filled=int(lab.filled.sum()), positive_sides=int(positive.sum()),
                  profit_rate=float(positive.mean()), event_ap=float(average_precision_score(positive.ravel(), event.ravel())) if positive.any() else 0.,
                  net_ap=float(average_precision_score(positive.ravel(), pred.ravel())) if positive.any() else 0.,
                  rmse=float(np.sqrt(np.mean((y-pred)**2))), max_net=float(best.max()), positive_predictions=int((best>0).sum()),
                  top1_samples=len(top), top1_wins=int((actual[top]>0).sum()), top1_mean=float(actual[top].mean()),
                  opportunity_direction_hits=int(((actual>0)&positive.any(axis=1)).sum()), opportunity_points=int(positive.any(axis=1).sum()))
    if "event_long" in s:
        result.update(event_brier=float(brier_score_loss(positive.ravel(), event.ravel())),
                      fill_brier=float(brier_score_loss(lab.filled, s.p_fill)))
    else:
        result.update(event_brier=None, fill_brier=None)
    return result


def train_task(stage_path, config, suffix):
    """每个工作进程独立训练一折，检查点可恢复；不把评价日用于早停或选因子。"""
    path = Path(stage_path)
    plan = read(path / "plan.json")
    stem = f"{config['id']}_{suffix}"
    checkpoint = path / "checkpoints" / f"{stem}.json"
    if checkpoint.exists():
        old = read(checkpoint)
        assert old["plan_hash"] == digest(path/"plan.json")
        for file, expected in old["files"].items():
            assert digest(path/file)==expected
        return dict(id=stem, reused=True)
    d = pd.read_parquet(ROOT / plan["dataset"])
    lab = pd.read_parquet(path / f"labels_{config['policy']}.parquet")
    days, valid, _ = next(fold for fold in FOLDS if fold[2]==suffix)
    future = d[d.trade_date.isin(valid)].copy()
    start = time.monotonic()
    bundle = fit(config, d, lab, days, plan["features"], int(future.ts_ns.min()))
    scores = predict(bundle, future)
    joblib.dump(bundle, path / "models" / f"{stem}.joblib")
    scores.to_parquet(path / "predictions" / f"{stem}.parquet", index=False)
    record = dict(id=stem, seconds=time.monotonic()-start, dates=days, training_rows=bundle["training_rows"],
                  counts=bundle["counts"], features=len(bundle["preprocess"]["features"]), plan_hash=digest(path/"plan.json"),
                  files={f"{folder}/{stem}.{extension}":digest(path/folder/f"{stem}.{extension}") for folder,extension in (("models","joblib"),("predictions","parquet"))})
    dump(checkpoint, record)
    return record


def legacy_scores(suffix):
    """读取第十版冻结预测作基准，不重训或回填首日。"""
    s = pd.read_parquet(ROOT/"output_v10/predictions"/f"lgb_pool_{suffix}.parquet")
    cals = read(ROOT/"output_v10/calibration/lgb_pool.json")
    key = {DATES[1]:None,DATES[2]:"before17",DATES[3]:"before18","final":"final"}[suffix]
    mean, _ = calibrated(s, cals[key] if key else None)
    result = s[META].copy()
    result["pred_long"], result["pred_short"] = mean[:,0], mean[:,1]
    return result


def evaluate(path):
    """16日前推校准、17日选门槛、18日核验，之后冻结后再评估后三日。"""
    plan = read(path/"plan.json")
    measures, trades_rows, daily_rows, selections, audit_counts = [], [], [], [], []
    configs = plan["configs"] + ([dict(id="v10_lgb_reference",kind="reference",policy="fixed8")] if plan["stage"]==1 else [])
    final_pending = []
    for config in configs:
        name = config["id"]
        labels = pd.read_parquet(path/f"labels_{config['policy']}.parquet")
        past = []
        adjusted = {}
        for _, _, suffix in FOLDS:
            if config["kind"]=="reference":
                raw = scores = legacy_scores(suffix); cal = None
            else:
                raw = pd.read_parquet(path/"predictions"/f"{name}_{suffix}.parquet")
                cal = calibrator(pd.concat(past,ignore_index=True), labels) if past else None
                scores = apply_calibration(raw, cal)
                joblib.dump(cal, path/"calibration"/f"{name}_{suffix}.joblib")
            adjusted[suffix] = scores
            scores.to_parquet(path/"adjusted"/f"{name}_{suffix}.parquet",index=False)
            if suffix != "final":
                past.append(raw)
                for title, s in (("原始",raw),("历史校准",scores)):
                    measures.append(dict(model=name,policy=config["policy"],phase=suffix,calibration=title,**metrics(s,labels)))
        grid = []
        for threshold in (0.,.5,1.):
            t,a = simulate(adjusted[DATES[2]],labels,threshold)
            grid.append(dict(threshold=threshold,**statistics(t,a)))
        # 没有交易时保持最小经济门槛0，不能用任意平局选择声称找到了最佳参数。
        active = [g for g in grid if g["trades"]>=5 and g["unresolved_positions"]==0]
        chosen = max(active,key=lambda g:(g["utility"],-g["threshold"])) if active else grid[0]
        t18,a18 = simulate(adjusted[DATES[3]],labels,chosen["threshold"])
        check18 = statistics(t18,a18)
        gate = bool(chosen["trades"]>=5 and check18["trades"]>=5 and chosen["net_cny"]>0 and check18["net_cny"]>0 and check18["unresolved_positions"]==0)
        selections.append(dict(model=name,policy=config["policy"],threshold=chosen["threshold"],grid17=grid,check18=check18,active_approved=gate))
        final_pending.append((config,labels,adjusted,chosen,gate))
    # 在读取最后三日标签计算选型指标之前保存规则；跨阶段仍属于回顾研究。
    early = pd.DataFrame(measures)
    ranking = early[(early.calibration=="历史校准") & early.phase.isin(DATES[2:4])].copy()
    ranking["ap_lift"] = ranking.event_ap / ranking.profit_rate
    rank = ranking.groupby("model").ap_lift.mean().sort_values(ascending=False)
    freeze = dict(candidate=str(rank.index[0]), rank=rank.to_dict(), choices=selections,
                  independent_unseen=False, selection_dates=DATES[2:4])
    dump(path/"frozen_selection.json",freeze)
    for config,labels,adjusted,chosen,gate in final_pending:
        name=config["id"]
        for suffix,s in adjusted.items():
            t,a=simulate(s,labels,chosen["threshold"])
            csv(path/"trades"/f"{name}_{suffix}.csv",t)
            dump(path/"trades"/f"{name}_{suffix}.json",a)
            trades_rows.append(dict(model=name,policy=config["policy"],phase=suffix,threshold=chosen["threshold"],approved=gate,**statistics(t,a)))
            for day in sorted(s.trade_date.unique()):
                z=t[t.trade_date==day]
                daily_rows.append(dict(model=name,policy=config["policy"],date=day,trades=len(z),net_cny=float(z.net_cny.sum()),wins=int((z.net_cny>0).sum())))
            if suffix=="final":
                raw = pd.read_parquet(path/"predictions"/f"{name}_final.parquet") if config["kind"]!="reference" else s
                for title,z in (("原始",raw),("历史校准",s)):
                    for phase,sub in [("final",z)]+list(z.groupby("trade_date",sort=True)):
                        measures.append(dict(model=name,policy=config["policy"],phase=phase,calibration=title,**metrics(sub,labels)))
            # 回测产生真实交易时，核对标签中的实际报价和收益，包含纳秒精确匹配。
            for row in t.itertuples(index=False):
                label=labels.set_index("ts_ns").loc[row.decision_ns]
                side="long" if row.direction==1 else "short"
                assert row.entry_ns==int(label.entry_ns) and row.exit_ns==int(label[f"exit_{side}"])
                assert np.isclose(row.net_cny,label[f"net_{side}"]*TICK_VALUE)
                assert np.isclose(row.net_cny,row.direction*(row.exit_price-row.entry_price)*1000-row.fee_cny)
            audit_counts.append(dict(model=name,phase=suffix,trades_checked=len(t)))
    csv(path/"预测指标.csv",pd.DataFrame(measures)); csv(path/"策略结果.csv",pd.DataFrame(trades_rows)); csv(path/"逐日策略.csv",pd.DataFrame(daily_rows))
    dump(path/"evaluation_checks.json",audit_counts)
    return freeze


def prepare(stage, kinds, policies):
    """每阶段启动前冻结数据、因子、模型与退出规则，小规模对照避免无边界搜索。"""
    path=OUT/f"stage{stage}"
    path.mkdir(parents=True,exist_ok=True)
    for directory in ("models","predictions","adjusted","checkpoints","calibration","trades"):
        (path/directory).mkdir(exist_ok=True)
    plan_path=path/"plan.json"
    if plan_path.exists():
        plan=read(plan_path)
        assert plan["kinds"]==kinds and plan["policy_ids"]==policies
        for name,expected in plan["inputs"].items():
            assert digest(ROOT/name)==expected
        return path,plan
    d=load_base()
    dataset=OUT/"base.parquet"
    if not dataset.exists():
        d.to_parquet(dataset,index=False)
    books=joblib.load(ROOT/OLD["books_path"])
    for policy in policies:
        lab=outcomes(d,books,POLICIES[policy])
        if policy=="fixed8":
            for name in SIDES:
                np.testing.assert_allclose(lab[f"net_{name}"],d[f"target_8_{name}"],atol=1e-10,rtol=0,equal_nan=True)
                pd.testing.assert_series_equal(lab[f"exit_{name}"],d.target_8_exit_ns,check_names=False)
        lab.to_parquet(path/f"labels_{policy}.parquet",index=False)
        print(f"阶段{stage} 标签 {policy}：多头盈利{int((lab.net_long>0).sum())}，空头盈利{int((lab.net_short>0).sum())}，未知退出{int((lab.filled & lab.net_long.isna()).sum())}",flush=True)
    configs=[dict(id=f"{kind}_{policy}",kind=kind,policy=policy) for kind in kinds for policy in policies]
    files=[str(dataset.relative_to(ROOT)),OLD["books_path"],"output_v10/experiment_plan.json"]+[str((path/f"labels_{p}.parquet").relative_to(ROOT)) for p in policies]
    plan=dict(stage=stage,kinds=kinds,policy_ids=policies,configs=configs,features=OLD["pool_features"],dataset=str(dataset.relative_to(ROOT)),
              folds=FOLDS,workers=3,threads=4,thresholds=[0.,.5,1.],fees=OLD["fees"],execution=OLD["execution"],
              inputs={name:digest(ROOT/name) for name in files},code_at_start={str(p.relative_to(ROOT)):digest(p) for p in Path(__file__).parent.glob("*.py")},
              independent_unseen=False,description="按日期前推，第一日只拟合；后续阶段根据早期结果推进，全部七日均为回顾研究")
    dump(plan_path,plan)
    return path,plan


def main():
    """训练被本次用户明确授权；并行只用于相互独立的模型任务。"""
    parser=argparse.ArgumentParser()
    parser.add_argument("--stage",type=int,required=True)
    parser.add_argument("--kinds",nargs="+",default=["linear","lgb","cat"])
    parser.add_argument("--policies",nargs="+",default=["fixed8"])
    parser.add_argument("--evaluate-only",action="store_true")
    args=parser.parse_args()
    path,plan=prepare(args.stage,args.kinds,args.policies)
    if not args.evaluate_only:
        with ProcessPoolExecutor(max_workers=plan["workers"],max_tasks_per_child=1,mp_context=multiprocessing.get_context("spawn")) as pool:
            futures=[pool.submit(train_task,str(path),c,suffix) for c in plan["configs"] for _,_,suffix in FOLDS]
            for i,future in enumerate(as_completed(futures),1):
                r=future.result()
                print(f"阶段{args.stage} 完成{i}/{len(futures)}：{r['id']} {r.get('seconds',0):.1f}秒",flush=True)
    selection=evaluate(path)
    dump(path/"complete.json",dict(completed=True,candidate=selection["candidate"],independent_unseen=False))
    print(f"阶段{args.stage} 完成，历史排序候选：{selection['candidate']}",flush=True)


if __name__=="__main__":
    main()
