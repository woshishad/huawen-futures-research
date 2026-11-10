"""数据结构驱动的有限预算前推实验，训练计划先冻结再执行。"""

from common12 import *
from models12 import configs,fit,predict,calibrate,adjusted
from run11 import metrics
from sklearn.metrics import average_precision_score
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing
import time
import argparse


def plan_experiment():
    """固定因子、目标和经济门槛，只比较预处理、重叠权重与学习目标。"""
    for folder in ("models","predictions","adjusted","checkpoints","calibration","trades"):(OUT/folder).mkdir(parents=True,exist_ok=True)
    path=OUT/"plan.json"
    if path.exists():
        plan=read(path)
        for name,h in {**plan["inputs"],**plan["code"]}.items():assert digest(ROOT/name)==h,name
        return plan
    files=[PLAN11["dataset"],"output_v11/stage4/labels_take2_stop10.parquet","output_v11/本轮最终清单.json"]
    plan=dict(configs=configs(),features=PLAN11["features"],dataset=PLAN11["dataset"],folds=FOLDS,workers=3,threads=4,
              policy="take2_stop10",thresholds=[0.,.5,1.],selection_days=DATES[2:4],evaluation_days=DATES[4:],
              views=["概率校准","概率与幅度校准"],independent_unseen=False,
              selection="17/18日金额加权AP相对金额基准均值减0.25标准差；净收益门槛只在17日选择，18日核验",
              hypothesis=["裁剪可能削弱尾部区分，原生树输入作对照","重叠行情下按区间唯一性降权","用净盈亏绝对额加权分类直接学习金额份额"],
              inputs={f:digest(ROOT/f) for f in files},code={str(p.relative_to(ROOT)):digest(p) for p in Path(__file__).parent.glob("*.py")})
    dump(path,plan);return plan


def task(config,suffix):
    """独立模型折并行；检查点与计划哈希一致才可复用。"""
    stem=f"{config['id']}_{suffix}";path=OUT/"checkpoints"/f"{stem}.json"
    if path.exists():
        c=read(path);assert c["plan_hash"]==digest(OUT/"plan.json")
        for name,h in c["files"].items():assert digest(OUT/name)==h
        return c
    start=time.monotonic();data=load_data();labels=load_labels()
    days,valid,_=next(x for x in FOLDS if x[2]==suffix);future=data[data.trade_date.isin(valid)]
    b=fit(config,data,labels,days,int(future.ts_ns.min()));s=predict(b,future)
    joblib.dump(b,OUT/"models"/f"{stem}.joblib");s.to_parquet(OUT/"predictions"/f"{stem}.parquet",index=False)
    result=dict(id=stem,seconds=time.monotonic()-start,rows=b["rows"],counts=b["counts"],weights=b["weights"],features=len(b["preprocess"]["features"]),
                plan_hash=digest(OUT/"plan.json"),files={f"{f}/{stem}.{ext}":digest(OUT/f/f"{stem}.{ext}") for f,ext in (("models","joblib"),("predictions","parquet"))})
    dump(path,result);return result


def score_metrics(s,labels):
    """金额加权排序与普通盈利排序并列，不把金额份额称为胜率。"""
    m=metrics(s,labels)
    lab=labels.set_index("ts_ns").loc[s.ts_ns]
    valid=eligible(s).to_numpy()&np.isfinite(lab[["net_long","net_short"]]).all(axis=1).to_numpy()
    y=lab[["net_long","net_short"]].to_numpy(float)[valid];net=s[["pred_long","pred_short"]].to_numpy(float)[valid]
    w=abs(y).ravel();truth=(y>0).ravel()
    m["payoff_base"]=float(w[truth].sum()/w.sum())
    m["payoff_ap"]=float(average_precision_score(truth,net.ravel(),sample_weight=w)) if truth.any() else 0.
    m["positive_signal_wins"]=int(((net.max(axis=1)>0)&(y[np.arange(len(y)),net.argmax(axis=1)]>0)).sum())
    # 根据当前阶段整体排序只是诊断，不在测试阶段据此形成新交易规则。
    for score_name,col in (("event","event"),("net","pred")):
        score=s[[f"{col}_long",f"{col}_short"]].to_numpy(float)[valid]
        side=score.argmax(axis=1);best=score.max(axis=1);ix=np.arange(len(y))
        pick=np.argsort(-best,kind="stable")[:max(1,int(np.ceil(len(y)*.01)))]
        chosen=y[ix,side]
        m[f"{score_name}_top_profit_rate"]=float((chosen[pick]>0).mean())
        m[f"{score_name}_top_mean"]=float(chosen[pick].mean())
    return m


def evaluate(plan):
    """先用早期历史冻结选择；后三日只用于报告，不改变候选与门槛。"""
    labels=load_labels();records=[];choices=[];scores_by_name={};raw_metrics=[]
    for config in plan["configs"]:
        past=[]
        for _,_,suffix in FOLDS:
            raw=pd.read_parquet(OUT/"predictions"/f"{config['id']}_{suffix}.parquet")
            cal=calibrate(pd.concat(past,ignore_index=True),labels,config["objective"]) if past else None
            joblib.dump(cal,OUT/"calibration"/f"{config['id']}_{suffix}.joblib")
            if suffix!="final":past.append(raw)
            for amplitude,view in ((False,"prob"),(True,"full")):
                name=f"{config['id']}__{view}"
                s=adjusted(raw,cal,config["objective"],amplitude)
                s.to_parquet(OUT/"adjusted"/f"{name}_{suffix}.parquet",index=False)
                scores_by_name.setdefault(name,{})[suffix]=s
                if suffix!="final":records.append(dict(model=name,phase=suffix,**score_metrics(s,labels)))
            if suffix!="final":raw_metrics.append(dict(model=config["id"],phase=suffix,**score_metrics(raw,labels)))
    # 同目标同因子的旧树模型作为严格参考，旧组合补作参考。
    for name,path,stem in (("v11_cat",SOURCE,"cat_dense_extra12"),("v11_tree_gru",ROOT/"output_v11/stage5","tree_gru_half")):
        scores_by_name[name]={}
        for _,_,suffix in FOLDS:
            s=pd.read_parquet(path/"adjusted"/f"{stem}_{suffix}.parquet")
            scores_by_name[name][suffix]=s
            if suffix!="final":records.append(dict(model=name,phase=suffix,**score_metrics(s,labels)))
    early=pd.DataFrame(records);rank=early[early.phase.isin(DATES[2:4])].copy()
    rank["lift"]=rank.payoff_ap/rank.payoff_base
    ranked=rank.groupby("model").lift.agg(["mean","std"])
    ranked["selection_score"]=ranked["mean"]-.25*ranked["std"].fillna(0)
    ranked=ranked.sort_values(["selection_score"],ascending=False,kind="stable")
    for name,scores in scores_by_name.items():
        grid=[]
        for threshold in plan["thresholds"]:
            t,a=simulate(scores[DATES[2]],labels,threshold)
            grid.append(dict(threshold=threshold,**statistics(t,a)))
        active=[g for g in grid if g["trades"]>=5 and g["unresolved_positions"]==0]
        chosen=max(active,key=lambda g:(g["utility"],-g["threshold"])) if active else grid[0]
        t,a=simulate(scores[DATES[3]],labels,chosen["threshold"]);checked=statistics(t,a)
        gate=chosen["trades"]>=5 and checked["trades"]>=5 and chosen["net_cny"]>0 and checked["net_cny"]>0 and checked["unresolved_positions"]==0
        choices.append(dict(model=name,threshold=chosen["threshold"],grid17=grid,check18=checked,approved=gate))
    selection=dict(candidate=str(ranked.index[0]),rank=ranked.reset_index().to_dict("records"),choices=choices,independent_unseen=False,
                   production_policy="cash" if not any(x["approved"] for x in choices) else "需核验通过候选")
    dump(OUT/"frozen_selection.json",selection)
    stats=[];daily=[]
    for choice in choices:
        name=choice["model"]
        for suffix,s in scores_by_name[name].items():
            t,a=simulate(s,labels,choice["threshold"])
            csv(OUT/"trades"/f"{name}_{suffix}.csv",t);dump(OUT/"trades"/f"{name}_{suffix}.json",a)
            stats.append(dict(model=name,phase=suffix,threshold=choice["threshold"],approved=choice["approved"],**statistics(t,a)))
            for day in sorted(s.trade_date.unique()):
                z=t[t.trade_date==day]
                daily.append(dict(model=name,date=day,trades=len(z),net_cny=float(z.net_cny.sum()),wins=int((z.net_cny>0).sum())))
            if suffix=="final":
                for phase,g in [(suffix,s)]+list(s.groupby("trade_date",sort=True)):records.append(dict(model=name,phase=phase,**score_metrics(g,labels)))
    for c in plan["configs"]:
        s=pd.read_parquet(OUT/"predictions"/f"{c['id']}_final.parquet")
        raw_metrics.append(dict(model=c["id"],phase="final",**score_metrics(s,labels)))
    csv(OUT/"预测指标.csv",pd.DataFrame(records));csv(OUT/"原始预测指标.csv",pd.DataFrame(raw_metrics))
    csv(OUT/"策略结果.csv",pd.DataFrame(stats));csv(OUT/"逐日策略.csv",pd.DataFrame(daily))
    dump(OUT/"complete.json",dict(completed=True,trained_models=len(plan["configs"])*4,candidate=selection["candidate"],independent_unseen=False))
    print("金额排序历史候选",selection["candidate"],flush=True)
    print(pd.DataFrame(records).query("phase=='final'")[["model","event_ap","net_ap","payoff_ap","max_net","positive_predictions","event_top_mean"]].to_string(index=False),flush=True)


def main():
    """本次用户授权直接训练，完成后立即评价；没有后台遗留训练。"""
    p=argparse.ArgumentParser();p.add_argument("--evaluate-only",action="store_true");args=p.parse_args()
    plan=plan_experiment()
    if not args.evaluate_only:
        with ProcessPoolExecutor(max_workers=3,max_tasks_per_child=1,mp_context=multiprocessing.get_context("spawn")) as pool:
            futures=[pool.submit(task,c,suffix) for c in plan["configs"] for _,_,suffix in FOLDS]
            for i,future in enumerate(as_completed(futures),1):
                r=future.result();print(f"完成{i}/{len(futures)} {r['id']} {r['seconds']:.1f}秒",flush=True)
    evaluate(plan)


if __name__=="__main__":main()
