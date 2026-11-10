"""第五阶段：树模型、短序列TCN、较长序列GRU及事先固定等权组合。"""

from common11 import *
from neural11 import train,infer
from model11 import compose
from run11 import evaluate
import time


def choose_source():
    """仅比较阶段3/4在17、18日的事件排序，不依据后三日决定因子版本。"""
    rank={}
    for stage in (3,4):
        p=OUT/f"stage{stage}"
        m=pd.read_csv(p/"预测指标.csv")
        g=m[(m.calibration=="历史校准")&m.phase.isin(DATES[2:4])]
        rank[stage]=float((g.event_ap/g.profit_rate).mean())
    best=max(rank,key=rank.get)
    return best,rank


def main():
    """共享树模型幅度估计，独立检验时序概率与简单组合是否提供增益。"""
    stage,rank=choose_source();source=OUT/f"stage{stage}"
    old=read(source/"plan.json");tree=old["configs"][0]
    path=OUT/"stage5";path.mkdir(exist_ok=True)
    for folder in ("models","predictions","adjusted","checkpoints","calibration","trades"):(path/folder).mkdir(exist_ok=True)
    d=pd.read_parquet(ROOT/old["dataset"])
    labels=pd.read_parquet(source/f"labels_{tree['policy']}.parquet")
    configs=[dict(id="tcn16",kind="tcn",steps=16,policy=tree["policy"]),dict(id="gru64",kind="gru",steps=64,policy=tree["policy"])]
    recipes=[dict(id="tree_tcn_half",members=[tree["id"],"tcn16"]),dict(id="tree_gru_half",members=[tree["id"],"gru64"])]
    outputs=configs+[dict(id=r["id"],kind="ensemble",policy=tree["policy"],members=r["members"]) for r in recipes]
    if not (path/"plan.json").exists():
        labels.to_parquet(path/f"labels_{tree['policy']}.parquet",index=False)
        plan={**old,"stage":5,"configs":outputs,"source_stage":stage,"source_rank":rank,"source_model":tree["id"],"epochs_max":10,
              "neural_input":"当前因子+16或64条事件历史；时间年龄、缺失标记；内层顺序早停", "ensemble":"盈利概率事先固定等权；沿用同折树模型成交概率与收益幅度"}
        dump(path/"plan.json",plan)
    else:
        plan=read(path/"plan.json");assert plan["source_stage"]==stage
    print(f"深度阶段沿用阶段{stage}，只按17/18日选定：{rank}",flush=True)
    for config in configs:
        for days,valid,suffix in FOLDS:
            stem=f"{config['id']}_{suffix}";checkpoint=path/"checkpoints"/f"{stem}.json"
            if checkpoint.exists():
                record=read(checkpoint)
                for f,h in record["files"].items():assert digest(path/f)==h
                continue
            rows=np.flatnonzero(d.trade_date.isin(valid).to_numpy());start=time.monotonic()
            bundle=train(config,d,labels,days,old["features"],int(d.ts_ns.iloc[rows].min()))
            tree_scores=pd.read_parquet(source/"predictions"/f"{tree['id']}_{suffix}.parquet")
            score=infer(bundle,d,rows,tree_scores)
            joblib.dump(bundle,path/"models"/f"{stem}.joblib")
            score.to_parquet(path/"predictions"/f"{stem}.parquet",index=False)
            record=dict(id=stem,seconds=time.monotonic()-start,epochs=bundle["epochs"],plan_hash=digest(path/"plan.json"),
                        files={f"{folder}/{stem}.{ext}":digest(path/folder/f"{stem}.{ext}") for folder,ext in (("models","joblib"),("predictions","parquet"))})
            dump(checkpoint,record);print(f"深度完成 {stem} {record['seconds']:.1f}秒",flush=True)
    for recipe in recipes:
        for _,_,suffix in FOLDS:
            tree_scores=pd.read_parquet(source/"predictions"/f"{tree['id']}_{suffix}.parquet")
            neural=pd.read_parquet(path/"predictions"/f"{recipe['members'][1]}_{suffix}.parquet")
            pd.testing.assert_frame_equal(tree_scores[META],neural[META])
            s=tree_scores.copy()
            for name in SIDES:s[f"p_{name}"]=(s[f"p_{name}"]+neural[f"p_{name}"])/2
            compose(s).to_parquet(path/"predictions"/f"{recipe['id']}_{suffix}.parquet",index=False)
    selection=evaluate(path)
    dump(path/"complete.json",dict(completed=True,candidate=selection["candidate"],independent_unseen=False))
    print("第五阶段深度和组合评价完成",flush=True)


if __name__=="__main__":main()
