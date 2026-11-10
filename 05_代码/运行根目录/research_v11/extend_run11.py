"""第三、四阶段在已选退出规则下比较覆盖和定向因子，复用同一模型架构。"""

from common11 import *
import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor,as_completed
from run11 import train_task,evaluate,metrics
from execution11 import outcomes,POLICIES


def main(stage,extra):
    """阶段2仅用17、18日选退出规则；后续不按后三日挑选方案。"""
    selected=read(OUT/"stage2/frozen_selection.json")["candidate"]
    source=read(OUT/"stage2/plan.json")
    template=next(c for c in source["configs"] if c["id"]==selected)
    path=OUT/f"stage{stage}";path.mkdir(exist_ok=True)
    for folder in ("models","predictions","adjusted","checkpoints","calibration","trades"):
        (path/folder).mkdir(exist_ok=True)
    dataset=OUT/("dense_extra.parquet" if extra else "dense.parquet")
    d=pd.read_parquet(dataset)
    labpath=path/f"labels_{template['policy']}.parquet"
    if not labpath.exists():
        # 第四阶段不更改任何退出参数，直接复用第三阶段已完成的标签。
        prior=OUT/f"stage3/labels_{template['policy']}.parquet"
        labels=pd.read_parquet(prior) if extra else outcomes(d,joblib.load(ROOT/OLD["books_path"]),POLICIES[template["policy"]])
        labels.to_parquet(labpath,index=False)
    config={**template,"id":template["kind"]+("_dense_extra12" if extra else "_dense400")}
    names=OLD["pool_features"]+(read(OUT/"coverage_prepared.json")["added_factors"] if extra else [])
    files=[str(dataset.relative_to(ROOT)),str(labpath.relative_to(ROOT)),"output_v11/stage2/frozen_selection.json"]
    if not (path/"plan.json").exists():
        plan=dict(stage=stage,kinds=[template["kind"]],policy_ids=[template["policy"]],configs=[config],features=names,dataset=str(dataset.relative_to(ROOT)),
                  folds=FOLDS,workers=3,threads=4,thresholds=[0.,.5,1.],fees=OLD["fees"],execution=OLD["execution"],
                  inputs={f:digest(ROOT/f) for f in files},code_at_start={str(p.relative_to(ROOT)):digest(p) for p in Path(__file__).parent.glob("*.py")},
                  independent_unseen=False,reason="前阶段早期历史选型冻结；依次只增加决策覆盖或12项指定因子")
        dump(path/"plan.json",plan)
    else:
        plan=read(path/"plan.json")
        for name,expected in plan["inputs"].items():assert digest(ROOT/name)==expected
    with ProcessPoolExecutor(max_workers=3,max_tasks_per_child=1,mp_context=multiprocessing.get_context("spawn")) as pool:
        futures=[pool.submit(train_task,str(path),config,suffix) for _,_,suffix in FOLDS]
        for i,future in enumerate(as_completed(futures),1):
            r=future.result();print(f"阶段{stage} {i}/4 {r['id']} {r.get('seconds',0):.1f}秒",flush=True)
    selection=evaluate(path)
    # 在原决策时间点额外评价，避免仅靠扩大分母造成指标看起来更好。
    original=set(load_base().ts_ns)
    labels=pd.read_parquet(labpath)
    rows=[]
    for _,_,suffix in FOLDS:
        scores=pd.read_parquet(path/"adjusted"/f"{config['id']}_{suffix}.parquet")
        for scope,mask in (("原决策点",scores.ts_ns.isin(original)),("新增快照点",~scores.ts_ns.isin(original))):
            rows.append(dict(model=config["id"],phase=suffix,scope=scope,**metrics(scores[mask],labels)))
    csv(path/"相同决策点对照.csv",pd.DataFrame(rows))
    dump(path/"complete.json",dict(completed=True,candidate=selection["candidate"],independent_unseen=False))
    print(f"阶段{stage}完成",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--stage",type=int,required=True);parser.add_argument("--extra",action="store_true")
    args=parser.parse_args();main(args.stage,args.extra)
