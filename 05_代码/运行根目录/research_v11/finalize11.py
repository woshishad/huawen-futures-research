"""交付前确认阶段闭合、模型数量、预测时间覆盖，并保存最终产物哈希。"""

from common11 import *
from run11 import metrics
from execution11 import simulate


def main():
    """只验证与整理已有结果，没有模型训练调用。"""
    count=0
    for stage in (1,2,3,4,5,30):
        path=OUT/f"stage{stage}"
        assert read(path/"complete.json")["completed"]
        assert read(path/"audit.json")["status"]=="通过"
        plan=read(path/"plan.json")
        for name,h in plan["inputs"].items():assert digest(ROOT/name)==h,name
        for check in (path/"checkpoints").glob("*.json"):
            c=read(check)
            assert c["plan_hash"]==digest(path/"plan.json")
            for name,h in c["files"].items():assert digest(path/name)==h,name
            count+=1
    assert count==48
    recipe=read(OUT/"推荐方案.json")
    data=pd.read_parquet(OUT/"short.parquet",columns=META+["short_history_seconds"])
    labels=pd.read_parquet(OUT/"stage30/labels_take2_stop10.parquet")
    warm=set(data.loc[data.short_history_seconds<30,"ts_ns"])
    rows=0
    for _,valid,suffix in FOLDS:
        s=pd.read_parquet(OUT/f"推荐预测_{suffix}.parquet")
        long=pd.read_parquet(OUT/"stage5/adjusted"/f"{recipe['prediction_candidate']}_{suffix}.parquet")
        short=pd.read_parquet(OUT/"stage30/adjusted"/f"cat_short_history_{suffix}.parquet")
        mask=s.ts_ns.isin(warm)
        pd.testing.assert_frame_equal(s.loc[mask,short.columns].reset_index(drop=True),short[short.ts_ns.isin(warm)].reset_index(drop=True))
        pd.testing.assert_frame_equal(s.loc[~mask,long.columns].reset_index(drop=True),long.reset_index(drop=True))
        np.testing.assert_array_equal(s.ts_ns,data.loc[data.trade_date.isin(valid),"ts_ns"])
        t,a=simulate(s,labels,recipe["threshold"])
        assert len(t)==0 and a["signals"]==0 and a["unresolved_positions"]==0
        rows+=len(s)
    expected=int((data.trade_date!=DATES[0]).sum())
    assert rows==expected
    result=dict(status="通过",model_checkpoints=count,prediction_rows=rows,router_verified=True,stages_completed=[1,2,3,30,4,5],
                active_trades=0,independent_unseen=False)
    dump(OUT/"交付核验.json",result)
    paths=[p for p in OUT.rglob("*") if p.is_file() and p.name!="本轮最终清单.json"]
    paths+=list((ROOT/"research_v11").glob("*.py"))
    paths+=[ROOT/"第十一版逐步实验与策略改进报告.md",ROOT/"第十一版实验推进记录.md"]
    dump(OUT/"本轮最终清单.json",{str(p.relative_to(ROOT)):digest(p) for p in paths})
    print(result,flush=True)


if __name__=="__main__":main()
