"""独立检查标签、历史边界、模型复现及真实交易；不调用任何训练方法。"""

from common11 import *
import argparse
from execution11 import POLICIES,simulate
from model11 import predict,apply_calibration


def check_labels(data,labels,books,policy):
    """用报价布尔过滤独立重算抽样，覆盖盈利、止损、到期和取消。"""
    count=0
    for sid,g in data.groupby("session_id",sort=False):
        lab=labels.set_index("ts_ns").loc[g.ts_ns]
        extra=lab[(lab.net_long>0)|(lab.net_short>0)].head(15).index
        points=sorted(set(g.ts_ns.iloc[::max(1,len(g)//20)])|set(extra)|set(g.ts_ns.tail(3)))
        q=books[sid]
        for t in points:
            row=g.set_index("ts_ns").loc[t]
            expected=lab.loc[t]
            later=q[q.ts_ns>=t+int(EX.latency*1e9)]
            known=row.spread<=3+1e-6 and row.close_ns-t>int(20e9)
            filled=False
            if len(later):
                e=later.index[0]
                filled=known and int(q.ts_ns.loc[e])<=t+int((EX.latency+EX.entry_timeout)*1e9) and round((q.ask_price1.loc[e]-q.bid_price1.loc[e])/TICK)<=3 and min(q.ask_volume1.loc[e],q.bid_volume1.loc[e])>=1
            assert bool(expected.filled)==filled
            fee=sum(FEES.round_trip(row.trade_date,row.trade_date))
            for sign,name in ((1,"long"),(-1,"short")):
                count+=1
                if not filled:
                    assert expected[f"net_{name}"]==0 and pd.isna(expected[f"exit_{name}"])
                    continue
                entry_ns=int(q.ts_ns.loc[e]); assert int(expected.entry_ns)==entry_ns
                opening=(q.ask_price1.loc[e]+TICK if sign==1 else q.bid_price1.loc[e]-TICK)
                deadline=t+int(8e9)
                reason="到期"
                if policy["take"] is not None:
                    observations=q[(q.ts_ns>=entry_ns)&(q.ts_ns<deadline)]
                    for obs in observations.itertuples(index=False):
                        mark=obs.bid_price1-TICK if sign==1 else obs.ask_price1+TICK
                        net=round(sign*(mark-opening)/TICK,8)-fee/TICK_VALUE
                        if net>=policy["take"] or net<=-policy["stop"]:
                            deadline=int(obs.ts_ns);reason="止盈" if net>=policy["take"] else "止损";break
                exits=q[q.ts_ns>=deadline+int(EX.latency*1e9)]
                if not len(exits):
                    assert pd.isna(expected[f"exit_{name}"]) and np.isnan(expected[f"net_{name}"]);continue
                x=exits.index[0]
                closing=q.bid_price1.loc[x]-TICK if sign==1 else q.ask_price1.loc[x]+TICK
                assert int(expected[f"exit_{name}"])==int(q.ts_ns.loc[x])
                assert expected[f"reason_{name}"]==reason and int(expected[f"trigger_{name}"])==deadline
                np.testing.assert_allclose(expected[f"net_{name}"],sign*(closing-opening)/TICK-fee/TICK_VALUE,rtol=0,atol=1e-8)
    return count


def run(stage):
    """验证新产物可复现，并检查旧实验哈希未改变。"""
    path=OUT/f"stage{stage}";plan=read(path/"plan.json")
    d=pd.read_parquet(ROOT/plan["dataset"]);books=joblib.load(ROOT/OLD["books_path"])
    for name,expected in plan["inputs"].items():
        assert digest(ROOT/name)==expected,name
    count=sum(check_labels(d,pd.read_parquet(path/f"labels_{p}.parquet"),books,POLICIES[p]) for p in plan["policy_ids"])
    reproduced=0
    for config in plan["configs"]:
        for days,valid,suffix in FOLDS:
            stem=f"{config['id']}_{suffix}"
            bundle=joblib.load(path/"models"/f"{stem}.joblib")
            future=d[d.trade_date.isin(valid)]
            assert bundle["dates"]==days
            assert max(bundle["last_decision_ns"]+int(10e9),bundle["last_exit_ns"]) < int(future.ts_ns.min())
            assert set(bundle["preprocess"]["features"]).issubset(plan["features"])
            actual=predict(bundle,future)
            stored=pd.read_parquet(path/"predictions"/f"{stem}.parquet")
            pd.testing.assert_frame_equal(actual,stored,atol=1e-10,rtol=1e-10)
            cal=joblib.load(path/"calibration"/f"{stem}.joblib")
            pd.testing.assert_frame_equal(apply_calibration(actual,cal),pd.read_parquet(path/"adjusted"/f"{stem}.parquet"),atol=1e-10,rtol=1e-10)
            reproduced+=1
    # 固定退出使用确定性正信号强制覆盖多空成交，再与旧撮合器完整交叉对照。
    crosschecked=0
    if "fixed8" in plan["policy_ids"]:
        labels=pd.read_parquet(path/"labels_fixed8.parquet")
        for sign in (1,-1):
            s=d[META].copy();s["pred_long"],s["pred_short"]=(1.,-1.) if sign==1 else (-1.,1.)
            new,a=simulate(s,labels)
            old,b=backtest(s,books,FEES,8,0.,EX)
            pd.testing.assert_frame_equal(new[old.columns],old,check_dtype=False,atol=1e-7,rtol=1e-10)
            for key in a:
                assert a[key]==b[key],(key,a[key],b[key])
            crosschecked+=len(new)
    old_counts={}
    for version in (9,10):
        base=ROOT/f"output_v{version}"
        manifest=read(base/"output_manifest.json")
        for name,expected in manifest.items():
            assert digest(base/name)==expected,name
        old_counts[f"v{version}"]=len(manifest)
    result=dict(status="通过",label_side_checks=count,models_reproduced=reproduced,forced_trades_crosschecked=crosschecked,
                old_manifests=old_counts,independent_unseen=False,training_performed=False)
    dump(path/"audit.json",result)
    print(result,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--stage",type=int,required=True);run(p.parse_args().stage)
