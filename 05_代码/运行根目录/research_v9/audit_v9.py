"""第九版独立复核：不拟合模型，核验时间边界、模型推理与每笔实际成交。"""

import argparse
from contextlib import ExitStack
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from dataclasses import replace
from env_v9 import *
from data_v9 import factors,sequence_index
from model_v9 import predict,preprocessing
from policy_v9 import calibrate,metrics,simulate,statistics,decisions
from run_v9 import combine,selection
from audit_v7 import equivalent
from audit import label_checks


def check_labels(data,books,fees,ex):
    """长周期标签独立向量重算，纳秒时间精确核对，未知标签与取消区分。"""
    checks=label_checks(data,books,fees,ex)
    for sid,g in data.groupby("session_id",sort=False):
        q=books[sid]
        ts=q.ts_ns.to_numpy(np.int64)
        bid=np.rint(q.bid_price1.to_numpy()/TICK).astype(np.int64)
        ask=np.rint(q.ask_price1.to_numpy()/TICK).astype(np.int64)
        t=g.ts_ns.to_numpy(np.int64)
        delay=int(ex.latency*1e9)
        e=np.searchsorted(ts,t+delay,side="left" if delay else "right")
        es=np.minimum(e,len(ts)-1)
        for h in (30,60):
            allow=(g.spread.to_numpy()<=3+1e-6)&(g.close_ns.to_numpy()-t>int((h+5)*1e9))
            filled=allow&(e<len(ts))&(ts[es]<=t+delay+int(ex.entry_timeout*1e9))&((ask[es]-bid[es])<=ex.max_spread)
            filled &= (q.bid_volume1.to_numpy()[es]>=1)&(q.ask_volume1.to_numpy()[es]>=1)
            x=np.searchsorted(ts,t+int(h*1e9)+delay,side="left" if delay else "right")
            xs=np.minimum(x,len(ts)-1)
            complete=filled&(x<len(ts))&(x>e)
            np.testing.assert_array_equal(g[f"target_{h}_entry_state"],np.where(~filled,"cancelled",np.where(complete,"filled","unresolved")))
            fee=np.array([sum(fees.round_trip(day,day))/TICK_VALUE for day in g.trade_date])
            for side in SIDES:
                actual=np.full(len(g),np.nan)
                actual[~filled]=0.
                delta=bid[xs]-ask[es] if side=="long" else bid[es]-ask[xs]
                actual[complete]=delta[complete]-2*ex.slip_ticks-fee[complete]
                np.testing.assert_allclose(actual,g[f"target_{h}_{side}"],atol=1e-9,rtol=0,equal_nan=True)
                checks["label_values"]+=len(g)
            np.testing.assert_array_equal(g[f"target_{h}_exit_ns"].notna(),complete)
            np.testing.assert_array_equal(g.loc[complete,f"target_{h}_exit_ns"].to_numpy(np.int64),ts[xs[complete]])
    return checks


def trade_check(trades,scores,books,fees,h,policy,cal,ex):
    """独立布尔查找入场/退出报价与首触发点，禁止使用触发价或mid代替成交。"""
    signals=decisions(scores,h,policy,cal,ex).set_index("ts_ns")
    previous=-1
    daily={}
    for row in trades.itertuples():
        signal=signals.loc[row.decision_ns]
        assert row.direction==signal.direction and row.decision_ns>previous
        q=books[row.session_id]
        delay=int(ex.latency*1e9)
        entry_candidates=q[q.ts_ns>=row.decision_ns+delay] if delay else q[q.ts_ns>row.decision_ns]
        assert row.entry_ns==int(entry_candidates.ts_ns.iloc[0])
        assert row.entry_ns<=row.decision_ns+delay+int(ex.entry_timeout*1e9)
        e=entry_candidates.iloc[0]
        assert (e.ask_price1-e.bid_price1)/TICK<=3+1e-7
        entry=e.ask_price1+ex.slip_ticks*TICK if row.direction==1 else e.bid_price1-ex.slip_ticks*TICK
        fee=sum(fees.round_trip(row.trade_date,row.trade_date))
        exit_signal=row.decision_ns+int(h*1e9)
        reason="horizon"
        if "take_profit" in policy:
            past=q[(q.ts_ns>row.entry_ns)&(q.ts_ns<exit_signal)]
            mark=past.bid_price1-ex.slip_ticks*TICK if row.direction==1 else past.ask_price1+ex.slip_ticks*TICK
            path=row.direction*(mark.to_numpy()-entry)/TICK-fee/TICK_VALUE
            hits=np.flatnonzero((path>=policy["take_profit"]-1e-7)|(path<=-policy["stop_loss"]+1e-7))
            if len(hits):
                k=int(hits[0])
                exit_signal=int(past.ts_ns.iloc[k])
                reason="take_profit" if path[k]>=policy["take_profit"]-1e-7 else "stop_loss"
        assert row.exit_signal_ns==exit_signal and row.exit_reason==reason
        exits=q[q.ts_ns>=exit_signal+delay] if delay else q[q.ts_ns>exit_signal]
        assert row.exit_ns==int(exits.ts_ns.iloc[0])
        closing=exits.iloc[0]
        exit_price=closing.bid_price1-ex.slip_ticks*TICK if row.direction==1 else closing.ask_price1+ex.slip_ticks*TICK
        assert np.isclose(entry,row.entry_price,atol=1e-8,rtol=0)
        assert np.isclose(exit_price,row.exit_price,atol=1e-8,rtol=0)
        assert np.isclose(row.gross_cny,row.direction*(exit_price-entry)/TICK*TICK_VALUE,atol=1e-7,rtol=0)
        assert row.fee_cny==fee and np.isclose(row.net_cny,row.gross_cny-fee,atol=1e-7,rtol=0)
        for price in (entry,exit_price):
            assert np.isclose(price/TICK,round(price/TICK),atol=1e-7,rtol=0)
        path_q=q[q.ts_ns.between(row.entry_ns,row.exit_ns)]
        mark=path_q.bid_price1-ex.slip_ticks*TICK if row.direction==1 else path_q.ask_price1+ex.slip_ticks*TICK
        path=np.r_[0.,row.direction*(mark.to_numpy()-entry)/TICK*TICK_VALUE-fee]
        for name,value in (("path_min",path.min()),("path_max",path.max()),("path_drawdown",(np.maximum.accumulate(path)-path).max())):
            assert np.isclose(getattr(row,name),value,atol=1e-7,rtol=0)
        assert np.isclose(row.holding_seconds,(row.exit_ns-row.entry_ns)/1e9)
        assert row.late_exit==(row.exit_ns-exit_signal-delay>int(2e9))
        assert row.account_fee_confirmed==fees.account_confirmed
        daily[row.trade_date]=daily.get(row.trade_date,0)+1
        assert daily[row.trade_date]<=ex.daily_limit
        previous=row.exit_ns+int(ex.cooldown*1e9)
    return len(trades)


def run(prepared_only=False):
    """冻结输出必须完全可复现，最后才保存通过标志。"""
    plan=read(OUT/"experiment_plan.json")
    for manifest in (plan["inputs"],plan["code"],plan["upstream_code"]):
        for name,value in manifest.items():
            assert digest(ROOT/name)==value,name
    d=pd.read_parquet(OUT/"dataset.parquet")
    original=pd.read_parquet(ROOT/"output_v8/dataset.parquet")
    pd.testing.assert_frame_equal(d[original.columns],original)
    expanded,_=factors(original)
    cols=[c for c in expanded if c.startswith("v9_")]
    pd.testing.assert_frame_equal(d[cols],expanded[cols])
    for window,step in ((8,1),(32,1),(64,2),(128,4)):
        stored=np.load(OUT/f"sequence_{window}.npz")
        ix,age=sequence_index(d,window,step)
        np.testing.assert_array_equal(ix,stored["indexes"])
        np.testing.assert_array_equal(age,stored["ages"])
    books=joblib.load(ROOT/plan["books_path"])
    fees,ex=Fees(**plan["fees"]),Execution(**plan["execution"])
    label_count=check_labels(d,books,fees,ex)
    print(f"准备数据核对通过：{label_count}",flush=True)
    if prepared_only:
        dump(OUT/"准备独立审计.json",{"status":"通过",**label_count})
        return
    assert read(OUT/"summary.json")["completed"]
    for name,value in read(OUT/"output_manifest.json").items():
        assert digest(OUT/name)==value,name
    recovery_path=OUT/"recovery.json"
    if recovery_path.exists():
        recovery=read(recovery_path)
        assert not recovery["model_parameters_changed"]
        assert digest(ROOT/"research_v9/resume_v9.py")==recovery["source_sha256"]
        for name,value in recovery["kept_files"].items():
            assert digest(OUT/name)==value,name
    cache={}
    model_count,trade_count=0,0
    factor_rows=[]
    for path in sorted((OUT/"models").glob("*.joblib")):
        b=joblib.load(path)
        config=b["config"]
        suffix="final" if path.stem.endswith("_final") else path.stem[-10:]
        validation=DATES[4:] if suffix=="final" else [suffix]
        days=DATES[:4] if suffix=="final" else DATES[:DATES.index(suffix)]
        days=days[-1:] if config["recent"] else days
        assert b["training_dates"]==days and max(days)<min(validation)
        train=d[d.trade_date.isin(days)&eligible(d)]
        assert b["training_rows"]==len(train) and b["training_last_ns"]==int(train.ts_ns.max())
        equivalent(preprocessing(config,train,plan),b["preprocess"])
        equivalent(np.average(targets(train),axis=0,weights=weights(train)),b["training_mean"])
        if "epochs" in b:
            assert 1<=b["epochs"]<=plan["epochs"]
            assert b["inner_fit_last_ns"]+int(62e9)<b["inner_check_first_ns"]
        rows=np.flatnonzero(d.trade_date.isin(validation).to_numpy())
        s=pd.read_parquet(OUT/"predictions"/f"{path.stem}.parquet")
        actual=predict(b,d,rows,device="cpu")
        pd.testing.assert_frame_equal(s[META+["context_id"]],actual[META+["context_id"]],check_exact=True)
        pd.testing.assert_frame_equal(s,actual,check_exact=False,atol=1e-7,rtol=1e-7)
        for h in HS:
            p=s[[f"p_{h}_{c}" for c in range(7)]].to_numpy()
            assert (p>=0).all() and (p<=1).all()
            np.testing.assert_allclose(p.sum(1),1,atol=1e-7,rtol=0)
        cache[(config["id"],suffix)]=s
        model_count+=1
        factor_rows.extend({"模型":config["id"],"折次":suffix,"因子":f,"第九版新增":f.startswith("v9_"),
                            "训练内分数":b["preprocess"]["ranking"].get(f)} for f in b["preprocess"]["current"]["features"])
        print(f"复现 {model_count}：{path.stem}",flush=True)
    for recipe in plan["ensembles"]:
        for suffix in DATES[1:4]+["final"]:
            path=OUT/"predictions"/f"{recipe['id']}_{suffix}.parquet"
            if not path.exists():
                assert suffix=="final"
                continue
            s=pd.read_parquet(path)
            actual=combine(recipe,[cache[(m,suffix)] for m in recipe["members"]])
            pd.testing.assert_frame_equal(s,actual)
            cache[(recipe["id"],suffix)]=s
    records=read(OUT/"search_evaluation.json")
    for record in records:
        name,h=record["id"],record["horizon"]
        scores=[cache[(name,day)] for day in DATES[1:4]]
        calibrations=read(OUT/"calibration"/f"{name}_{h}.json")
        for key,size in (("before17",1),("before18",2),("final",3)):
            equivalent(calibrate(pd.concat(scores[:size],ignore_index=True),d,h),calibrations[key])
        for day,score,cal in zip((16,17,18),scores,(None,calibrations["before17"],calibrations["before18"]),strict=True):
            equivalent(metrics(score,d,h,cal),record[f"metric{day}"])
            equivalent(metrics(score,d,h,None),record[f"raw{day}"])
        for g in record["grid17"]:
            t,a=simulate(scores[1],books,fees,h,g["policy"],calibrations["before17"],ex)
            equivalent({"policy":g["policy"],**statistics(t,a)},g)
            trade_count+=trade_check(t,scores[1],books,fees,h,g["policy"],calibrations["before17"],ex)
        grid=record["grid17"]
        enough=[g for g in grid if g["trades"]>=5 and g["unresolved_positions"]==0]
        active=[g for g in grid if g["trades"]>0 and g["unresolved_positions"]==0]
        choice=max(enough or active or grid,key=lambda g:(g["utility"],-g["trades"],g["policy"]["id"]))
        equivalent(choice,record["selected17"])
        t,a=simulate(scores[2],books,fees,h,choice["policy"],calibrations["before18"],ex)
        equivalent(statistics(t,a),record["stat18"])
        trade_count+=trade_check(t,scores[2],books,fees,h,choice["policy"],calibrations["before18"],ex)
        assert record["gate"]==all(s["net_cny"]>0 and s["trades"]>=5 and s["unresolved_positions"]==0 for s in (choice,record["stat18"]))
    frozen=read(OUT/"frozen_selection.json")
    equivalent(selection(records),frozen)
    print("全部前推校准、指标、规则网格和冻结选择复核通过。",flush=True)
    forecasts=pd.read_csv(OUT/"预测结果.csv")
    for row in forecasts.to_dict("records"):
        name,h=row["模型"],row["期限秒"]
        scores=cache[(name,"final")]
        if row["阶段"]!="后三日":
            scores=scores[scores.trade_date==row["阶段"]]
        cal=read(OUT/"calibration"/f"{name}_{h}.json")["final"]
        for key,value in metrics(scores,d,h,cal).items():
            equivalent(value,row[key])
    table=pd.read_csv(OUT/"策略结果.csv")
    for row in table.to_dict("records"):
        name,h=row["模型"],row["期限秒"]
        if name=="cash":
            assert row["net_cny"]==0 and row["trades"]==0 and pd.isna(row["win_rate"])
            continue
        scores=cache[(name,"final")]
        policy=frozen[str(h)]["candidate_policy" if row["口径"]=="诊断候选" else "policy_rule"]
        cal=read(OUT/"calibration"/f"{name}_{h}.json")["final"]
        execution=ex if row["场景"]=="默认" else replace(ex,latency=.5) if row["场景"]=="延迟500ms" else replace(ex,slip_ticks=2)
        t,a=simulate(scores,books,fees,h,policy,cal,execution)
        stem=f"{h}_{row['口径']}_{row['场景']}"
        saved=pd.read_csv(OUT/"trades"/f"{stem}.csv")
        pd.testing.assert_frame_equal(saved,t,check_dtype=False,check_exact=False,atol=1e-8,rtol=1e-10)
        for col in ("decision_ns","entry_ns","exit_ns","exit_signal_ns"):
            np.testing.assert_array_equal(saved[col].to_numpy(np.int64),t[col].to_numpy(np.int64))
        equivalent(read(OUT/"trades"/f"{stem}.json"),a)
        trade_count+=trade_check(t,scores,books,fees,h,policy,cal,execution)
        for key,value in statistics(t,a).items():
            assert pd.isna(row[key]) if value is None else np.isclose(row[key],value,atol=1e-8)
    pd.DataFrame(factor_rows).to_csv(OUT/"实际入模因子.csv",index=False,encoding="utf-8-sig")
    result={"status":"通过","model_training_performed":False,"models_reproduced":model_count,
            "prediction_files":len(cache),"trades_checked_including_repeated_policies":trade_count,"labels":label_count,
            "independent_unseen":False,"account_fee_confirmed":fees.account_confirmed}
    dump(OUT/"独立审计.json",result)
    print(result,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description="第九版独立复核，不训练")
    parser.add_argument("--prepared-only",action="store_true")
    args=parser.parse_args()
    with ExitStack() as stack:
        stack.enter_context(threadpool_limits(limits=3))
        stack.enter_context(threadpool_limits(limits=1,user_api="blas"))
        run(args.prepared_only)
