"""更长历史统计、真实时间序列和可成交多期限标签。"""

import numpy as np
import pandas as pd
import joblib

from env_v9 import *


def factors(d):
    """新增96个因果统计，全部按连续片段重置；不使用标签或整日统计。"""
    sources = ["imbalance_l1","micro_offset","signed_flow_1s","momentum_1s","oi_flow_1s","ofi1_1s"]
    parts, dictionary = [], []
    for _,g in d.groupby("context_id",sort=False):
        frame = g[sources].set_axis(pd.to_datetime(g.ts_ns.to_numpy()))
        values = {}
        for sec in (15,30,60,120):
            rolling = frame.rolling(f"{sec}s",min_periods=1)
            mean, std = rolling.mean(), rolling.std(ddof=0)
            for source in sources:
                for stat, value in (("mean",mean[source]),("std",std[source]),
                                    ("surprise",(frame[source]-mean[source])/(std[source]+.1))):
                    values[f"v9_{source}_{stat}_{sec}"] = value.to_numpy()
            # 当前状态与历史中心的交互，不将行情快照变化解释为真实撤单。
            values[f"v9_pressure_flow_{sec}"] = mean.imbalance_l1.to_numpy()*np.tanh(mean.signed_flow_1s.to_numpy())
            values[f"v9_pressure_price_{sec}"] = mean.imbalance_l1.to_numpy()*mean.momentum_1s.to_numpy()
            values[f"v9_pressure_snr_{sec}"] = mean.imbalance_l1.to_numpy()/(std.imbalance_l1.to_numpy()+.1)
            values[f"v9_flow_snr_{sec}"] = mean.signed_flow_1s.to_numpy()/(std.signed_flow_1s.to_numpy()+1.)
            values[f"v9_vol_cost_{sec}"] = std.momentum_1s.to_numpy()*np.sqrt(sec)/(g.spread.to_numpy()+4.8)
            values[f"v9_history_share_{sec}"] = np.minimum((g.ts_ns.to_numpy()-int(g.ts_ns.iloc[0]))/1e9/sec,1.)
        parts.append(pd.DataFrame(values,index=g.index))
    extra = pd.concat(parts).sort_index()
    for name in extra:
        dictionary.append({"因子":name,"含义":"同连续片段历史窗口的均值、标准差、当前偏离或压力/成本交互；单位窗口为秒"})
    assert len(extra.columns)==96 and np.isfinite(extra).all().all()
    return pd.concat([d,extra],axis=1),dictionary


def sequence_index(d, window, step):
    """当前及历史window秒内按真实时间asof取点，超时或片段外缺失带显式掩码。"""
    lags = list(range(0,window,step))[::-1]
    indexes = np.full((len(d),len(lags)),-1,dtype=np.int32)
    ages = np.zeros_like(indexes,dtype=np.float32)
    for _,g in d.groupby("context_id",sort=False):
        rows,ts = g.index.to_numpy(),g.ts_ns.to_numpy(np.int64)
        for j,lag in enumerate(lags):
            pos = np.searchsorted(ts,ts-int(lag*1e9),side="right")-1
            safe = np.maximum(pos,0)
            age = (ts-ts[safe])/1e9
            good = (pos>=0)&(age<=lag+1.5)
            indexes[rows[good],j]=rows[safe[good]]
            ages[rows[good],j]=age[good]
    return indexes,ages


def sequence_batch(x,indexes,ages,rows,window):
    """缺失历史填零，同时保留年龄和缺失指示；不从未来补值。"""
    ix=indexes[rows]
    missing=ix<0
    result=x[np.maximum(ix,0)].copy()
    result[missing]=0
    return np.concatenate([result,ages[rows,:,None]/window,missing[:,:,None].astype(np.float32)],axis=2)


def labels(d,books,fees,ex=Execution()):
    """原5/8/10秒标签精确保留，30/60秒采用相同报价撮合和独立收盘边界。"""
    result=d.copy()
    for h in (30,60):
        for s in SIDES:
            result[f"target_{h}_{s}"]=np.nan
        result[f"target_{h}_exit_ns"]=pd.Series(pd.NA,index=d.index,dtype="Int64")
        result[f"target_{h}_entry_state"]="unknown"
    delay=int(ex.latency*1e9)
    for sid,g in d.groupby("session_id",sort=False):
        qt,bid,ask,bv,av=book_arrays(books[sid])
        t=g.ts_ns.to_numpy(np.int64)
        e=np.searchsorted(qt,t+delay,side="left" if delay else "right")
        es=np.minimum(e,len(qt)-1)
        timely=(e<len(qt))&(qt[es]<=t+delay+int(ex.entry_timeout*1e9))
        for h in (30,60):
            good=timely&eligible(g,h,ex).to_numpy()&((ask[es]-bid[es])<=ex.max_spread)&(bv[es]>=1)&(av[es]>=1)
            x=np.searchsorted(qt,t+int(h*1e9)+delay,side="left" if delay else "right")
            xs=np.minimum(x,len(qt)-1)
            filled=good&(x<len(qt))&(x>e)
            fee=np.array([sum(fees.round_trip(day,day))/TICK_VALUE for day in g.trade_date])
            for s in SIDES:
                y=np.full(len(g),np.nan)
                y[~good]=0
                move=bid[xs]-ask[es] if s=="long" else bid[es]-ask[xs]
                y[filled]=move[filled]-2*ex.slip_ticks-fee[filled]
                result.loc[g.index,f"target_{h}_{s}"]=y
            result.loc[g.index[filled],f"target_{h}_exit_ns"]=qt[xs[filled]]
            result.loc[g.index,f"target_{h}_entry_state"]=np.where(~good,"cancelled",np.where(filled,"filled","unresolved"))
    return result


def prepare():
    """检查原数据、因果前缀、时间索引，保存全量数据供各训练折只读。"""
    OUT.mkdir(exist_ok=True)
    old=read(ROOT/"output_v8/experiment_plan.json")
    assert digest(ROOT/"output_v8/dataset.parquet")==old["input_sha256"]["output_v8/dataset.parquet"]
    source=pd.read_parquet(ROOT/"output_v8/dataset.parquet")
    d,dictionary=factors(source)
    names=[r["因子"] for r in dictionary]
    for _,g in source.groupby("trade_date",sort=False):
        end=g.index[len(g)//2]
        prefix,_=factors(source.iloc[:end+1])
        pd.testing.assert_frame_equal(d.loc[:end,names],prefix[names])
    p=read(ROOT/"output_v7/prepared.json")
    books=joblib.load(ROOT/p["books_path"])
    d=labels(d,books,Fees(**p["fees"]),Execution(**p["execution"]))
    assert d.ts_ns.is_unique and d.ts_ns.is_monotonic_increasing
    assert not np.isnan(targets(d)).any()
    d.to_parquet(OUT/"dataset.parquet",index=False)
    for window,step in ((8,1),(32,1),(64,2),(128,4)):
        ix,age=sequence_index(d,window,step)
        np.savez_compressed(OUT/f"sequence_{window}.npz",indexes=ix,ages=age)
        for _,g in d.groupby("trade_date",sort=False):
            end=g.index[len(g)//2]
            pi,pa=sequence_index(d.iloc[:end+1],window,step)
            np.testing.assert_array_equal(ix[:end+1],pi)
            np.testing.assert_array_equal(age[:end+1],pa)
    pd.DataFrame(dictionary).to_csv(OUT/"新增因子字典.csv",index=False,encoding="utf-8-sig")
    dump(OUT/"准备审计.json",{"status":"通过","rows":len(d),"pool_factors":400,"new_factors":96,"prefix_days":7,
        "sequence_windows_seconds":[8,32,64,128],"horizons":HS,"independent_unseen":False})
    return {"base_features":old["pool_features"],"pool_features":old["pool_features"]+names,
            "fees":p["fees"],"execution":p["execution"],"books_path":p["books_path"]}
