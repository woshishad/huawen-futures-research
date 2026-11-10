"""短历史候选分支：当前盘口和最多3秒历史，补足原30秒预热的覆盖缺口。"""

from common11 import *
from sc_data_research import read_raw,prepare_stream
from sc_inputs_v5 import context_for_decisions
from sc_features_v2 import past,rolling
from run11 import train_task,evaluate,metrics
from execution11 import outcomes,POLICIES
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing


def factors(g):
    """当前及历史有效记录产生有限因子；缺历史值有显式掩码，不作未来补齐。"""
    ts=g.ts_ns.to_numpy(np.int64);bp=g[[f"bid_price{i}" for i in range(1,6)]].to_numpy(float)
    ap=g[[f"ask_price{i}" for i in range(1,6)]].to_numpy(float)
    bv=g[[f"bid_volume{i}" for i in range(1,6)]].to_numpy(float);av=g[[f"ask_volume{i}" for i in range(1,6)]].to_numpy(float)
    mid=(bp[:,0]+ap[:,0])/2;spread=(ap[:,0]-bp[:,0])/TICK
    values={"spread":spread,"short_history_seconds":np.minimum((ts-ts[0])/1e9,30),
            "short_micro":((ap[:,0]*bv[:,0]+bp[:,0]*av[:,0])/(bv[:,0]+av[:,0])-mid)/TICK,
            "short_bid_span":(bp[:,0]-bp[:,-1])/TICK,"short_ask_span":(ap[:,-1]-ap[:,0])/TICK,
            "short_bid_depth":np.log1p(bv.sum(axis=1)),"short_ask_depth":np.log1p(av.sum(axis=1)),
            "short_top_bid":np.log1p(bv[:,0]),"short_top_ask":np.log1p(av[:,0]),
            "short_gap":np.r_[0.,np.diff(ts)/1e9]}
    for k in (1,3,5):values[f"short_imbalance{k}"]=(bv[:,:k].sum(axis=1)-av[:,:k].sum(axis=1))/(bv[:,:k].sum(axis=1)+av[:,:k].sum(axis=1))
    delta=np.r_[0.,np.diff(mid)/TICK]
    volume=g.trade_volume.to_numpy(float);oi=g.open_interest.to_numpy(float)
    for sec in (1,3):
        old=past(mid,ts,sec);missing=~np.isfinite(old)
        change=np.nan_to_num((mid-old)/TICK)
        dv=np.nan_to_num(volume-past(volume,ts,sec))
        values[f"short_missing{sec}"]=missing.astype(float)
        values[f"short_move{sec}"]=change
        values[f"short_volume{sec}"]=np.log1p(np.maximum(dv,0))
        values[f"short_oi{sec}"]=np.nan_to_num(oi-past(oi,ts,sec))/np.maximum(dv,1)
        values[f"short_vol{sec}"]=np.sqrt(rolling(delta**2,ts,sec))
        values[f"short_pressure{sec}"]=rolling(values["short_imbalance1"],ts,sec,"mean")
        values[f"short_rate{sec}"]=rolling(np.ones(len(g)),ts,sec)/sec
        values[f"short_cost_move{sec}"]=change/(spread+4.8)
    return pd.DataFrame(values,index=g.index)


def main():
    """短历史模型在全部有效记录训练，单列预热缺口评价；不替换主模型。"""
    path=OUT/"stage30";path.mkdir(exist_ok=True)
    for folder in ("models","predictions","adjusted","checkpoints","calibration","trades"):(path/folder).mkdir(exist_ok=True)
    dataset=OUT/"short.parquet"
    if not dataset.exists():
        stream=prepare_stream(read_raw());active=stream[(stream.session_name!="非连续竞价")&stream.feature_valid].copy()
        active["context_id"]=context_for_decisions(active,stream).to_numpy()
        parts=[];checks=0
        for _,g in active.groupby("context_id",sort=False):
            f=factors(g)
            # 每个片段检查历史前缀，尤其覆盖只有几秒历史的短块。
            end=max(1,len(g)//2);pd.testing.assert_frame_equal(f.iloc[:end],factors(g.iloc[:end]));checks+=1
            part=pd.concat([g[["ts_ns","trade_date","session_id","close_ns","context_id"]],f],axis=1)
            parts.append(part)
        d=pd.concat(parts).sort_values("ts_ns").reset_index(drop=True)
        d.to_parquet(dataset,index=False)
        dump(path/"feature_checks.json",dict(prefix_segments=checks,features=len(f.columns),rows=len(d)))
    d=pd.read_parquet(dataset);features=[c for c in d if c.startswith("short_") or c=="spread"]
    policy="take2_stop10";config=dict(id="cat_short_history",kind="cat",policy=policy)
    labels_path=path/f"labels_{policy}.parquet"
    if not labels_path.exists():outcomes(d,joblib.load(ROOT/OLD["books_path"]),POLICIES[policy]).to_parquet(labels_path,index=False)
    if not (path/"plan.json").exists():
        files=[str(dataset.relative_to(ROOT)),str(labels_path.relative_to(ROOT))]
        dump(path/"plan.json",dict(stage=30,kinds=["cat"],policy_ids=[policy],configs=[config],features=features,dataset=str(dataset.relative_to(ROOT)),
             folds=FOLDS,workers=3,threads=4,inputs={f:digest(ROOT/f) for f in files},independent_unseen=False,
             reason="阶段3补充分支；特征只依赖当前盘口和1至3秒历史，未覆盖处按时间掩码单列"))
    with ProcessPoolExecutor(max_workers=3,max_tasks_per_child=1,mp_context=multiprocessing.get_context("spawn")) as pool:
        futures=[pool.submit(train_task,str(path),config,suffix) for _,_,suffix in FOLDS]
        for future in as_completed(futures):print(f"短历史完成：{future.result()['id']}",flush=True)
    selection=evaluate(path);lab=pd.read_parquet(labels_path);rows=[]
    warm_times=set(d.loc[d.short_history_seconds<30,"ts_ns"])
    for _,_,suffix in FOLDS:
        s=pd.read_parquet(path/"adjusted"/f"{config['id']}_{suffix}.parquet")
        warm=s[s.ts_ns.isin(warm_times)]
        rows.append(dict(phase=suffix,**metrics(warm,lab)))
    csv(path/"仅预热缺口预测指标.csv",pd.DataFrame(rows))
    dump(path/"complete.json",dict(completed=True,candidate=selection["candidate"],independent_unseen=False))


if __name__=="__main__":main()
