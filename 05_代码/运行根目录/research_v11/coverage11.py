"""提高报价决策覆盖；长历史因子保留原每秒状态更新，额外快照只查询当前状态。"""

from common11 import *
from sc_data_research import read_raw,prepare_stream
from sc_features_v2 import session_factors,past,rolling
from sc_features_v3 import extension_factors
from market import execution_features
from factors import extend


def expand_current(data):
    """复现第八版24项当前交互，避免导入旧训练入口的同名模块冲突。"""
    cost=data.spread+4.8
    out={}
    for sec in (3,10,30):
        flow=data[f"signed_flow_{sec}s"];volume=data[f"volume_{sec}s"].clip(lower=1)
        momentum=data[f"momentum_{sec}s"];vol=data[f"realized_vol_{sec}s"].clip(lower=.1)
        out[f"v8_flow_share_{sec}"]=flow/volume
        out[f"v8_flow_pressure_{sec}"]=flow/volume*data.imbalance_l1
        out[f"v8_move_cost_{sec}"]=momentum/cost
        out[f"v8_vol_cost_{sec}"]=vol/cost
        out[f"v8_pressure_vol_{sec}"]=data.imbalance_l1*vol/cost
        out[f"v8_oi_share_{sec}"]=data[f"oi_flow_{sec}s"]/volume
        out[f"v8_flow_move_gap_{sec}"]=flow/volume-np.tanh(momentum/vol)
        out[f"v8_depth_turnover_{sec}"]=np.log1p(volume)-data.depth_log
    return pd.concat([data,pd.DataFrame(out,index=data.index)],axis=1)


def history_factors(d,reference):
    """按原决策历史做因果窗口查询，额外快照不会重写旧时间点的历史统计。"""
    sources=["imbalance_l1","micro_offset","signed_flow_1s","momentum_1s","oi_flow_1s","ofi1_1s"]
    parts=[]
    for ctx,g in d.groupby("context_id",sort=False):
        old=reference[reference.context_id==ctx]
        ts=g.ts_ns.to_numpy(np.int64);ot=old.ts_ns.to_numpy(np.int64)
        current=g[sources].to_numpy(np.longdouble);values=old[sources].to_numpy(np.longdouble)
        # 长片段的平方和相减容易丢失精度，用扩展精度累计后再转回普通浮点。
        sums=np.vstack([np.zeros(6,dtype=np.longdouble),values.cumsum(axis=0)])
        squares=np.vstack([np.zeros(6,dtype=np.longdouble),(values**2).cumsum(axis=0)])
        right=np.searchsorted(ot,ts,side="right")
        extra=~np.isin(ts,ot)
        out={}
        for sec in (15,30,60,120):
            left=np.searchsorted(ot,ts-int(sec*1e9),side="right")
            n=right-left+extra.astype(int)
            mean=(sums[right]-sums[left]+current*extra[:,None])/n[:,None]
            var=(squares[right]-squares[left]+current**2*extra[:,None])/n[:,None]-mean**2
            std=np.asarray(np.sqrt(np.maximum(var,0)),dtype=float)
            mean=np.asarray(mean,dtype=float)
            for j,name in enumerate(sources):
                for stat,v in (("mean",mean[:,j]),("std",std[:,j]),("surprise",(current[:,j]-mean[:,j])/(std[:,j]+.1))):
                    out[f"v9_{name}_{stat}_{sec}"]=np.asarray(v,dtype=float)
            out[f"v9_pressure_flow_{sec}"]=mean[:,0]*np.tanh(mean[:,2])
            out[f"v9_pressure_price_{sec}"]=mean[:,0]*mean[:,3]
            out[f"v9_pressure_snr_{sec}"]=mean[:,0]/(std[:,0]+.1)
            out[f"v9_flow_snr_{sec}"]=mean[:,2]/(std[:,2]+1.)
            out[f"v9_vol_cost_{sec}"]=std[:,3]*np.sqrt(sec)/(g.spread.to_numpy()+4.8)
            out[f"v9_history_share_{sec}"]=np.minimum((ts-int(ot[0]))/1e9/sec,1.)
        # v8的滞后源也只查询原决策状态，不用以后快照填充。
        for lag in (1,3,10):
            ix=np.searchsorted(ot,ts-int(lag*1e9),side="right")-1
            safe=np.maximum(ix,0)
            for source in sources[:4]+["spread",sources[4]]:
                delta=g[source].to_numpy()-old[source].to_numpy()[safe]
                delta[ix<0]=0
                out[f"v8_delta_{source}_{lag}"]=delta
        parts.append(pd.DataFrame(out,index=g.index))
    computed=pd.concat(parts).sort_index()
    result=d.drop(columns=[c for c in computed if c in d]).join(computed)
    return result


def new_factors(d):
    """新增12个成本条件与压力响应因子；不重复新增已有盘口静态量。"""
    parts=[];descriptions={}
    for _,g in d.groupby("context_id",sort=False):
        ts=g.ts_ns.to_numpy(np.int64);v={}
        cost=g.spread.to_numpy()+4.8
        for sec in (3,10,30):
            pressure=g.imbalance_l1.to_numpy()
            move=g[f"momentum_{sec}s"].to_numpy()
            vol=g[f"realized_vol_{sec}s"].to_numpy()
            direction=np.sign(move)
            v[f"v11_pressure_cost_alignment_{sec}"]=pressure*direction*np.maximum(abs(move)-cost,0)
            v[f"v11_flow_cost_excess_{sec}"]=g[f"signed_flow_{sec}s"].to_numpy()*np.maximum(vol-cost,0)
            v[f"v11_entry_fragility_{sec}"]=g[f"exec_gap_max_{min(sec,10)}s"].to_numpy()/np.maximum(g.exec_min_depth_log.to_numpy(),.1) if sec!=30 else g.exec_gap_max_10s.to_numpy()*g.spread.to_numpy()/np.maximum(g.exec_min_depth_log.to_numpy(),.1)
            age=g.bid_age.to_numpy()-g.ask_age.to_numpy()
            v[f"v11_age_pressure_response_{sec}"]=age*g[f"matched_book_flow_{sec}s"].to_numpy()/np.maximum(vol,1.)
        parts.append(pd.DataFrame(v,index=g.index))
    extra=pd.concat(parts).sort_index()
    assert np.isfinite(extra.to_numpy()).all()
    for name in extra:
        sec=int(name.rsplit("_",1)[1])
        if "pressure_cost_alignment" in name:
            descriptions[name]=f"一档量不平衡×过去{sec}秒价格方向×max(过去价格位移绝对跳数−当前价差−4.8,0)"
        elif "flow_cost_excess" in name:
            descriptions[name]=f"过去{sec}秒方向成交代理×max(过去波动跳数−当前价差−4.8,0)"
        elif "entry_fragility" in name:
            descriptions[name]=(f"过去{sec}秒最大报价间隔/当前一档薄侧深度log1p" if sec!=30 else
                                "过去10秒最大报价间隔×当前价差/当前一档薄侧深度log1p；名称30为组标识，不代表30秒窗口")
        else:
            descriptions[name]=f"买一报价寿命减卖一报价寿命，乘过去{sec}秒同价格坐标盘口流量代理，再除以max(过去波动跳数,1)"
    return pd.concat([d,extra],axis=1),descriptions


def build():
    """全量重算基础因子，并在旧决策时间点逐列验证同一400因子。"""
    base=load_base();stream=prepare_stream(read_raw())
    active=stream[stream.session_name!="非连续竞价"]
    frames=[]
    for sid,g in active.groupby("session_id",sort=False):
        reset=(~g.feature_valid)|(~g.feature_valid.shift(fill_value=False))
        reset|=(g.ts_ns.diff()>int(5e9))|(g.trade_volume.diff()<0)|(g.trade_balance.diff()<0)
        segments=reset.cumsum()
        for _,b in g[g.feature_valid].groupby(segments[g.feature_valid],sort=False):
            if len(b)<2 or b.ts_ns.iloc[-1]-b.ts_ns.iloc[0]<int(30e9):
                continue
            f=pd.concat([session_factors(b),extension_factors(b)],axis=1)
            valid=np.isfinite(f.to_numpy()).all(axis=1)
            meta=b.loc[valid,["ts_ns","trade_date","session_id","close_ns"]]
            frames.append(meta.join(f.loc[valid]))
    dense=pd.concat(frames).sort_values("ts_ns").reset_index(drop=True)
    dense,_=execution_features(dense,stream)
    dense,_=extend(dense,stream,FEES)
    dense=expand_current(dense)
    dense=history_factors(dense,base)
    old=dense.set_index("ts_ns").loc[base.ts_ns]
    np.testing.assert_allclose(old[OLD["pool_features"]],base[OLD["pool_features"]],rtol=1e-6,atol=5e-6)
    # 原行保留冻结数值避免累计方差算法产生末位舍入差；不更改特征含义。
    ix=dense.ts_ns.isin(base.ts_ns)
    dense.loc[ix,OLD["pool_features"]]=base[OLD["pool_features"]].to_numpy()
    dense["original_decision"]=ix
    assert np.isfinite(dense[OLD["pool_features"]].to_numpy()).all()
    dense.to_parquet(OUT/"dense.parquet",index=False)
    augmented,info=new_factors(dense)
    # 各日中途截断再计算新增因子，确认完整未来不会影响历史前缀。
    for _,g in dense.groupby("trade_date",sort=False):
        stop=g.index[len(g)//2]
        prefix,_=new_factors(dense.iloc[:stop+1])
        pd.testing.assert_frame_equal(prefix[list(info)],augmented.loc[:stop,list(info)])
    augmented.to_parquet(OUT/"dense_extra.parquet",index=False)
    csv(OUT/"新增因子12项.csv",pd.DataFrame([dict(因子=k,定义=v) for k,v in info.items()]))
    dump(OUT/"coverage_prepared.json",dict(rows=len(dense),original_rows=len(base),extra_rows=len(dense)-len(base),
                                          factor_count=400,added_factors=list(info),same_point_features_verified=True,prefix_checks=7))
    print(f"更密快照准备完成：{len(base):,}→{len(dense):,}，同点400因子一致，新12因子前缀检查通过",flush=True)


if __name__=="__main__":
    build()
