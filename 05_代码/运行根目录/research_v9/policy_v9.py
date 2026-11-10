"""前推概率校准、置信度/状态策略和含延迟止盈止损的撮合扩展。"""

import numpy as np
import pandas as pd
from env_v9 import *


def probability(scores,h):
    """固定七档类别次序，调用处不得用实际标签推导预测。"""
    return scores[[f"p_{h}_{c}" for c in range(7)]].to_numpy(float)


def net_values(scores,h):
    """读取模型预测而非真实净收益标签。"""
    return scores[[f"net_{h}_{s}" for s in SIDES]].to_numpy(float)


def calibrate(scores,data,h):
    """仅历史前推预测用于温度校准和分桶收益，不用训练内拟合预测。"""
    d=data.set_index("ts_ns").loc[scores.ts_ns].reset_index()
    keep=spaced_sample(d[eligible(d,h)],seconds=h+3)
    s=scores.set_index("ts_ns").loc[keep.ts_ns].reset_index()
    labels=classes(targets(keep))[:,HS.index(h)]
    p=probability(s,h)
    losses=[]
    for temp in (.7,1.,1.4,2.):
        adjusted=normalize(p**(1/temp))
        losses.append(float(-np.log(adjusted[np.arange(len(adjusted)),labels]).mean()))
    temperature=(.7,1.,1.4,2.)[int(np.argmin(losses))]
    p3=aggregate(normalize(p**(1/temperature)))
    pred=net_values(s,h)
    truth=keep[[f"target_{h}_{side}" for side in SIDES]].to_numpy()
    mean_bias=(truth-pred).mean(0)
    # 误差分位数是历史经验下界，不宣称相关高频样本满足独立共形覆盖保证。
    quantile=np.quantile(truth-pred,.1,axis=0)
    buckets={}
    for side,col in enumerate((2,0)):
        bins=np.searchsorted([.4,.5,.6,.7],p3[:,col],side="right")
        overall=float(truth[:,side].mean())
        for b in range(5):
            values=truth[bins==b,side]
            n=len(values)
            shrink=(values.sum()+30*overall)/(n+30)
            se=float(values.std(ddof=1)/np.sqrt(n)) if n>=2 else 1e6
            buckets[f"{side}_{b}"]={"mean":float(shrink),"lower":float(shrink-1.64*se),"count":n}
    return {"temperature":temperature,"temperature_losses":losses,"bias":mean_bias.tolist(),"residual_q10":quantile.tolist(),
            "buckets":buckets,"dates":sorted(d.trade_date.unique()),"last_ns":int(d.ts_ns.max()),"samples":len(keep)}


def calibrated(scores,h,calibration=None):
    """校准参数来自严格更早日期，对当前日只做变换。"""
    p=probability(scores,h)
    if calibration is not None:
        assert calibration["last_ns"]<int(scores.ts_ns.min())
        p=normalize(p**(1/calibration["temperature"]))
    p3=aggregate(p)
    net=net_values(scores,h)
    empirical=np.full_like(net,-1e6)
    lower=np.full_like(net,-1e6)
    if calibration is not None:
        for side,col in enumerate((2,0)):
            bins=np.searchsorted([.4,.5,.6,.7],p3[:,col],side="right")
            for b in range(5):
                record=calibration["buckets"][f"{side}_{b}"]
                if record["count"]>=20:
                    empirical[bins==b,side]=record["mean"]
                    lower[bins==b,side]=record["lower"]
    return p3,net,empirical,lower


def policies():
    """有限且预注册的14条规则，亏损门槛不伪装成正期望交易。"""
    rows=[{"id":"net0","mode":"net","threshold":0.}, {"id":"net1","mode":"net","threshold":1.},
          {"id":"calibrated_net","mode":"bias","threshold":0.},
          {"id":"empirical_net","mode":"empirical","threshold":0.},
          {"id":"empirical_lower","mode":"lower","threshold":0.}]
    rows += [{"id":f"confidence{int(p*100)}","mode":"confidence","confidence":p} for p in (.45,.55,.65,.75)]
    rows += [{"id":"confidence55_spread1","mode":"confidence","confidence":.55,"spread":1},
             {"id":"confidence55_volatility","mode":"confidence","confidence":.55,"volatility":.5},
             {"id":"confidence55_agreement","mode":"confidence","confidence":.55,"book_agreement":True},
             {"id":"confidence55_persistence","mode":"confidence","confidence":.55,"persistence":3.},
             {"id":"confidence55_barrier","mode":"confidence","confidence":.55,"take_profit":6.,"stop_loss":10.}]
    return rows


def decisions(scores,h,policy,calibration=None,ex=Execution()):
    """当前盘口条件和过去预测持续性都不依赖未来结果。"""
    p3,net,empirical,lower=calibrated(scores,h,calibration)
    mode=policy["mode"]
    if mode=="confidence":
        value=p3[:,[2,0]]
    elif mode=="empirical":
        value=empirical
    elif mode=="lower":
        value=lower
    else:
        value=net.copy()
        if mode=="bias":
            value+=np.array(calibration["bias"]) if calibration else -1e6
    side=value.argmax(1)
    sign=np.where(side==0,1,-1)
    threshold=policy.get("confidence",policy.get("threshold",0.))
    valid=(value.max(1)>threshold)&eligible(scores,h,ex).to_numpy()&(scores.spread.to_numpy()<=policy.get("spread",3)+1e-6)
    if mode=="confidence":
        valid &= p3[:,[2,0]].max(1)>p3[:,1]
    if "volatility" in policy:
        valid &= scores.v9_vol_cost_30.to_numpy()>=policy["volatility"]
    if policy.get("book_agreement"):
        valid &= sign*scores.imbalance_l1.to_numpy()>.1
    if "persistence" in policy:
        start=None
        old_sign,old_context=None,None
        for i,row in enumerate(scores.itertuples()):
            if not valid[i] or sign[i]!=old_sign or row.context_id!=old_context:
                start=int(row.ts_ns)
            original=bool(valid[i])
            valid[i] &= int(row.ts_ns)-start>=int(policy["persistence"]*1e9)
            old_sign=sign[i] if original else None
            old_context=row.context_id
    result=scores.loc[valid,META].copy()
    result["direction"]=sign[valid]
    result["confidence"]=p3[np.arange(len(p3)),np.where(side==0,2,0)][valid]
    result["predicted_net_ticks"]=net[np.arange(len(net)),side][valid]
    return result


def simulate(scores,books,fees,h,policy,calibration=None,ex=Execution()):
    """扩展既有逐快照撮合规则；止盈止损先触发再延迟成交，不能按触发价成交。"""
    selected=decisions(scores,h,policy,calibration,ex)
    audit={"eligible_signals":len(selected),"signals":0,"entry_timeout":0,"entry_spread_cancel":0,
           "late_exits":0,"unresolved_positions":0,"daily_blocks":0,"occupied_blocks":0}
    columns=["trade_date","session_id","decision_ns","entry_ns","exit_ns","exit_signal_ns","direction","entry_price","exit_price",
             "gross_cny","fee_cny","net_cny","holding_seconds","path_min","path_max","path_drawdown","late_exit",
             "horizon","predicted_net_ticks","confidence","exit_reason","account_fee_confirmed"]
    rows,cache,pnl,counts,stopped=[],{},{},{},set()
    occupied=-1
    delay=int(ex.latency*1e9)
    for r in selected.itertuples():
        t,day,sign=int(r.ts_ns),r.trade_date,int(r.direction)
        if t<=occupied:
            audit["occupied_blocks"]+=1
            continue
        if day in stopped or pnl.get(day,0)<=-ex.daily_loss or counts.get(day,0)>=ex.daily_limit:
            audit["daily_blocks"]+=1
            continue
        if r.session_id not in cache:
            cache[r.session_id]=book_arrays(books[r.session_id])
        qt,bid,ask,bv,av=cache[r.session_id]
        audit["signals"]+=1
        e=int(np.searchsorted(qt,t+delay,side="left" if delay else "right"))
        expires=t+delay+int(ex.entry_timeout*1e9)
        if e>=len(qt) or qt[e]>expires:
            audit["entry_timeout"]+=1
            occupied=expires
            continue
        if ask[e]-bid[e]>ex.max_spread or min(bv[e],av[e])<1:
            audit["entry_spread_cancel"]+=1
            occupied=int(qt[e])
            continue
        entry=ask[e]+ex.slip_ticks if sign==1 else bid[e]-ex.slip_ticks
        fee=sum(fees.round_trip(day,day))
        exit_signal=t+int(h*1e9)
        reason="horizon"
        if "take_profit" in policy:
            # 扫描的只是在到期之前已经到达的报价，首个触发固定后不可反悔。
            end=int(np.searchsorted(qt,exit_signal,side="left"))
            mark=bid[e+1:end]-ex.slip_ticks if sign==1 else ask[e+1:end]+ex.slip_ticks
            net=sign*(mark-entry)-fee/TICK_VALUE
            hit=np.flatnonzero((net>=policy["take_profit"])|(net<=-policy["stop_loss"]))
            if len(hit):
                j=int(hit[0])
                exit_signal=int(qt[e+1+j])
                reason="take_profit" if net[j]>=policy["take_profit"] else "stop_loss"
        x=int(np.searchsorted(qt,exit_signal+delay,side="left" if delay else "right"))
        if x>=len(qt):
            audit["unresolved_positions"]+=1
            audit["open_position"]={"entry_ns":int(qt[e]),"entry_price":float(entry*TICK),"direction":sign,"trade_date":day}
            break
        assert x>e
        exit_price=bid[x]-ex.slip_ticks if sign==1 else ask[x]+ex.slip_ticks
        gross=sign*(exit_price-entry)*TICK_VALUE
        mark=bid[e:x+1]-ex.slip_ticks if sign==1 else ask[e:x+1]+ex.slip_ticks
        path=np.r_[0.,sign*(mark-entry)*TICK_VALUE-fee]
        if (pnl.get(day,0)+path[1:]<=-ex.daily_loss).any():
            stopped.add(day)
        late=int(qt[x])-exit_signal-delay>int(2e9)
        audit["late_exits"]+=int(late)
        rows.append({"trade_date":day,"session_id":r.session_id,"decision_ns":t,"entry_ns":int(qt[e]),"exit_ns":int(qt[x]),
            "exit_signal_ns":exit_signal,"direction":sign,"entry_price":entry*TICK,"exit_price":exit_price*TICK,
            "gross_cny":gross,"fee_cny":fee,"net_cny":gross-fee,"holding_seconds":(qt[x]-qt[e])/1e9,
            "path_min":float(path.min()),"path_max":float(path.max()),"path_drawdown":float((np.maximum.accumulate(path)-path).max()),
            "late_exit":bool(late),"horizon":h,"predicted_net_ticks":r.predicted_net_ticks,"confidence":r.confidence,
            "exit_reason":reason,"account_fee_confirmed":fees.account_confirmed})
        pnl[day]=pnl.get(day,0)+gross-fee
        counts[day]=counts.get(day,0)+1
        occupied=int(qt[x])+int(ex.cooldown*1e9)
    return pd.DataFrame(rows,columns=columns),audit


def statistics(trades,audit):
    """现金和零成交胜率未定义，日内损失限制不宣称是绝对亏损上限。"""
    result=summarize(trades,{k:v for k,v in audit.items() if k!="open_position"})
    result["utility"]=result["net_cny"]-.25*result["mtm_drawdown"]
    if result["trades"]==0:
        result["win_rate"]=None
    return result


def metrics(scores,data,h,calibration=None):
    """按期限错开锚点评估，分类准确率、概率质量和收益误差分别报告。"""
    d=data.set_index("ts_ns").loc[scores.ts_ns].reset_index()
    d=spaced_sample(d[eligible(d,h)],seconds=h+3)
    s=scores.set_index("ts_ns").loc[d.ts_ns].reset_index()
    p3,net,_,_=calibrated(s,h,calibration)
    y=d[[f"target_{h}_{side}" for side in SIDES]].to_numpy()
    move=(y[:,0]-y[:,1])/2
    truth=np.where(move>.5,2,np.where(move<-.5,0,1))
    guess=p3.argmax(1)
    recalls=[float((guess[truth==c]==c).mean()) for c in range(3) if (truth==c).any()]
    confidence=p3.max(1)
    correct=(truth==guess)
    ece=0.
    for low,high in zip(np.linspace(0,1,11)[:-1],np.linspace(0,1,11)[1:]):
        mask=(confidence>low)&(confidence<=high)
        if mask.any():
            ece+=mask.mean()*abs(confidence[mask].mean()-correct[mask].mean())
    from sklearn.metrics import average_precision_score
    return {"samples":len(d),"accuracy":float(correct.mean()),"balanced_accuracy":float(np.mean(recalls)),
            "log_loss":float(-np.log(np.maximum(p3[np.arange(len(d)),truth],1e-9)).mean()),
            "brier":float(((p3-np.eye(3)[truth])**2).sum(1).mean()),"ece":float(ece),
            "rmse":float(np.sqrt(((net-y)**2).mean())),"profit_base_rate":float((y>0).mean()),
            "profit_ap":float(average_precision_score((y>0).ravel(),net.ravel()))}
