"""结果稳定性和因子使用情况诊断；事后删除只作敏感性分析，不改变交易规则。"""

from common13 import *
from audit12 import average_precision
from rules13 import RULES


def payoff_metrics(y, prediction):
    """金额排序指标与其基准同口径计算，不称为收益率或胜率。"""
    ap = average_precision(y>0,prediction,abs(y))
    base = np.maximum(y,0).sum()/abs(y).sum()
    return dict(payoff_ap=ap,payoff_base=float(base),lift=float(ap/base))


def main():
    """保留全部反例，不能用最终期因子重要性反选模型或因子。"""
    plan = read(OUT/"plan.json")
    labels = load_labels().set_index("ts_ns")
    importance,leaveout,tail,conditional = [],[],[],[]
    for config in plan["configs"]:
        for _,_,suffix in FOLDS:
            b = joblib.load(OUT/"models"/f"{config['id']}_{suffix}.joblib")
            names = b["preprocess"]["features"]
            for key,m in b["components"].items():
                if isinstance(m,dict):
                    continue
                values = np.asarray(m.feature_importances_,float)
                share = values/max(values.sum(),1e-12)
                for i in np.argsort(-share):
                    importance.append(dict(model=config["id"],phase=suffix,component=key,feature=names[i],
                                           importance_share=float(share[i]),new_factor=names[i].startswith("v13_")))
    for name in ["v11_cat"]+[c["id"] for c in plan["configs"]]:
        s = reference("final") if name=="v11_cat" else pd.read_parquet(OUT/"adjusted"/f"{name}_final.parquet")
        lab = labels.loc[s.ts_ns]
        ok = eligible(s).to_numpy() & np.isfinite(lab[["net_long","net_short"]]).all(axis=1).to_numpy()
        s,lab = s[ok].reset_index(drop=True),lab[ok].reset_index(drop=True)
        y = lab[["net_long","net_short"]].to_numpy(float)
        pred = s[["pred_long","pred_short"]].to_numpy(float)
        for removed in [None]+DATES[4:]:
            keep = np.ones(len(s),bool) if removed is None else s.trade_date.to_numpy()!=removed
            leaveout.append(dict(model=name,omitted="无" if removed is None else removed,rows=int(keep.sum()),**payoff_metrics(y[keep],pred[keep])))
        side = pred.argmax(axis=1)
        order = np.argsort(-pred.max(axis=1),kind="stable")[:20]
        for rank,i in enumerate(order,1):
            tail.append(dict(model=name,rank=rank,ts_ns=int(s.ts_ns.iloc[i]),trade_date=s.trade_date.iloc[i],
                             clock=str(pd.Timestamp(int(s.ts_ns.iloc[i]),unit="ns",tz="UTC").tz_convert("Asia/Shanghai")),
                             direction="long" if side[i]==0 else "short",predicted_net=float(pred[i,side[i]]),
                             actual_net=float(y[i,side[i]]),filled=bool(lab.filled.iloc[i]),p_fill=float(s.p_fill.iloc[i]),
                             conditional_net=float(pred[i,side[i]]/max(s.p_fill.iloc[i],1e-12))))
        # 取消概率使负条件收益接近零，但这不是正交易优势；另外报告未乘成交率的排序。
        conditional_pred = pred/np.maximum(s.p_fill.to_numpy()[:,None],1e-12)
        conditional.append(dict(model=name,score="下单净期望",**payoff_metrics(y,pred)))
        conditional.append(dict(model=name,score="成交后条件净期望，仅诊断",**payoff_metrics(y,conditional_pred)))
        if name=="cat_event_added":
            top_ns = int(s.ts_ns.iloc[order[0]])
            for sec in (0,8,30,60):
                keep = np.abs(s.ts_ns.to_numpy()-top_ns)>sec*10**9
                leaveout.append(dict(model=name,omitted=f"最高净预测时点正负{sec}秒，事后诊断",rows=int(keep.sum()),**payoff_metrics(y[keep],pred[keep])))
    csv(OUT/"模型因子重要性.csv",pd.DataFrame(importance))
    csv(OUT/"删日与局部敏感性.csv",pd.DataFrame(leaveout))
    csv(OUT/"最高净预测点复核.csv",pd.DataFrame(tail))
    csv(OUT/"成交率对排序影响.csv",pd.DataFrame(conditional))
    trades = []
    for name in RULES:
        for _,_,suffix in FOLDS:
            t = pd.read_csv(OUT/"trades"/f"{name}_{suffix}.csv")
            if len(t):
                t.insert(0,"strategy",name)
                t.insert(1,"phase",suffix)
                t["decision_clock"] = pd.to_datetime(t.decision_ns,utc=True).dt.tz_convert("Asia/Shanghai").astype(str)
                t["entry_clock"] = pd.to_datetime(t.entry_ns,utc=True).dt.tz_convert("Asia/Shanghai").astype(str)
                t["exit_clock"] = pd.to_datetime(t.exit_ns,utc=True).dt.tz_convert("Asia/Shanghai").astype(str)
                trades.append(t)
    csv(OUT/"全部规则诊断交易.csv",pd.concat(trades,ignore_index=True))
    print(pd.DataFrame(leaveout).query("model=='cat_event_added'").to_string(index=False),flush=True)
    print(pd.DataFrame(conditional).to_string(index=False),flush=True)


if __name__=="__main__":
    main()
