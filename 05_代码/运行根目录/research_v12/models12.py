"""保留因子尾部、训练内重叠权重及金额敏感学习；不修改旧版实现。"""

from common12 import *
from model11 import component, value, compose
from preprocess import fitted_scale, transform, weights
from scipy.special import logit
from sklearn.linear_model import LogisticRegression


def configs():
    """只预设五项相互可解释的对照，不根据后三日追加超参数。"""
    return [dict(id="cat_native",kind="cat",unique=False,objective="hurdle"),
            dict(id="cat_native_unique",kind="cat",unique=True,objective="hurdle"),
            dict(id="lgb_native_unique",kind="lgb",unique=True,objective="hurdle"),
            dict(id="cat_payoff_unique",kind="cat",unique=True,objective="payoff"),
            dict(id="lgb_payoff_unique",kind="lgb",unique=True,objective="payoff")]


def interval_uniqueness(starts, ends):
    """每个历史标签区间按持续时间平均重叠倒数，降低同一行情的重复权重。

    时间先减整数原点再转秒，保持纳秒先后精度；仅传入训练区间，
    因此训练权重可以使用已经完成的历史标签，不读取评价日事件。
    """
    starts=np.asarray(starts,np.int64);ends=np.asarray(ends,np.int64)
    assert len(starts)==len(ends) and (ends>starts).all()
    clock=np.unique(np.r_[starts,ends]);a=np.searchsorted(clock,starts);b=np.searchsorted(clock,ends)
    changes=np.zeros(len(clock)+1,np.int64)
    np.add.at(changes,a,1);np.add.at(changes,b,-1)
    overlap=changes.cumsum()[:-1]
    dt=np.diff(clock).astype(float)/1e9
    area=np.r_[0.,np.cumsum(np.divide(dt,overlap[:-1],out=np.zeros_like(dt),where=overlap[:-1]>0))]
    return (area[b]-area[a])/((ends-starts).astype(float)/1e9)


def training(data,labels,days,next_ns):
    """全训练标签实际退出早于验证起点，保持和上一版相同当前资格过滤。"""
    exits=labels[["exit_long","exit_short"]].max(axis=1).fillna(0).to_numpy(np.int64)
    mask=data.trade_date.isin(days).to_numpy()&eligible(data).to_numpy()
    mask&=np.isfinite(labels[["net_long","net_short"]]).all(axis=1).to_numpy()
    mask&=(data.ts_ns.to_numpy()+int(10e9)<next_ns)&(exits<next_ns)
    return np.flatnonzero(mask)


def train_weights(d,lab,unique):
    """先消除区间重叠，再保持每交易日总权重相同；不提高正例占比。"""
    if not unique:return weights(d)
    out=pd.Series(1.,index=d.index)
    for _,g in d.groupby("session_id",sort=False):
        labels=lab.loc[g.index]
        ends=labels[["exit_long","exit_short"]].max(axis=1).fillna(0).to_numpy(np.int64)
        ends=np.maximum(ends,g.ts_ns.to_numpy()+int(8e9))
        out.loc[g.index]=interval_uniqueness(g.ts_ns.to_numpy(),ends)
    for _,g in d.groupby("trade_date",sort=False):
        out.loc[g.index]/=out.loc[g.index].sum()
    return (out/out.mean()).to_numpy()


def scaler(d,names):
    """树模型无需标准化；保留有限原值，不以历史分位截断罕见信号。"""
    names=[n for n in names if d[n].std()>1e-9]
    assert not any(n.startswith(("target_","net_","future_")) for n in names)
    return dict(features=names,mode="native",lower=np.full(len(names),-np.inf),upper=np.full(len(names),np.inf),
                mean=np.zeros(len(names)),std=np.ones(len(names)))


def fit(config,data,labels,days,next_ns):
    """金额加权分类估计盈利金额份额，而非盈利概率，必须区别命名。"""
    rows=training(data,labels,days,next_ns);d=data.iloc[rows];lab=labels.iloc[rows]
    pre=scaler(d,PLAN11["features"]);x=transform(d,pre)
    w=train_weights(d,lab,config["unique"]);filled=lab.filled.to_numpy(bool)
    y=lab[["net_long","net_short"]].to_numpy(float);kind=config["kind"]
    models={"fill":component(kind,"classification",x,filled.astype(int),w)}
    stats={}
    for j,side in enumerate(SIDES):
        good=filled&(y[:,j]>0);bad=filled&(y[:,j]<=0)
        models[f"profit_{side}"]=component(kind,"classification",x[filled],(y[filled,j]>0).astype(int),w[filled])
        models[f"gain_{side}"]=component(kind,"regression",x[good],y[good,j],w[good]) if good.any() else {"constant":0.}
        models[f"loss_{side}"]=component(kind,"regression",x[bad],-y[bad,j],w[bad]) if bad.any() else {"constant":0.}
        if config["objective"]=="payoff":
            nonzero=filled&(np.abs(y[:,j])>1e-9)
            weighted=w[nonzero]*abs(y[nonzero,j]);weighted/=weighted.mean()
            models[f"utility_{side}"]=component(kind,"classification",x[nonzero],(y[nonzero,j]>0).astype(int),weighted)
            models[f"absolute_{side}"]=component(kind,"regression",x[filled],abs(y[filled,j]),w[filled])
        stats[side]=dict(positive=int(good.sum()),negative=int(bad.sum()),positive_weight_share=float(w[good].sum()/w[filled].sum()))
    last=lab[["exit_long","exit_short"]].max(axis=1).fillna(0)
    return dict(config=config,preprocess=pre,components=models,days=days,rows=len(rows),next_ns=int(next_ns),
                last_ns=int(d.ts_ns.max()),last_exit_ns=int(last.max()),counts=stats,
                weights=dict(min=float(w.min()),max=float(w.max()),effective_n=float(w.sum()**2/(w@w))))


def recombine(s,objective):
    """金额份额q满足E[净收益]=E[绝对净收益]×(2q−1)，不是普通胜率。"""
    s=compose(s)
    if objective=="payoff":
        for side in SIDES:s[f"pred_{side}"]=s.p_fill*s[f"absolute_{side}"]*(2*s[f"utility_{side}"]-1)
    return s


def predict(bundle,data):
    """所有预测只读取白名单，实际成交状态不参与开仓过滤。"""
    x=transform(data,bundle["preprocess"]);m=bundle["components"]
    s=data[META].reset_index(drop=True).copy();s["p_fill"]=np.clip(value(m["fill"],x,True),0,1)
    for side in SIDES:
        s[f"p_{side}"]=np.clip(value(m[f"profit_{side}"],x,True),0,1)
        s[f"gain_{side}"]=np.maximum(value(m[f"gain_{side}"],x),0)
        s[f"loss_{side}"]=np.maximum(value(m[f"loss_{side}"],x),0)
        if bundle["config"]["objective"]=="payoff":
            s[f"utility_{side}"]=np.clip(value(m[f"utility_{side}"],x,True),0,1)
            s[f"absolute_{side}"]=np.maximum(value(m[f"absolute_{side}"],x),0)
    return recombine(s,bundle["config"]["objective"])


def calibrate(history,labels,objective):
    """历史前推概率、金额份额和幅度校准；不同输出对应不同权重与真值。"""
    lab=labels.set_index("ts_ns").loc[history.ts_ns].reset_index(drop=True)
    mask=eligible(history).to_numpy()&np.isfinite(lab[["net_long","net_short"]]).all(axis=1).to_numpy()
    s=history[mask].reset_index(drop=True);lab=lab[mask].reset_index(drop=True)
    jobs=[("p_fill",np.ones(len(s),bool),lab.filled.to_numpy(int),np.ones(len(s)))]
    filled=lab.filled.to_numpy(bool)
    for side in SIDES:
        y=lab[f"net_{side}"].to_numpy()
        jobs.append((f"p_{side}",filled,(y>0).astype(int),np.ones(len(s))))
        if objective=="payoff":jobs.append((f"utility_{side}",filled&(abs(y)>1e-9),(y>0).astype(int),abs(y)))
    cals={};factors={}
    for name,ok,y,w in jobs:
        if min(int(y[ok].sum()),int((1-y[ok]).sum()))<20:cals[name]=None;continue
        x=logit(np.clip(s.loc[ok,name].to_numpy(),1e-6,1-1e-6))[:,None]
        m=LogisticRegression(C=.2,max_iter=300).fit(x,y[ok],sample_weight=w[ok]/w[ok].mean())
        cals[name]=m if m.coef_[0,0]>0 else None
    for side in SIDES:
        y=lab[f"net_{side}"].to_numpy()
        for prefix,ok,truth in (("gain",filled&(y>0),y),("loss",filled&(y<=0),-y),("absolute",filled,abs(y))):
            name=f"{prefix}_{side}"
            if name not in s:continue
            if ok.sum()<20:factors[name]=1.;continue
            ratio=float(np.sum(truth[ok])/np.maximum(s.loc[ok,name].sum(),1e-8))
            # 收缩比率减少少数尾部样本导致的大幅放大；范围在实验前固定。
            shrink=ok.sum()/(ok.sum()+200)
            factors[name]=float(np.clip(1+shrink*(ratio-1),.5,2.))
    return dict(models=cals,factors=factors,last_ns=int(s.ts_ns.max()),
                last_exit_ns=int(lab[["exit_long","exit_short"]].max(axis=1).fillna(0).max()),objective=objective)


def adjusted(scores,cal,objective,amplitude=False):
    """幅度校准单列对照，不偷偷改变只检验尾部裁剪的模型口径。"""
    if cal is None:return scores.copy()
    assert max(cal["last_ns"],cal["last_exit_ns"])<int(scores.ts_ns.min())
    s=scores.copy()
    for name,m in cal["models"].items():
        if m is not None:s[name]=m.predict_proba(logit(np.clip(s[name].to_numpy(),1e-6,1-1e-6))[:,None])[:,1]
    if amplitude:
        for name,ratio in cal["factors"].items():s[name]*=ratio
    return recombine(s,objective)
