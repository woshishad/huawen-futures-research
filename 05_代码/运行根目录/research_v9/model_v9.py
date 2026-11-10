"""概率分布、直接净收益、因子组合和多任务小网络的统一模型接口。"""

import numpy as np
import pandas as pd
from env_v9 import *

NEURAL={"mlp","gru","tcn","attention"}


def configurations():
    """先声明20个方案，输出期限共享同一方案，禁止看最终日扩大搜索。"""
    specs=[("lgb_base","lgb",304), ("lgb_pool","lgb",400), ("lgb32","lgb",32),
           ("lgb96","lgb",96), ("lgb_deep","lgb_deep",96), ("lgb_balanced","lgb_balanced",96),
           ("lgb_distribution","lgb",96), ("cat96","cat",96), ("extra96","extra",96),
           ("logistic96","logistic",96), ("xgb96","xgb",96), ("lgb_recent","lgb",96),
           ("extra32","extra",32)]
    configs=[{"id":name,"kind":kind,"count":count,"window":0,"recent":name=="lgb_recent",
              "distribution_only":name=="lgb_distribution"} for name,kind,count in specs]
    for name,kind,window in (("mlp96","mlp",0),("gru8","gru",8),("gru32","gru",32),("gru64","gru",64),
                             ("tcn32","tcn",32),("tcn64","tcn",64),("attention128","attention",128)):
        configs.append({"id":name,"kind":kind,"count":96,"window":window,"recent":False,"distribution_only":False})
    return configs


def select(d,features,count):
    """各训练日稀疏抽样后按方向、波动与盈利事件稳定关联去冗余。"""
    features=[f for f in features if d[f].std()>1e-9]
    if count>=len(features):
        return features,{}
    sample=spaced_sample(d,seconds=63)
    correlations=[]
    for _,g in sample.groupby("trade_date",sort=True):
        y=targets(g)
        move=(y[:,:,0]-y[:,:,1])/2
        objectives=np.c_[move,abs(move),(y.max(2)>0).astype(float)]
        x=g[features].rank().to_numpy(float)
        y=pd.DataFrame(objectives).rank().to_numpy(float)
        x-=x.mean(0)
        y-=y.mean(0)
        norm=np.linalg.norm(x,axis=0)[:,None]*np.linalg.norm(y,axis=0)[None,:]
        correlations.append(np.divide(x.T@y,norm,out=np.zeros((len(features),15)),where=norm>1e-8))
    corr=np.stack(correlations)
    strength=np.maximum(abs(corr.mean(0))-.5*corr.std(0),0)
    score=strength[:,:5].mean(1)+.25*strength[:,5:10].mean(1)+.5*strength[:,10:].mean(1)
    ranking=sorted(range(len(features)),key=lambda j:(-score[j],features[j]))
    redundancy=sample[features].corr(method="spearman").fillna(0).to_numpy()
    chosen=[]
    for j in ranking:
        if all(abs(redundancy[j,k])<.97 for k in chosen):
            chosen.append(j)
        if len(chosen)>=count:
            break
    return [features[j] for j in chosen],dict(zip(features,map(float,score)))


def preprocessing(config,d,plan):
    """缩放和筛选仅在当前拟合段执行，包含内部早停时的独立拟合段。"""
    features=plan["base_features"] if config["count"]==304 else plan["pool_features"]
    assert not any(f.startswith(("target_","future_")) for f in features)
    chosen,rank=select(d,features,config["count"])
    return {"current":fitted_scale(d,chosen),"sequence":fitted_scale(d,SEQUENCE),"ranking":rank,
            "fit_dates":sorted(d.trade_date.unique()),"fit_max_ns":int(d.ts_ns.max())}


def classifier(kind,threads):
    """分类损失学习方向概率，超参数预算事先固定。"""
    if kind.startswith("lgb"):
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=240,num_leaves=31 if kind=="lgb_deep" else 15,
            max_depth=5 if kind=="lgb_deep" else 4,min_child_samples=120,learning_rate=.04,reg_lambda=30,
            random_state=2026,n_jobs=threads,deterministic=True,force_col_wise=True,verbosity=-1)
    if kind=="cat":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=240,depth=4,learning_rate=.04,l2_leaf_reg=25,loss_function="MultiClass",
                                 random_seed=2026,thread_count=threads,verbose=False,allow_writing_files=False)
    if kind=="extra":
        from sklearn.ensemble import ExtraTreesClassifier
        return ExtraTreesClassifier(n_estimators=140,max_depth=12,min_samples_leaf=80,max_features=.7,random_state=2026,n_jobs=threads)
    if kind=="xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=220,max_depth=4,learning_rate=.04,min_child_weight=60,reg_lambda=30,
                            n_jobs=threads,random_state=2026,tree_method="hist")
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=.05,max_iter=350,solver="lbfgs")


def regressor(kind,threads):
    """多目标净收益回归用于经济筛选，均值回归不替代方向概率分类。"""
    if kind=="cat":
        from catboost import CatBoostRegressor
        return CatBoostRegressor(iterations=240,depth=4,learning_rate=.04,l2_leaf_reg=25,loss_function="MultiRMSE",
                                 random_seed=2026,thread_count=threads,verbose=False,allow_writing_files=False)
    if kind=="extra":
        from sklearn.ensemble import ExtraTreesRegressor
        return ExtraTreesRegressor(n_estimators=140,max_depth=12,min_samples_leaf=80,max_features=.7,random_state=2026,n_jobs=threads)
    if kind=="logistic":
        from sklearn.linear_model import Ridge
        return Ridge(alpha=10000)
    if kind=="xgb":
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=220,max_depth=4,learning_rate=.04,min_child_weight=60,reg_lambda=30,
                            n_jobs=threads,random_state=2026,tree_method="hist")
    from lightgbm import LGBMRegressor
    from sklearn.multioutput import MultiOutputRegressor
    return MultiOutputRegressor(LGBMRegressor(n_estimators=240,num_leaves=31 if kind=="lgb_deep" else 15,
        max_depth=5 if kind=="lgb_deep" else 4,min_child_samples=120,learning_rate=.04,reg_lambda=30,
        random_state=2026,n_jobs=threads,deterministic=True,force_col_wise=True,verbosity=-1))


def fit(config,data,days,plan,threads=3):
    """仅用完整过去日期拟合，共同60秒可交易集用于方案间公平比较。"""
    days=days[-1:] if config["recent"] else days
    rows=np.flatnonzero((data.trade_date.isin(days)&eligible(data)&np.isfinite(targets(data)).all(axis=(1,2))).to_numpy())
    d=data.iloc[rows]
    y,z,w=targets(d),classes(targets(d)),weights(d)
    prior=np.stack([np.bincount(z[:,j],weights=w,minlength=7)/w.sum() for j in range(len(HS))])
    bundle={"config":config,"training_dates":days,"training_rows":len(d),"training_last_ns":int(d.ts_ns.max()),
            "prior":normalize(prior),"training_mean":np.average(y,axis=0,weights=w)}
    if config["kind"] in NEURAL:
        from net_v9 import train_network
        bundle.update(train_network(config,data,rows,plan,threads))
        return bundle
    pre=preprocessing(config,d,plan)
    x=transform(d,pre["current"])
    models,conditional=[],[]
    for j,h in enumerate(HS):
        # 稀有类权重仅用于一个显式对照；推理时反向修正先验避免虚增置信度。
        adjustment=1/np.sqrt(np.maximum(prior[j],.002)) if config["kind"]=="lgb_balanced" else np.ones(7)
        unique=np.unique(z[:,j])
        mapped=np.searchsorted(unique,z[:,j])
        model=classifier(config["kind"],threads).fit(x,mapped,sample_weight=w*adjustment[z[:,j]])
        models.append({"model":model,"classes":unique,"adjustment":adjustment})
        mean=[]
        for c in range(7):
            mask=z[:,j]==c
            mean.append((np.sum(y[mask,j]*w[mask,None],axis=0)+20*bundle["training_mean"][j])/(w[mask].sum()+20))
        conditional.append(mean)
    regression=None if config["distribution_only"] else regressor(config["kind"],threads).fit(x,y.reshape(len(d),-1),sample_weight=w)
    bundle.update({"preprocess":pre,"classifiers":models,"conditional":np.asarray(conditional),"regression":regression})
    return bundle


def predict(bundle,data,rows,device="cpu"):
    """只读取白名单特征和过去序列，不访问实际标签或未来可成交性。"""
    if bundle["config"]["kind"] in NEURAL:
        from net_v9 import infer
        p,net=infer(bundle,data,rows,device)
    else:
        x=transform(data.iloc[rows],bundle["preprocess"]["current"])
        probabilities=[]
        for item in bundle["classifiers"]:
            p=np.zeros((len(x),7))
            p[:,item["classes"]]=item["model"].predict_proba(x)
            probabilities.append(normalize(p/item["adjustment"]))
        p=np.stack(probabilities,axis=1)
        net=np.einsum("nhc,hcs->nhs",p,bundle["conditional"]) if bundle["regression"] is None else bundle["regression"].predict(x).reshape(-1,len(HS),2)
    result=data.iloc[rows][META+["context_id","v9_vol_cost_30","imbalance_l1"]].reset_index(drop=True)
    for j,h in enumerate(HS):
        for c in range(7):
            result[f"p_{h}_{c}"]=p[:,j,c]
        for k,s in enumerate(SIDES):
            result[f"net_{h}_{s}"]=net[:,j,k]
    assert np.isfinite(result.select_dtypes("number")).all().all()
    return result
