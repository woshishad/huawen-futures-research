"""Frozen research contract for the restarted classical ML experiment."""
from pathlib import Path
import sys, json, hashlib, time
import numpy as np
import pandas as pd
import joblib
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'research_v38'))
from common38 import WORKSPACE, COST, EX, TICK_VALUE, book_arrays, OLD, FOLDS, PHASES, OUT as V38
OUT = WORKSPACE/'04_实验结果/v43_传统机器学习十秒三任务'
DOC = WORKSPACE/'02_研究文档/v43'
LOG = WORKSPACE/'06_运行日志/v43'
NS = 10**9
SEED = 20260922
WINDOWS = [0,5,10,15,20,30,45,60]
FAMILIES = ['ridge_logistic','elastic_logistic','huber_logistic','linear_svm','rbf_svm','random_forest','extra_trees','hist_gradient','lightgbm','catboost','xgboost']
REG_TARGETS = ['return10_bps','max_up10_bps','max_down10_bps','rv10_bps']
PRED_COLS = ['p_down','p_flat','p_up','p_cost_short','p_cost_long',*REG_TARGETS]

def dump(p,obj):
    def default(v):
        if isinstance(v, np.ndarray): return v.tolist()
        if isinstance(v,np.generic): return v.item()
        if isinstance(v,Path): return str(v)
        raise TypeError(type(v).__name__)
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=default,allow_nan=False)+'\n')

def read(p): return json.loads(Path(p).read_text())
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()
def csv(p,frame): frame.to_csv(p,index=False,encoding='utf-8-sig')
def folders():
    for p in [OUT,DOC,LOG,*[OUT/n for n in ['models','predictions','windows','runs','plots','checkpoints']]]:p.mkdir(parents=True,exist_ok=True)
def load(): return pd.read_parquet(OUT/'metadata.parquet'),pd.read_parquet(OUT/'labels.parquet')
def split(meta,labels,phase):
    past,future=FOLDS[phase]
    test=np.flatnonzero(meta.trade_date.isin(future))
    a=meta.loc[meta.trade_date.isin(past),['session_id','ts_ns']].copy()
    a['bucket']=a.ts_ns//(2*NS)
    a=a.drop_duplicates(['session_id','bucket']).index.to_numpy()
    # No future-validity sampling. Purge all tasks before temporal partitions.
    a=a[labels.last_ns.iloc[a].to_numpy()+10*NS<meta.ts_ns.iloc[test].min()]
    cut=int(.8*len(a));fit,cal=a[:cut],a[cut:]
    start=int(meta.ts_ns.iloc[cal[0]])
    fit=fit[(meta.ts_ns.iloc[fit].to_numpy()+180*NS<start)&(labels.last_ns.iloc[fit].to_numpy()+10*NS<start)]
    assert len(fit)>100 and len(cal)>100
    return fit,cal,test

def freeze():
    folders()
    files=[V38/n for n in ['factors.npy','full_metadata.parquet','feature_catalog.csv']]+[ROOT/OLD['books_path']]
    plan=dict(version='v43',seed=SEED,windows=WINDOWS,families=FAMILIES,folds=FOLDS,
        costs=dict(open_fee_cny=20,close_fee_cny=0,slippage_ticks_per_side=.5,tick_value_cny=100,latency_seconds=.1),
        cost_label='within(t,t+10s] max upward/downward midpoint excursion > 1.5*(current spread*100+20+100); two independent binary labels; both may be positive; strict greater-than',
        direction='up >=1 tick, down <=-1 tick, otherwise neutral',
        volatility='sqrt(sum squared log midpoint returns over (t,t+10s]))*10000, not annualized; endpoint at or before t+10s',
        forecast_domain='all existing full factor rows with causal60s block readiness, including wide spread and session tails; no future-label masks',
        features='all515 existing factors; current plus window mean/std/current-minus-first for positive windows, every observed snapshot included; base factor internal120/180s statistics retained',
        train='first causal point per2s bucket, last20percent historical calibration,180s input embargo plus latest label end+10s purge; scalers and PCA fit-only; fixed budgets',
        svm='linear hinge and epsilon-insensitive models; exact RBF SVC/SVR on at most5000 time-uniform fitting samples and fit-only48-component PCA',
        window_selection='equal-weight mean relative improvement vs fit-only prior: direction logloss,mean long/short binary cost logloss,volatility MSE; only June17/18',
        ensembles='equal average; convex simplex weights learned on historical calibration predictions only; no future labels',
        strategies='max10gross lots including pending; every order exactly1lot; independent lot risk and shared quote depth, direction p>=0.45/0.55 and selected-side cost class p>=0.5/0.65, or predicted selected-side maximum excursion>1.5cost; fixed/adaptive TP SL; reverse probability>=0.55 on every new prediction; no10s deadline; 60/120/300s safety caps;0/20s entry spacing;max30entries/day;2000CNY marked-equity daily stop latched for new orders',
        selection='June17/18 only; >=10total trades,bothdayspositive,no unresolved required for deployment, otherwise cash; best active diagnostic separately',
        independent_unseen=False,
        inputs={str(p.resolve().relative_to(WORKSPACE)):digest(p) for p in files})
    plan=json.loads(json.dumps(plan))
    p=OUT/'plan.json'
    if p.exists():assert read(p)==plan,'Plan changed'
    else:dump(p,plan)
    return plan
