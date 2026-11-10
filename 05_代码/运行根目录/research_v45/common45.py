"""Authoritative five-day fit / two-day validation contract, v45 onward."""
from pathlib import Path
import sys,time,json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'research_v44'))
from common44 import *
from common44 import OUT as V44,BASE as V43
OUT=WORKSPACE/'04_实验结果/v45_前五天训练后两天验证'
DOC=WORKSPACE/'02_研究文档/v45'
LOG=WORKSPACE/'06_运行日志/v45'
TRAIN_DATES=['2026-06-15','2026-06-16','2026-06-17','2026-06-18','2026-06-22']
TEST_DATES=['2026-06-23','2026-06-24']
OOF_DATES=['2026-06-17','2026-06-18','2026-06-22']
FOLDS={'final':(TRAIN_DATES,TEST_DATES)}
for p in [OUT,DOC,LOG,*[OUT/n for n in ['models','predictions','runs','checkpoints','explanations','plots']]]:p.mkdir(parents=True,exist_ok=True)

def load():
    m,y=load43();z=pd.read_parquet(V44/'labels.parquet');return m,y,z

def indices(meta,y,z):
    holdout=np.flatnonzero(meta.trade_date.isin(TEST_DATES));train=np.flatnonzero(meta.trade_date.isin(TRAIN_DATES))
    f=meta.iloc[train][['ts_ns','session_id']].copy();f['bucket']=f.ts_ns//(2*NS);fit=f.drop_duplicates(['session_id','bucket']).index.to_numpy()
    boundary=int(meta.ts_ns.iloc[holdout].min());end=np.maximum(y.last_ns,z.last_ns)
    fit=fit[(meta.ts_ns.iloc[fit].to_numpy()+180*NS<boundary)&(end.iloc[fit].to_numpy()+10*NS<boundary)]
    # Uniform sampling within each of the five dates preserves all dates.
    picked=[]
    for day in TRAIN_DATES:
        a=fit[meta.trade_date.iloc[fit].eq(day).to_numpy()];picked.extend(a[np.linspace(0,len(a)-1,min(len(a),1600),dtype=int)])
    fit=np.array(sorted(picked),int)
    assert set(meta.trade_date.iloc[fit])==set(TRAIN_DATES)
    return fit,holdout

def freeze():
    plan=dict(version='v45',train_dates=TRAIN_DATES,validation_and_backtest_dates=TEST_DATES,
        internal_oof_dates=OOF_DATES,independent_unseen=False,
        fitting='All five dates enter final fit. First causal point per2s bucket, at most1600 uniformly spaced anchors per train date. All preprocessing/factor ranking/target scaling fit-only.180s input embargo and label-end+10s purge.',
        calibration='Reuse genuine historical forward predictions17/18/22 from v43/v44 models trained strictly before their date; only these dates set temperatures,bias,EV bins,frequency/strategy choice; never use23/24 labels.',
        scope='Retrain 3 baseline bundles CatBoost/XGBoost/LightGBM,8 opportunity bundles including converged sparse; reconstruct equal/routed ensemble. Old models are internal OOF producers,not final deployed prediction sources.',
        fixed_research_choices='Retain L1-XGBoost factor branch and routing Cat direction,XGB opportunity,LGB RV from previous early17/18 selection; no new architecture search.',
        data_labels='Same515factor causal5s input; L1 within5/8/10s ordered1.2/1.5/1.7cost; L2 delayed executable net outcomes; same costs/executor/cap10 and one-lot orders asv44.',
        selection='Forward17/18/22 each used solely inside first5 training pool; choose8/12/15 event budget on historical replay; economic and no-EV diagnostic separate; official requires all3 dates8-12entries,positive net,zero unresolved and pooled two stress profits positive.',
        reporting='Only23/24 contribute final model accuracy,daily entries,net per lot,MTMdrawdown,slip1/500ms/fixed100 pressure. Report all candidates without final reselection.',
        inputs={str(p.relative_to(WORKSPACE)):digest(p) for p in [V43/'metadata.parquet',V43/'labels.parquet',V44/'labels.parquet',V44/'features_5s.npy']})
    p=OUT/'plan.json'
    if p.exists():assert read(p)==plan
    else:dump(p,plan)
    return plan
