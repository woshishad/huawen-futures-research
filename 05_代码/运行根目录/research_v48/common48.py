"""User-authorized four-date fit and three-date frozen ensemble experiment."""
from pathlib import Path
import sys, time, warnings
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'research_v44'))
from common44 import *
from common44 import OUT as V44, BASE as V43
sys.path.insert(0, str(ROOT / 'research_v29'))
import common29 as old
import execution29 as execution
import audit29 as independent
sys.path.insert(0, str(ROOT / 'diagnostics_v47_reproduction'))
from reproduce import ledger, exact_trades

OUT = WORKSPACE / '04_实验结果/v48_四日训练旧新模型融合'
DOC = WORKSPACE / '02_研究文档/v48'
TRAIN = ['2026-06-15','2026-06-16','2026-06-17','2026-06-18']
TEST = ['2026-06-22','2026-06-23','2026-06-24']
OOF = ['2026-06-17','2026-06-18']
for p in [OUT,DOC,*[OUT/k for k in ['models','predictions','runs','checkpoints']]]:
    p.mkdir(parents=True,exist_ok=True)

def load():
    return (pd.read_parquet(V43/'metadata.parquet'),pd.read_parquet(V43/'labels.parquet'),
            pd.read_parquet(V44/'labels.parquet'),np.load(V44/'features_5s.npy',mmap_mode='r'))

def indices(meta,y,z):
    test=np.flatnonzero(meta.trade_date.isin(TEST))
    a=meta.loc[meta.trade_date.isin(TRAIN),['ts_ns','session_id']].copy()
    a['bucket']=a.ts_ns//(2*NS)
    rows=a.drop_duplicates(['session_id','bucket']).index.to_numpy()
    end=np.maximum(y.last_ns,z.last_ns).to_numpy()
    boundary=int(meta.ts_ns.iloc[test].min())
    rows=rows[(meta.ts_ns.iloc[rows].to_numpy()+180*NS<boundary)&(end[rows]+10*NS<boundary)]
    selected=[]
    for day in TRAIN:
        d=rows[meta.trade_date.iloc[rows].eq(day).to_numpy()]
        selected.extend(d[np.linspace(0,len(d)-1,min(1600,len(d)),dtype=int)])
    fit=np.array(sorted(selected),int)
    assert set(meta.trade_date.iloc[fit])==set(TRAIN)
    assert end[fit].max()+10*NS<boundary
    return fit,test

def freeze():
    protected=[V43/'metadata.parquet',V43/'labels.parquet',V44/'labels.parquet',V44/'features_5s.npy',ROOT/OLD['books_path']]
    for phase in OOF:
        protected += [V43/'models'/f'{family}_{phase}.joblib' for family in ['catboost','xgboost','lightgbm']]
        protected += [V44/'models'/f'L1_xgboost_515_{phase}.joblib']
    protected += [V44/'predictions/M1_routed_2026-06-18.parquet']
    for phase in ['2026-06-18','final']:
        protected += [old.V27/'models'/f'd5_lr030_{phase}.joblib',old.V27/'predictions'/f'd5_lr030_n700_{phase}.parquet',
                      WORKSPACE/'04_实验结果/v18_规则模型融合/models'/f'stack_rules_take2_{phase}.joblib',
                      WORKSPACE/'04_实验结果/v18_规则模型融合/predictions'/f'stack_rules_take2_{phase}.parquet']
    protected += [WORKSPACE/'04_实验结果/v18_规则模型融合/模型输入.parquet',Path(execution.__file__),Path(independent.__file__)]
    plan=dict(version='v48',train_dates=TRAIN,test_dates=TEST,independent_unseen=False,
        user_override='Latest request overrides five/two split for this ensemble experiment.',
        architecture='Old v29 direction700 and learned v18 stack retained. Refit current CatBoost direction, XGBoost amplitude, LightGBM RV, pooled XGBoost5/8/10s opportunity on all four training dates. Never load a v45 five-date fitted model.',
        calibration='New base temperatures and biases from true OOF17/18 only. Fusion inputs from both old and new OOF18. First half chronological18 anchors fit temporary fusion, purge180s plus labelend10s, second half tunes policies; final fusion refit all eligible OOF18.',
        fusion='L2-regularized logistic stacking C=.02 with standardized causal old direction/net scores and new direction/opportunity/amplitude/RV; predict10s direction and within10s1.5cost events. Certified gradient and no convergence warnings.',
        candidates='Old unchanged; current vote3; learned fusion vote3; old-positive-net plus learned confirmation; old/new union with learned strong-opposite veto. Finite grid on policy half18 only.',
        execution='Common original v29 fixed60,TPnet200,SLnet1000;one lot and one position,close cooldown2s,cancel retry after resolution,max30/day,MTMdaystop2000;fee20+half tick each side;bid/ask100ms;no mid fills.',
        selection='Per family rank active then net-.25MTMdd on internal policy portion18, tie fewer trades,id. Freeze before final evaluation. Global diagnostic from same ranking. Official requires >=5 internal trades,positive base and both stress nets; cash otherwise.',
        reports='Every family, every date, net/lot,MTMdd,slip1 and500ms; classification baseline,regressionRMSE/R2; same frozen three-day models; all historical dates reused.',
        inputs={str(p):digest(p) for p in protected})
    path=OUT/'plan.json'
    if path.exists():assert read(path)==plan,'v48 plan changed'
    else:dump(path,plan)
    return plan
