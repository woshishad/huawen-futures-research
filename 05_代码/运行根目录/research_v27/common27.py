"""Fine direction tuning with immutable feature, target and execution controls."""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'research_v26'))
from common26 import (WORKSPACE,DATES,META,SIDES,FEES,EX,TICK,TICK_VALUE,OLD,np,pd,joblib,
    read,dump,digest,csv,eligible,statistics,FEATURES,day_weights,feature_matrix,apply_filter,
    PARAMS,FOLDS,POLICIES,simulate,PROB,EARLY,load_context,split_rows,metrics,winners,model_id)
from dataclasses import asdict

SOURCE=Path(__file__).parent
OUT=WORKSPACE/'04_实验结果/v27_CatBoost精调与面试报告'
DOC=WORKSPACE/'02_研究文档/v27'
LOG=WORKSPACE/'06_运行日志/v27'
DELIVERY=WORKSPACE/'01_研究总览/面试研究报告'
V26=WORKSPACE/'04_实验结果/v26_CatBoost方向调参'
V21=WORKSPACE/'04_实验结果/v21_方向波动联合过滤'
V20=WORKSPACE/'04_实验结果/v20_短标签长持仓'
DEPTHS=list(range(3,9))
RATES=[.010,.015,.020,.025,.030,.035,.040]
ROUNDS=[500,600,700,800,900,1000]
CONFIGS={f'd{d}_lr{int(round(lr*1000)):03d}':dict(depth=d,learning_rate=lr) for d in DEPTHS for lr in RATES}
VARIANTS=['direction','past_amplitude','predicted_amplitude']
CONTROLS={'base_n250':('base',250),'depth6_n500':('depth6',500),'depth6_n1000':('depth6',1000)}


def folders():
    for p in (OUT,DOC,LOG,DELIVERY,OUT/'models',OUT/'predictions',OUT/'checkpoints',
              OUT/'curves',OUT/'signals',OUT/'trades',OUT/'rendered'):
        p.mkdir(parents=True,exist_ok=True)


def freeze():
    folders()
    code={n:digest(SOURCE/n) for n in ('common27.py','run27.py','evaluate27.py')}
    p=OUT/'plan.json'
    if p.exists():
        plan=read(p)
        assert plan['code']==code
        return plan
    old=read(V26/'plan.json')
    protected=old['protected'].copy()
    protected.update(read(V26/'本轮最终清单.json'))
    protected[str((V26/'本轮最终清单.json').relative_to(WORKSPACE))]=digest(V26/'本轮最终清单.json')
    for name,h in protected.items():assert digest(WORKSPACE/name)==h,name
    plan=dict(version='v27',configs=CONFIGS,rounds=ROUNDS,base_params=PARAMS,controls=CONTROLS,
        input='Unchanged v21 causal current440 features; frozen net fusion includes full60s GRU history.',
        target='Unchanged 8s three-class label; future labels never enter features or entry gates.',
        folds=FOLDS,training='Same v21 per-session 1s anchors, day-balanced weights, confirmed label plus10s purge.',
        search='42 depth/rate paths x6 tree counts =252 configurations, each evaluated on June17/18. All paths train1000 trees; no final-period early stop.',
        selection='Primary mean June17/18 accuracy; tie mean LogLoss, fewer trees, name. Secondary minimum mean LogLoss; tie accuracy,fewer trees,name. No final-period parameter changes.',
        final='Selected accuracy and LogLoss winners only, plus reused original250 and v26 depth6 500/1000 controls. Common50083 measurable points.',
        trading='Frozen rule-fusion positive net, preferred-side direction p>.5, optional past OR predicted amplitude >=spread+2slippage+2.8fee+1buffer; horizon60,TPnet2,SLnet10; no new exit tuning.',
        economic_selection='No strategy retuning; June18 direction branch>=3 trades and net>0 describes early eligibility only; model tuning already used June18, not independent strategy validation.',
        stress=['latency500','extra_tick','extra_fee40'],fees=asdict(FEES),execution=asdict(EX),
        resources=dict(workers=3,threads_per_worker=6,cpu_count=20,gpu='frozen GRU reused; CPU CatBoost preserves rsm'),
        inputs=old['inputs'],protected=protected,code=code,independent_unseen=False,production_policy='cash')
    dump(p,plan)
    return plan


def rank_early(records):
    assert set(records.phase)==set(EARLY)
    assert not records.duplicated(['config','rounds','phase']).any()
    counts=records.groupby(['config','rounds']).phase.nunique()
    assert len(counts)==len(CONFIGS)*len(ROUNDS) and counts.eq(2).all()
    return records.groupby(['config','rounds'],as_index=False).agg(mean_accuracy=('accuracy','mean'),
        mean_logloss=('logloss','mean'),mean_balanced_accuracy=('balanced_accuracy','mean'),
        min_day_accuracy=('accuracy','min'))


def forecast(mid,phase):
    path=OUT/'predictions'/f'{mid}_{phase}.parquet'
    if path.exists():
        f=pd.read_parquet(path)
    else:
        assert mid in CONTROLS
        f=pd.read_parquet(V26/'predictions'/f'{mid}_{phase}.parquet')
    amplitude=pd.read_parquet(V21/'predictions'/f'range_{phase}.parquet').set_index('ts_ns').loc[f.ts_ns]
    f=f.copy()
    f['predicted_range8']=amplitude.predicted_range8.to_numpy()
    return f
