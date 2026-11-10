"""Long recurrent histories with explicit, executable policy-value targets."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'research_v24'))
from common24 import (WORKSPACE, DATES, META, SIDES, FEES, EX, TICK, TICK_VALUE,
    OLD, np, pd, joblib, read, dump, digest, csv, eligible, statistics, book_arrays,
    context, FEATURES, day_weights, fit_scaler, normalized, tensor_batch, FOLDS, EXIT_FACTORS)
from execution20 import resolve, simulate
from dataclasses import asdict

SOURCE=Path(__file__).parent
OUT=WORKSPACE/'04_实验结果/v25_长历史LSTM净收益'
DOC=WORKSPACE/'02_研究文档/v25'
LOG=WORKSPACE/'06_运行日志/v25'
PRIOR=WORKSPACE/'04_实验结果/v24_完整序列与因子离场'
CAPACITY={120:256,300:640}
MODELS={'gru120':('gru',120),'lstm120':('lstm',120),'lstm300':('lstm',300)}
TARGETS=[f'{side}{h}' for h in (60,120) for side in SIDES]
POLICIES={h:dict(horizon=h,take=4.,stop=10.,arm=2.,back=2.) for h in (60,120)}
NEURAL=dict(projection=48,hidden=48,batch=256,epochs=16,patience=3,learning_rate=.0006,weight_decay=.03,anchor_seconds=2)
SEED=20260918

def folders():
    for p in (OUT,DOC,LOG,OUT/'models',OUT/'predictions',OUT/'trades',OUT/'samples'):
        p.mkdir(parents=True,exist_ok=True)

def indices(b,seconds):
    earliest=np.maximum(b.times-seconds*10**9,b.data.factor_start_ns.to_numpy(np.int64))
    begin=np.searchsorted(b.times,earliest);counts=np.arange(len(b.times))-begin+1
    ready=(b.times-b.data.factor_start_ns.to_numpy(np.int64)>=seconds*10**9)&(counts<=CAPACITY[seconds])
    return begin,counts,ready

def domain(b):return indices(b,120)[2]&indices(b,300)[2]

def sequence(b,rows,seconds):
    rows=np.asarray(rows,np.int64);begin,counts,ready=indices(b,seconds);assert ready[rows].all()
    ix=begin[rows,None]+np.arange(CAPACITY[seconds])[None,:];present=ix<=rows[:,None];safe=np.minimum(ix,rows[:,None])
    age=((b.times[rows,None]-b.times[safe])/1e9).astype(np.float32)
    gap=b.data.gap_seconds.to_numpy(np.float32)[safe]
    extra=np.stack([age/300.,gap/5.,present.astype(np.float32)],axis=-1);extra[~present]=0
    return safe,extra,counts[rows]

def freeze():
    folders();path=OUT/'plan.json'
    code={p.name:digest(p) for p in [SOURCE/n for n in ('common25.py','prepare25.py','model25.py','run25.py')]}
    if path.exists():
        p=read(path);assert p['code']==code;return p
    protected=read(PRIOR/'plan.json')['protected'];manifest=PRIOR/'本轮最终清单.json'
    protected.update(read(manifest));protected[str(manifest.relative_to(WORKSPACE))]=digest(manifest)
    for name,h in protected.items():assert digest(WORKSPACE/name)==h,name
    p=dict(version='v25',models=MODELS,capacities=CAPACITY,neural=NEURAL,features=FEATURES,
        input='All438 features of EVERY observed snapshot in trailing120/300 seconds plus age/300,gap/5,present. Common complete300s domain; no history downsampling.',
        architecture='shared441->48 LayerNorm GELU; single-layer GRU/LSTM48; last state + means of recurrent states in age bins0-8,8-60,60-120,120-300;240->48; heads direction3/net4/profit4',
        objective='MSE(net_ticks/10) + .25*unweighted_BCE(policy_net>0) + .25*CE(direction8); means and class priors initialized from each training subset only',
        labels='Direction8 retained; four realized net labels long/short x60/120s price-only policies. Exclude missing/unfilled or quote gaps>5s from target fitting/metrics only. No oracle best-path labels.',
        policies=POLICIES,folds=FOLDS,inner='chronological last20% validation, 300s purge plus all actual label exits before validation boundary; refit historical data at selected epoch',
        epoch_and_model_selection='validation MSE/constant_MSE + .25*BCE/constant_BCE + .25*CE/prior_CE; model choice on June17 OOF metric only; minimum across3 models',
        entry='Require eligible current quote, three-class winner up/down, own probability>.4, predicted matching-horizon net>0/.5/1 tick AND profit probability>0/.25. Net threshold is already AFTER costs.',
        tuning='June18 only:3 net thresholds x2 profit gates x2 horizons x2 cooldowns(2/15s)=24 combinations for preselected model. >=3 trades, positive net and no unresolved required for acceptance; otherwise cash.',
        diagnostics='All models compared at frozen settings and direction-only control; q99 historic predicted-value ranking exploratory control. Factor exit sensitivity uses v24 engine and is NOT the policy used for training net targets.',
        fees=asdict(FEES),execution=asdict(EX),resources=dict(gpu='RTX5060Ti',cpu_threads=4,label_workers=3),
        independent_unseen=False,production_policy='cash',protected=protected,code=code)
    dump(path,p);return p
