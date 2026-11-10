"""438-factor history experiments with a single eight-second target."""
from pathlib import Path
import sys
import time
import json
from dataclasses import asdict

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'research_v32'))
from common32 import (WORKSPACE,np,pd,joblib,read,dump,digest,csv,COST,EX,TICK,TICK_VALUE,
    DATES,META,SIDES,OLD,FOLDS,PHASES,book_arrays,day_weights,scenarios,statistics,simulate,resolve)
from common30 import FEATURES,cost_factors,group

SOURCE=Path(__file__).parent
OUT=WORKSPACE/'04_实验结果/v33_438因子多窗口八秒目标'
DOC=WORKSPACE/'02_研究文档/v33'
LOG=WORKSPACE/'06_运行日志/v33'
SEED=20260921
CAPACITY={0:1,30:64,60:128,120:256}
CONFIGS=[dict(id='cat438_current',kind='cat',seconds=0),dict(id='lgb438_current',kind='lgb',seconds=0)]
CONFIGS += [dict(id=f'gru438_{s}s',kind='gru',seconds=s) for s in CAPACITY]
CONFIGS += [dict(id='tcn438_60s',kind='tcn',seconds=60),dict(id='lstm438_60s',kind='lstm',seconds=60)]
OUTPUTS=['p_down','p_flat','p_up','return_long_bps','return_short_bps']
NET=['return_long_bps','return_short_bps']


def folders():
    for p in [OUT,DOC,LOG,*[OUT/n for n in ['models','predictions','checkpoints','trades']]]:
        p.mkdir(parents=True,exist_ok=True)


def policy():
    return dict(horizon=8,take=None,stop=float('inf'),arm=None,back=None,reverse=False,confirm=0.)


def freeze():
    folders()
    inputs=[ROOT/'output_v15/metadata.parquet',ROOT/'output_v15/factors.npy',ROOT/OLD['books_path'],
        ROOT/'research_v30/common30.py',ROOT/'research_v32/labels32.py',
        ROOT/'research_v29/execution29.py',ROOT/'research_v29/common29.py']
    plan=dict(version='v33',feature_count=438,costs=asdict(COST),execution=asdict(EX),
        windows_seconds=list(CAPACITY),capacity=CAPACITY,configs=CONFIGS,folds=FOLDS,seed=SEED,
        feature_engineering='Reuse causal438-factor definitions; recompute36 cost factors on every historical snapshot. Never substitute32 raw fields or window aggregates for full factor snapshots. Age,gap,presence are sequence metadata.',
        inputs='Shared domain with complete120s history and exact current eligible quote. Windows0/30/60/120s include every factor snapshot; no downsampling, missing row skipping, or cross-block padding with future values.',
        target='Always8s: midpoint up>=1 tick/down<=-1/flat otherwise; executable long/short fixed8s order net divided by CURRENT mid*1000 notional. Returns stored decimal and basis points. No margin leverage or future fill-price denominator.',
        labels='100ms entry/exit latency,2s entry timeout,spread<=3; net=bid/ask quote P&L-120CNY. Cancellation0,unresolved/gapped/late labels excluded for fitting/scoring only. Strategy signals never inspect future label validity.',
        training='Same first eligible decision per session/2s chosen BEFORE label filtering. Train-only day balancing and scaling. Actual label end+10s before next fold. Seven dates already researched.',
        neural='438+age/gap/presence ->32 shared projection ->32 hidden GRU; current/30/60/120 paired;60s TCN six dilations1..32 and60s LSTM as architecture controls. Five outputs:3 logits plus2 net returns. MSE on return/5bps +0.25 cross-entropy. AdamW lr0.0006 weight_decay0.03; clip2;8 epochs maximum,patience2.',
        epoch_selection='Only last20% of each training fold for internal temporal validation; purge120s and actual label end+10s. Select epoch then refit on all training anchors. No final dates used.',
        trees='Current438 CatBoost300 trees/depth4 and LightGBM220 trees/depth4,num_leaves15,min_child150. Separate direction and return models.',
        strategy_grid='Each of8 models: direction p>.5/.6, expected net>0/50/100CNY, joint with both.88 recipes. Fixed8s exit;one lot/position,2s cooldown,30 entries/day,2000CNY stop NEW orders;no intra-trade stop/take.',
        selection='June17/18 only:>=10 trades,both days positive,no unresolved to pass. Best active diagnostic per model plus global by net-.25*max day MTMdd;cash if no pass. Freeze before final model training. No tuning on June22/23/24.',
        independent_unseen=False,
        code={n:digest(SOURCE/n) for n in ['common33.py','prepare33.py','sequence33.py','metrics33.py',
            'trees33.py','neural33.py','evaluate33.py']},
        source_inputs={str(p.resolve().relative_to(WORKSPACE)):digest(p) for p in inputs})
    plan=json.loads(json.dumps(plan,ensure_ascii=False))
    p=OUT/'plan.json'
    if p.exists():assert read(p)==plan,'Frozen plan or sources changed'
    else:dump(p,plan)
    return plan


def load():
    return (pd.read_parquet(OUT/'metadata.parquet'),pd.read_parquet(OUT/'labels.parquet'),
        pd.read_parquet(OUT/'full_metadata.parquet'),np.load(OUT/'full_factors.npy',mmap_mode='r'))


def split(meta,labels,phase):
    past,future=FOLDS[phase]
    test=np.flatnonzero(meta.trade_date.isin(future))
    boundary=int(meta.ts_ns.iloc[test].min())
    candidates=meta.loc[meta.trade_date.isin(past),['session_id','ts_ns']].copy()
    candidates['bucket']=candidates.ts_ns//2_000_000_000
    anchors=candidates.drop_duplicates(['session_id','bucket']).index.to_numpy()
    valid=(labels.direction_valid_8&labels.net_valid_8&(labels.last_ns_8+10_000_000_000<boundary)).to_numpy()
    train=anchors[valid[anchors]]
    assert len(train)>100 and len(test)>100
    return train,test,boundary


def inner_split(meta,labels,train):
    cut=int(len(train)*.8);inner,valid=train[:cut],train[cut:]
    boundary=int(meta.ts_ns.iloc[valid[0]])
    keep=(meta.ts_ns.iloc[inner].to_numpy()+120_000_000_000<boundary)
    keep&=labels.last_ns_8.iloc[inner].to_numpy()+10_000_000_000<boundary
    return inner[keep],valid


def constants(meta,labels,train):
    w=day_weights(meta.iloc[train]);y=labels.direction_8.iloc[train].to_numpy(int)
    p=np.bincount(y,weights=w,minlength=3);p/=p.sum()
    mean=np.average(labels[NET].iloc[train],axis=0,weights=w)
    return p,mean


def save(config,phase,bundle,pred,records,started,**extra):
    stem=f"{config['id']}_{phase}"
    mp=OUT/'models'/f'{stem}.joblib';pp=OUT/'predictions'/f'{stem}.parquet'
    sp=OUT/'checkpoints'/f'{stem}_scores.csv'
    joblib.dump(bundle,mp);pred.to_parquet(pp,index=False);csv(sp,records)
    cp=dict(model=config['id'],phase=phase,kind=config['kind'],history_seconds=config['seconds'],
        train_rows=len(bundle['train_rows']),test_rows=len(pred),feature_count=438,
        labels_last_ns=bundle['labels_last_ns'],boundary=bundle['boundary'],
        elapsed_seconds=time.monotonic()-started,**extra,
        files={str(p.relative_to(OUT)):digest(p) for p in [mp,pp,sp]})
    dump(OUT/'checkpoints'/f'{stem}.json',cp)
    print('COMPLETE',stem,round(cp['elapsed_seconds'],1),flush=True)


def cached(config,phase):
    p=OUT/'checkpoints'/f"{config['id']}_{phase}.json"
    if not p.exists():return False
    for n,h in read(p)['files'].items():assert digest(OUT/n)==h
    return True
