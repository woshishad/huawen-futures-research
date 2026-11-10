"""Rolling directional predictions for exits, with unchanged entry signals."""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'research_v27'))
from common27 import (WORKSPACE,DATES,META,SIDES,FEES,EX,TICK,TICK_VALUE,OLD,np,pd,joblib,
    read,dump,digest,csv,eligible,statistics,forecast,EARLY,CONTROLS,V26,V21,V20)
from dataclasses import asdict
from market import book_arrays

SOURCE=Path(__file__).parent
OUT=WORKSPACE/'04_实验结果/v28_持仓滚动方向退出'
DOC=WORKSPACE/'02_研究文档/v28'
LOG=WORKSPACE/'06_运行日志/v28'
V27=WORKSPACE/'04_实验结果/v27_CatBoost精调与面试报告'
POLICIES={
    'fixed60':dict(horizon=60,take=2.,stop=10.,arm=None,back=None,reverse=False,confirm=0.),
    'reverse60':dict(horizon=60,take=2.,stop=10.,arm=None,back=None,reverse=True,confirm=0.),
    'fixed120':dict(horizon=120,take=2.,stop=10.,arm=None,back=None,reverse=False,confirm=0.),
    'confirm120':dict(horizon=120,take=2.,stop=10.,arm=None,back=None,reverse=True,confirm=2.),
    'trail120':dict(horizon=120,take=None,stop=10.,arm=2.,back=2.,reverse=False,confirm=0.),
    'follow120':dict(horizon=120,take=None,stop=10.,arm=2.,back=2.,reverse=True,confirm=2.),
}
PAIRS=[('fixed60','reverse60'),('fixed120','confirm120'),('trail120','follow120')]


def models():
    selection=read(V27/'model_selection.json')
    return sorted({'base_n250'}|{r['id'] for r in selection['roles'].values()})


def freeze():
    for p in (OUT,DOC,LOG,OUT/'trades',OUT/'paired',OUT/'observations'):
        p.mkdir(parents=True,exist_ok=True)
    code={n:digest(SOURCE/n) for n in ('common28.py','execution28.py','run28.py')}
    path=OUT/'plan.json'
    if path.exists():
        p=read(path)
        if p['code']!=code:
            amendment=read(OUT/'implementation_correction.json')
            assert amendment['code_before']==p['code'] and amendment['code_after']==code
            assert amendment['policy_changed'] is False
        return p
    old=read(V27/'plan.json');protected=old['protected'].copy()
    for p in V27.rglob('*'):
        if p.is_file() and p.suffix in {'.csv','.json','.joblib','.parquet'}:
            protected[str(p.relative_to(WORKSPACE))]=digest(p)
    inputs=[V27/'model_selection.json',V27/'frozen_selection.json']
    inputs += [V27/'signals'/f'{mid}_direction_{phase}.parquet' for mid in models() for phase in [EARLY[-1],'final']]
    inputs += [V27/'predictions'/f'{mid}_{phase}.parquet' if mid not in CONTROLS else V26/'predictions'/f'{mid}_{phase}.parquet'
               for mid in models() for phase in [EARLY[-1],'final']]
    inputs += [ROOT/OLD['books_path']]
    p=dict(version='v28',models=models(),policies=POLICIES,pairs=PAIRS,
        entry='Reuse exact v27 positive-net rule fusion + same-direction p>.5 signals. Keep one contract, single position,2s cooldown and existing daily controls.',
        exits='At each NEW prediction timestamp after entry, opposite-side direction probability>.5 triggers exit;0s or2s confirmation per frozen policy. Reset confirmation on a false condition or prediction gap>1s. Quote age<=1s; no future labels or predictions.',
        risk='Price stop remains net-10 ticks; fixed TPnet2 or trailing arm2/back2. Price stop/take wins same-timestamp ties. Max60/120s and session close truncation.',
        holding_value='Use direction probability to update exits, not repeated subtraction of sunk opening fee. Current model is an8s direction model, not a trained continuation-value model.',
        pairing='For each same entry, compare policy pairs separately; isolated trades may overlap and are diagnostic only. Also run full strategy to account for occupied time and re-entry.',
        selection='June18 only, best net-.25*MTMdrawdown among>=3 fills and resolved. Freeze candidate for each model; positive net required for descriptive early pass. No final selection.',
        tests='Synthetic long/short reversals, confirmation reset, quote latency, future-prefix invariance, price-only equivalence. Independent scalar strategy replay.',
        execution=asdict(EX),fees=asdict(FEES),code=code,inputs={str(p.resolve().relative_to(WORKSPACE)):digest(p) for p in inputs},
        protected=protected,independent_unseen=False,production_policy='cash')
    dump(path,p);return p
