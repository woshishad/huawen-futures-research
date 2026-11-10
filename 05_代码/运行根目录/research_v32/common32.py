"""Frozen short-horizon experiments under the examiner's cost scenario."""
from pathlib import Path
import sys
import time
import json
from dataclasses import asdict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'research_v31'))
from common31 import (WORKSPACE, np, pd, joblib, read, dump, digest, csv, COST, EX,
    Costs, TICK, TICK_VALUE, DATES, META, SIDES, OLD, FOLDS, PHASES, book_arrays,
    day_weights, scenarios, statistics, simulate, resolve)

SOURCE = Path(__file__).parent
OUT = WORKSPACE/'04_实验结果/v32_新成本短周期重建'
DOC = WORKSPACE/'02_研究文档/v32'
LOG = WORKSPACE/'06_运行日志/v32'
HORIZONS = [5, 6, 7, 8, 9, 10]
WINDOWS = [1, 3, 5, 10, 30]
SEED = 20260921
SPECS = [dict(id='linear_cost', algorithm='linear', view='cost'),
         dict(id='lgb_snapshot', algorithm='lgb', view='snapshot'),
         dict(id='lgb_dynamic', algorithm='lgb', view='dynamic'),
         dict(id='lgb_cost', algorithm='lgb', view='cost'),
         dict(id='cat_cost', algorithm='cat', view='cost')]


def folders():
    for p in [OUT, DOC, LOG, *[OUT/n for n in ['models','predictions','checkpoints','trades']]]:
        p.mkdir(parents=True, exist_ok=True)


def policy(h):
    return dict(horizon=h, take=None, stop=float('inf'), arm=None, back=None,
                reverse=False, confirm=0.)


def freeze():
    folders()
    code = {n: digest(SOURCE/n) for n in ['common32.py','features32.py','labels32.py',
            'train32.py','evaluate32.py']}
    inputs = [ROOT/'output_v14/stream.parquet', ROOT/'output_v15/metadata.parquet',
              ROOT/OLD['books_path'], ROOT/'research_v29/execution29.py',
              ROOT/'research_v29/common29.py', ROOT/'research_v29/audit29.py']
    plan = dict(version='v32', horizons=HORIZONS, windows=WINDOWS, specs=SPECS,
        costs=asdict(COST), execution=asdict(EX), folds=FOLDS, seed=SEED,
        features='Rebuild from cleaned five-level raw snapshots; no prior model scores or future labels. Thirty-second warmup after invalid quotes, counter reset, session change or gaps over five seconds.',
        direction='Last midpoint at or before t+h minus current; up >=1 tick, down <=-1 tick, otherwise flat. Endpoint <=1s stale, confirmation <=2s late, no quote gap >2s.',
        net='Submit at t, first quote >=t+100ms within2s. Exit first quote >=t+h+100ms. Buy ask/sell bid. Subtract20+50+50 CNY. Cancelled entry=0. Unresolved/late/gapped paths invalid only for fitting/scoring, never gate live signals.',
        model_budget='Linear logistic/ridge; LightGBM snapshot/dynamic/cost,220 trees depth4; CatBoost cost300 trees depth4. Fixed seeds and budgets; no final-date tuning.',
        anchors='First currently eligible observation per session/2s, selected before reading labels. Actual label completion+10s purge before next fold. Day-balanced fitting, train-only scaling.',
        strategy='One lot/one position; fixed5-10s exits matched to target. No intra-trade take/stop; daily loss2000 stops NEW orders, not guaranteed loss cap;30 entries/day,2s cooldown.',
        grid='Direction p>.5/.6; net expectation>0/.5/1 tick; joint both with matching preferred side. Direction-only is a diagnostic, not a claim of profitability.',
        selection='Pool June17/18 only; >=10 trades and both days positive required for gate. Rank gate-passing candidates first, then net-.25*max daily MTM drawdown; if none pass, cash plus diagnostic candidate. Freeze per model/horizon and global before final fitting.',
        independent_unseen=False, code=code,
        inputs={str(p.resolve().relative_to(WORKSPACE)):digest(p) for p in inputs})
    path=OUT/'plan.json'
    plan=json.loads(json.dumps(plan,ensure_ascii=False))
    if path.exists():
        assert read(path)==plan, 'Plan or input changed after freezing'
    else:
        dump(path,plan)
    return plan


def load():
    return (pd.read_parquet(OUT/'metadata.parquet'),
            np.load(OUT/'features.npy',mmap_mode='r'),
            pd.read_parquet(OUT/'labels.parquet'))


def split(meta, labels, phase, h):
    past, future=FOLDS[phase]
    test=np.flatnonzero(meta.trade_date.isin(future))
    boundary=int(meta.ts_ns.iloc[test].min())
    candidates=meta.loc[meta.trade_date.isin(past),['session_id','ts_ns']].copy()
    candidates['bucket']=candidates.ts_ns//2_000_000_000
    anchors=candidates.drop_duplicates(['session_id','bucket']).index.to_numpy()
    valid=(labels[f'direction_valid_{h}'] & labels[f'net_valid_{h}'] &
           (labels[f'last_ns_{h}']+10_000_000_000<boundary))
    train=anchors[valid.iloc[anchors].to_numpy()]
    assert len(train) and len(test)
    return train,test,boundary
