"""Frozen ten-lot, hedged experiments on the v34 prediction streams."""
from pathlib import Path
import sys
import json
from dataclasses import asdict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'research_v34'))
from common34 import (WORKSPACE, np, pd, joblib, read, dump, digest, csv,
                      COST, EX, PHASES, OLD, prediction_path, CONFIG_BY_ID)
from common29 import book_arrays, TICK, TICK_VALUE

SOURCE = Path(__file__).parent
OUT = WORKSPACE / '04_实验结果/v36_十手双向逐点加仓'
DOC = WORKSPACE / '02_研究文档/v36'
LOG = WORKSPACE / '06_运行日志/v36'
V34 = WORKSPACE / '04_实验结果/v34_低学习率增轮调参'
POLICIES = {}


def add(name, horizon, take=200., stop=1000., arm=None, back=None,
        scope='none', confirm=0.):
    POLICIES[name] = dict(horizon=horizon, take=take, stop=stop, arm=arm,
                          back=back, scope=scope, confirm=confirm)


add('fixed8', 8, take=None, stop=None)
add('fixed60', 60)
add('fixed120', 120)
add('trail120', 120, take=None, arm=200., back=200.)
for scope in ['all', 'latest']:
    add(f'reverse60_{scope}', 60, scope=scope)
    add(f'reverse120_{scope}', 120, scope=scope)
    add(f'confirm120_{scope}', 120, scope=scope, confirm=2.)
    add(f'follow120_{scope}', 120, take=None, arm=200., back=200., scope=scope, confirm=2.)


def folders():
    for p in [OUT, DOC, LOG, OUT / 'runs', OUT / 'curves']:
        p.mkdir(parents=True, exist_ok=True)


def models():
    return read(V34 / 'model_selection.json')['models']


def recipes():
    return [dict(id=f'{m}_p{p:g}_{name}', model=m, probability=p, policy=name,
                 history_seconds=CONFIG_BY_ID[m]['seconds'])
            for m in models() for p in [.5, .6] for name in POLICIES]


def freeze():
    folders()
    inputs = [V34 / 'model_selection.json', ROOT / OLD['books_path']]
    inputs += [prediction_path(m, phase) for m in models() for phase in PHASES]
    value = dict(version='v36', models=models(), policies=POLICIES,
        entry_probability=[.5, .6], max_gross_lots=10, hedged=True,
        costs=asdict(COST), latency_seconds=EX.latency, entry_timeout_seconds=EX.entry_timeout,
        max_entry_spread_ticks=EX.max_spread, cooldown_seconds=0,
        daily_entry_limit=None, daily_loss_stop=None, margin_model=None,
        entry='One new one-lot order per qualified prediction timestamp, including while holding. Live lots plus pending entries <=10; pending exits release capacity only on fill.',
        exit='Per-lot TP/SL and trailing net liquidation PnL include one roundtrip cost. Opposite probability>.5; all or latest eligible lot per new prediction. Flat keeps holding; no forced minimum8s. Confirmation resets on false/gap>1s/stale quote.',
        timing='Maximum horizon starts at original decision, clipped at session close-2s. Deadlines then quote fills (exits before entries), price risk then prediction decisions. New orders fill on first subsequent quote >=decision+100ms.',
        liquidity='Share displayed bid/ask volume per snapshot across all account fills, exits first by trigger/order id. Entry unfilled at first eligible quote cancels; residual close orders wait for subsequent snapshots. No deeper-level fills or margin returns assumed.',
        selection='June17/18 only, >=10 closed lots, each day net>0, no unresolved; rank gate then net-.25*max_day_MTMdd then id. Freeze before final replay. Per-model and global diagnostics; no eligibility means cash.',
        comparison='All models x both thresholds x12 policies replayed on all phases for matched comparisons. Final results cannot change the frozen choice. Selected recipes also replay capacity1 with identical no-cooldown/no-daily-limit rules.',
        independent_unseen=False,
        inputs={str(p.resolve().relative_to(WORKSPACE)): digest(p) for p in inputs},
        code={n: digest(SOURCE / n) for n in ['common36.py', 'execution36.py', 'run36.py', 'test36.py']})
    p = OUT / 'plan.json'
    if p.exists():
        assert read(p) == value, 'Frozen v36 plan or inputs changed'
    else:
        dump(p, value)
    return value
