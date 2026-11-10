"""Dynamic holding exits for the frozen v34 eight-second direction models."""
from pathlib import Path
import sys
import json
import hashlib
from dataclasses import asdict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'research_v34'))
from common34 import (WORKSPACE, np, pd, joblib, read, dump, digest, csv, COST, EX,
    TICK_VALUE, DATES, META, SIDES, OLD, FOLDS, PHASES,
    scenarios, statistics, prediction_path, CONFIG_BY_ID)
sys.path.insert(0, str(ROOT / 'research_v29'))
from common29 import book_arrays
from execution29 import resolve as execution_resolve, simulate as execution_simulate

SOURCE = Path(__file__).parent
OUT = WORKSPACE / '04_实验结果/v35_动态持仓退出新成本'
DOC = WORKSPACE / '02_研究文档/v35'
LOG = WORKSPACE / '06_运行日志/v35'
SEED = 20260921

# fixed8 is a control. The other policies leave the position open until a
# causal price/model exit or the stated maximum holding time.
POLICIES = {
    'fixed8': dict(horizon=8, take=None, stop=float('inf'), arm=None, back=None,
                   reverse=False, confirm=0.),
    'fixed60': dict(horizon=60, take=2., stop=10., arm=None, back=None,
                    reverse=False, confirm=0.),
    'reverse60': dict(horizon=60, take=2., stop=10., arm=None, back=None,
                      reverse=True, confirm=0.),
    'fixed120': dict(horizon=120, take=2., stop=10., arm=None, back=None,
                     reverse=False, confirm=0.),
    'confirm120': dict(horizon=120, take=2., stop=10., arm=None, back=None,
                       reverse=True, confirm=2.),
    'trail120': dict(horizon=120, take=None, stop=10., arm=2., back=2.,
                     reverse=False, confirm=0.),
    'follow120': dict(horizon=120, take=None, stop=10., arm=2., back=2.,
                      reverse=True, confirm=2.),
}

POLICY_ORDER = list(POLICIES)


def folders():
    for p in [OUT, DOC, LOG, OUT / 'trades', OUT / 'paired', OUT / 'audit']:
        p.mkdir(parents=True, exist_ok=True)


def model_ids():
    return list(read(WORKSPACE / '04_实验结果/v34_低学习率增轮调参/model_selection.json')['models'])


def recipes():
    result = []
    for model in model_ids():
        for threshold in (.5, .6):
            for policy_name in POLICY_ORDER:
                result.append(dict(
                    id=f'{model}_direction_p{threshold:g}_{policy_name}',
                    model=model, threshold=threshold, policy=policy_name,
                    history_seconds=CONFIG_BY_ID[model]['seconds']))
    return result


def signal_frame(pred, threshold):
    """Use only current probabilities for entry; the same stream is reused for exits."""
    s = pred[META].copy()
    p = pred[['p_down', 'p_flat', 'p_up']].to_numpy(dtype=float)
    winner = p.argmax(axis=1)
    s['pred_long'] = np.where((winner == 2) & (p[:, 2] > threshold),
                              p[:, 2] - threshold, -1.)
    s['pred_short'] = np.where((winner == 0) & (p[:, 0] > threshold),
                               p[:, 0] - threshold, -1.)
    return s


def observation_frame(pred):
    obs = pred[META + ['p_down', 'p_flat', 'p_up']].copy()
    p = obs[['p_down', 'p_flat', 'p_up']].to_numpy(dtype=float)
    p = p / p.sum(axis=1, keepdims=True)
    obs[['p_down', 'p_flat', 'p_up']] = p
    return obs


def plan():
    folders()
    p = OUT / 'plan.json'
    code_files = ['common35.py', 'run35.py', 'report35.py', 'audit35.py', 'test35.py']
    policy_manifest = {
        name: {k: (None if isinstance(v, float) and not np.isfinite(v) else v)
               for k, v in spec.items()}
        for name, spec in POLICIES.items()}
    value = dict(
        version='v35', created='2026-09-21', seed=SEED,
        costs=asdict(COST), execution=asdict(EX), policies=policy_manifest,
        models=model_ids(), folds=FOLDS,
        entry='Frozen v34 438-factor direction probabilities; p>.5 and p>.6 controls. No future label or future prediction enters entry.',
        holding='At every new causal prediction after entry, an opposite probability over .5 can close immediately or after 2 seconds confirmation. Price take-profit/stop-loss and a 60/120 second maximum remain active.',
        accounting='Native bid/ask prices plus 20 CNY opening fee, 0 CNY closing fee, 0.5 tick cash slippage on each execution. Opening cost is paid once; it is not charged again when comparing continuation to immediate exit.',
        execution_rules='100ms latency, 2s entry timeout, spread<=3 ticks, one contract, 2s cooldown, 30 entries/day, daily -2000 CNY stop for new orders. A live position may still exceed that loss.',
        selection='Only June17/18 chooses model, entry threshold and exit policy. Pass requires >=10 fills, both days positive, and no unresolved position; rank is net-.25*maximum daily MTM drawdown. If no pass, production decision remains cash.',
        final='Selected early recipes are replayed on June22-24. Fixed8 is retained as a same-entry control; full strategy results include changed occupancy and re-entry.',
        independent_unseen=False,
        source_hashes={n: digest(SOURCE / n) for n in code_files},
        v34_plan=digest(WORKSPACE / '04_实验结果/v34_低学习率增轮调参/plan.json'),
        v34_model_selection=digest(WORKSPACE / '04_实验结果/v34_低学习率增轮调参/model_selection.json'))
    value = json.loads(json.dumps(value, ensure_ascii=False))
    if p.exists():
        existing = read(p)
        if existing != value:
            # The first replay froze the plan before the pairing bug fix. Keep
            # the experimental choices immutable and record the implementation
            # correction separately so a rerun can still be audited.
            correction = OUT / 'implementation_correction.json'
            if not correction.exists():
                dump(correction, dict(code_before=existing.get('source_hashes', {}),
                                      code_after=value['source_hashes'],
                                      policy_changed=False,
                                      reason='Restore ts_ns on paired-entry Series before causal replay.'))
        return existing
    dump(p, value)
    return value


def choose(early):
    rank = early.groupby(['id', 'model', 'threshold', 'policy'], as_index=False).agg(
        net_cny=('net_cny', 'sum'), trades=('trades', 'sum'),
        min_day_net=('net_cny', 'min'), max_day_drawdown=('mtm_drawdown', 'max'),
        unresolved=('unresolved_positions', 'sum'))
    rank['gate_pass'] = ((rank.trades >= 10) & (rank.min_day_net > 0) &
                         (rank.unresolved == 0))
    rank['utility'] = rank.net_cny - .25 * rank.max_day_drawdown

    def best(frame):
        active = frame[(frame.trades >= 10) & (frame.unresolved == 0)]
        if not len(active):
            active = frame[frame.unresolved == 0]
        return active.sort_values(['gate_pass', 'utility', 'id'],
                                  ascending=[False, False, True]).iloc[0].to_dict()

    choices = [best(g) for _, g in rank.groupby('model', sort=True)]
    global_choice = best(rank)
    selection = dict(choices=choices, global_choice=global_choice,
                     ids=sorted({r['id'] for r in choices}),
                     decision='candidate_for_new_dates' if global_choice['gate_pass'] else 'cash',
                     independent_unseen=False)
    path = OUT / 'selection.json'
    if path.exists():
        assert read(path) == selection, 'v35 selection changed'
    else:
        dump(path, selection)
    csv(OUT / 'early_ranking.csv', rank.sort_values(['gate_pass', 'utility'], ascending=False))
    dump(OUT / 'selection_hash.json', dict(selection_sha256=digest(path), plan_sha256=digest(OUT / 'plan.json')))
    return selection
