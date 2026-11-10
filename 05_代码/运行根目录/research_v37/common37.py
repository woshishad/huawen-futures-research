"""Economic entry models and balanced exits, selected before later-date replay."""
from pathlib import Path
import sys
from dataclasses import asdict
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'research_v36'))
from common36 import WORKSPACE, np, pd, joblib, read, dump, digest, csv, COST, EX, TICK_VALUE, TICK, book_arrays, OLD
from common34 import DATES, FOLDS, PHASES, FEATURES, day_weights, prediction_path
import common33 as v33

SOURCE = Path(__file__).parent
OUT = WORKSPACE / '04_实验结果/v37_经济目标与盈亏结构优化'
DOC = WORKSPACE / '02_研究文档/v37'
LOG = WORKSPACE / '06_运行日志/v37'
NS = 1_000_000_000
SEED = 20260922
CLOSE_BUFFER = 10
ENTRY_REMAINING = 30
POLICIES = {
    'balanced60': dict(horizon=60, take=400., stop=400., arm=None, back=None, scope='none', confirm=2.),
    'trend120': dict(horizon=120, take=800., stop=500., arm=None, back=None, scope='none', confirm=2.),
    'trail120': dict(horizon=120, take=None, stop=600., arm=400., back=300., scope='none', confirm=2.),
}
TARGETS = [f'{p}_{side}' for p in POLICIES for side in ['long', 'short']]
CONFIGS = {
    'full438': dict(depth=4, iterations=600, learning_rate=.025, l2_leaf_reg=80),
    'top64': dict(depth=3, iterations=800, learning_rate=.02, l2_leaf_reg=80),
}


def folders():
    for p in [OUT, DOC, LOG, *[OUT / n for n in ['models', 'predictions', 'checkpoints', 'runs', 'curves']]]:
        p.mkdir(parents=True, exist_ok=True)


def recipes():
    learned = [dict(id=f'{model}_{policy}_{mode}_e{margin}_p{p:g}_{scope}', model=model,
                 policy=policy, mode=mode, margin=margin, probability=p, scope=scope)
            for model in CONFIGS for policy in POLICIES for mode in ['direct', 'payoff']
            for margin in [0, 100] for p in [.4, .5] for scope in ['none', 'all', 'latest']]
    controls = [dict(id=f'direction_only_{policy}_p{p:g}_{scope}', model='direction_only',
                    policy=policy, mode='direction', margin=0, probability=p, scope=scope)
                for policy in POLICIES for p in [.4, .5] for scope in ['none', 'all', 'latest']]
    return learned+controls


def freeze():
    folders()
    inputs = [v33.OUT / n for n in ['metadata.parquet', 'full_factors.npy', 'prepared.json']]
    inputs += [ROOT / OLD['books_path']]
    inputs += [prediction_path('cat438_current', p) for p in PHASES]
    files = ['common37.py', 'features37.py', 'labels37.py', 'train37.py', 'execution37.py', 'evaluate37.py']
    value = dict(version='v37', date='2026-09-22', seed=SEED, costs=asdict(COST),
        configs=CONFIGS, policies=POLICIES, recipes=recipes(), folds=FOLDS,
        max_gross_lots=10, hedged=True, close_buffer_seconds=CLOSE_BUFFER,
        minimum_remaining_entry_seconds=ENTRY_REMAINING,
        features='Reuse verified438 current causal factors with36 new-cost updates, including existing past60/120s information; select64 by full-model FIT-only importance. No new full-sequence neural training.',
        label='New long/short realized net for three predeclared price exits,120CNY roundtrip plus bid/ask spread; one-lot delayed fills and displayed side depth. Labels only at causal first2s anchors; cancellations0,unresolved/gap>2s/lateclose invalid for fitting only.',
        targets='Keep frozen8s direction and8s net predictors; add60/120s policy-net and profit classifier. Economic targets do not relabel8s direction. Reverse override is a separately evaluated risk rule, not the trained price-exit target.',
        fitting='Last25percent of historical anchors are temporal calibration; fit rows purged120s and actual label completion+10s before calibration. No full-data refit after calibration. CatBoost separate6-output MultiRMSE and MultiLogloss; day weights. Return in100CNY units.',
        calibration='Classifier probabilities Platt calibrated on historical calibration only. Payoff EV = calibrated probability*fit conditional mean gain - (1-p)*fit conditional mean loss. Direct regression receives calibration mean-residual correction. Both raw and calibrated estimates must exceed margin.',
        entry='Eight-second Cat438 winning direction with p>.4/.5 AND matching economic EV raw and calibrated>0/100CNY. Each qualified prediction may open1; no cooldown,daily cap,daily stop or margin simulation. Economic gates never overwrite reverse probabilities.',
        exits='Per-lot price exits, optionally opposite8s probability>.5 sustained2s (all/latest). Maximum duration from decision. Force-close10s before scheduled session end; no entries last30s. Shared snapshot depth,100ms latency,2s entry timeout.',
        selection='17/18 only; total>=10closed lots,both days positive,zero unresolved; rank gate then net-.25*maxday MTMdd,id. Diagnostic per model/mode and global; no pass means cash. Final selected controls cap1 and three cost/latency stresses. All final grid descriptive, never reselect.',
        independent_unseen=False, guarantee_of_profit=False,
        inputs={str(p.resolve().relative_to(WORKSPACE)): digest(p) for p in inputs},
        code={name: digest(SOURCE / name) for name in files})
    value = __import__('json').loads(__import__('json').dumps(value))
    path = OUT / 'plan.json'
    if path.exists():
        assert read(path) == value, 'Frozen v37 inputs or executable plan changed'
    else:
        dump(path, value)
    return value


def load():
    return pd.read_parquet(OUT / 'metadata.parquet'), np.load(OUT / 'factors.npy', mmap_mode='r'), pd.read_parquet(OUT / 'labels.parquet')


def direction(phase):
    return pd.read_parquet(prediction_path('cat438_current', phase))


def model_policy(recipe):
    return dict(POLICIES[recipe['policy']], scope=recipe['scope'])
