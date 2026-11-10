"""Isolated, cost-consistent reruns of the historical experiment families."""
from pathlib import Path
import sys
import hashlib
import json
import time
import re

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'research_v30'))
from common30 import (WORKSPACE, DATES, META, SIDES, TICK, TICK_VALUE, OLD,
                      np, pd, joblib, read, dump, digest, csv, eligible,
                      statistics, COST, EX, Costs, scenarios, book_arrays,
                      FEATURES, cost_factors, day_weights, FOLDS)
from execution29 import resolve, simulate

OUT = WORKSPACE / '04_实验结果/v31_全实验新成本复查'
DOC = WORKSPACE / '02_研究文档/v31'
LOG = WORKSPACE / '06_运行日志/v31'
V30 = WORKSPACE / '04_实验结果/v30_ABCD新成本训练与持仓价值'
SEED = 20260921
PHASES = ['2026-06-17', '2026-06-18', 'final']


def folders():
    for p in [OUT, DOC, LOG, *[OUT / n for n in
              ['models', 'predictions', 'checkpoints', 'trades', 'signals', 'archive', 'matrices']]]:
        p.mkdir(parents=True, exist_ok=True)


def policy(h=8, kind='protected'):
    return dict(horizon=h, take=2. if kind in ['protected', 'reverse', 'factor'] else None,
                stop=10. if kind != 'fixed' else float('inf'),
                arm=2. if kind == 'trailing' else None,
                back=2. if kind == 'trailing' else None,
                reverse=kind == 'reverse', confirm=0.)


def identifier(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def configs():
    items = []
    def add(name, versions, kind='cat', count=438, target='policy8', **kw):
        items.append(dict(id=name, versions=versions, kind=kind, count=count,
                          target=target, stride=kw.pop('stride', 1), **kw))
    add('logistic16_direction', [1, 2], 'logistic', 16, 'direction')
    add('ridge61_fixed', [2], 'ridge', 61, 'fixed')
    add('hist61_direction', [2], 'hist', 61, 'direction')
    add('lgb61_fixed', [2], 'lgb', 61, 'fixed')
    for kind in ['cat', 'lgb', 'xgb', 'extra']:
        add(f'{kind}176_fixed', [3, 5], kind, 176, 'fixed')
    add('lgb176_selected64', [4], 'lgb', 176, 'fixed', select=64)
    add('cat190_fixed', [6], count=190, target='fixed')
    for count, version in [(262, 7), (304, 8), (400, 9)]:
        add(f'cat{count}_fixed', [version], count=count, target='fixed')
    add('lgb400_quantiles', [10], 'quantile', 400, 'fixed8')
    add('cat412_decomposed', [11], 'decomposed', 412)
    add('cat412_unique', [12], 'decomposed', 412, stride=8)
    add('cat438_decomposed', [13], 'decomposed')
    add('cat438_dense', [16], stride=1)
    add('cat438_sparse', [16], stride=8)
    for count in [438, 128, 64]:
        add(f'cat_policy_all_top{count}', [30], target='policy', select=count)
    add('cat_policy_no_book', [30], target='policy', exclude='book')
    add('cat_policy_no_flow', [30], target='policy', exclude='flow')
    add('cat_direction438', [21, 26, 27], target='direction')
    add('cat_amplitude438', [21], target='amplitude')
    add('lgb_excursion438', [22], 'excursion', target='excursion')
    return items


def feature_columns(config):
    if config['count'] == 16:
        from sc_models_v2 import BASIC_FEATURES
        names = BASIC_FEATURES
    else:
        names = FEATURES[:config['count']]
    if config.get('exclude'):
        from common30 import group
        names = [n for n in names if group(n) != config['exclude']]
    return [FEATURES.index(n) for n in names]


def load():
    return (pd.read_parquet(OUT / 'metadata.parquet'),
            np.load(OUT / 'factors.npy', mmap_mode='r'),
            pd.read_parquet(OUT / 'labels.parquet'))


def split(meta, labels, phase, stride=1, needed=None):
    days, future = FOLDS[phase]
    test = np.flatnonzero(meta.trade_date.isin(future))
    boundary = int(meta.ts_ns.iloc[test].min())
    good = meta.trade_date.isin(days) & (labels.last_ns < boundary)
    good &= meta.ts_ns + 10_000_000_000 < boundary
    if needed:
        good &= np.isfinite(labels[needed]).all(axis=1)
    anchors = meta.loc[good, ['session_id', 'ts_ns']].assign(
        bucket=lambda d: d.ts_ns // int(stride * 1e9))
    train = anchors.drop_duplicates(['session_id', 'bucket']).index.to_numpy()
    assert len(train) and len(test)
    return train, test, boundary


def freeze():
    folders()
    path = OUT / 'plan.json'
    if path.exists():
        return read(path)
    manifests = {}
    for folder in (WORKSPACE / '04_实验结果').iterdir():
        if folder == OUT or not folder.is_dir():
            continue
        for p in folder.glob('*清单.json'):
            manifests[str(p.relative_to(WORKSPACE))] = digest(p)
    p = dict(version='v31', created='2026-09-21', costs=dict(open_cny=20, close_cny=0,
             slippage_ticks_each_execution=.5, roundtrip_cash_cny=120), folds=FOLDS,
             configs=configs(), protected_manifests=manifests,
             scope='All v01-v30 experiment families, separately recorded archival replay and redesigned new-cost learning. Historical hyperparameter grids are catalogued; unchanged directional models can be reused. No claim of refitting every historical checkpoint.',
             selection='Freeze recipes before evaluation; pool June17/18 only, >=3 trades, resolved, utility=net-.25*max_fold_MTMdd. Positive net on both early dates required for research gate. Final dates never select thresholds.',
             accounting='Native bid/ask plus separate cash slippage. 20 open,0 close,50 slippage per execution. Spread is already in quote gross. One contract,100ms latency,2s cooldown,30/day,daily stop2000.',
             leakage='Training, scaling, feature ranking and calibration use past dates only; actual label completion precedes each fold boundary. Seven dates have all been studied previously.',
             independent_unseen=False, production_policy='cash', seed=SEED)
    dump(path, p)
    return p
