"""v42 data contract: three path-opportunity targets, unchanged causal inputs."""
from pathlib import Path
import sys
import json
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'research_v38'))
from common38 import (WORKSPACE, np, pd, joblib, read, dump, digest, csv,
                      COST, EX, TICK_VALUE, book_arrays, OLD, FOLDS, PHASES,
                      OUT as V38, day_weights)
from labels42 import BINARY, NS, threshold_labels
from dataclasses import asdict

SEED = 20260922
WINDOWS = [0, 5, 10, 15, 20, 30, 45, 60]
TARGETS = ['max_net_within10_long_bps', 'max_net_within10_short_bps',
           'range60_bps', 'rv60_bps', 'carry10_long_bps', 'carry10_short_bps']
PROBS = ['p10_down', 'p10_flat', 'p10_up']
OPROB = ['p_opportunity10_cost1_long', 'p_opportunity10_cost1_short', 'p_opportunity10_cost1_either']
TREE = [
    dict(id='cat438', kind='cat', view='base', depth=4, iterations=900, lr=.02),
    dict(id='cat_expanded', kind='cat', view='full', depth=4, iterations=900, lr=.02),
    dict(id='cat_top96', kind='cat', view='top96', depth=3, iterations=1600, lr=.008),
    dict(id='lgb_shallow', kind='lgb', view='full', depth=3, iterations=1200, lr=.015),
    dict(id='lgb_deep', kind='lgb', view='full', depth=5, iterations=1200, lr=.01),
]
NEURAL = [dict(id=f'gru_{s}s', kind='gru', seconds=s, width=32, lr=.0005,
               epochs=30, patience=5) for s in WINDOWS]
NEURAL += [dict(id='tcn_60s', kind='tcn', seconds=60, width=32, lr=.0005, epochs=30, patience=5),
           dict(id='gru_60s_slow', kind='gru', seconds=60, width=64, lr=.0002, epochs=45, patience=7)]
CONFIGS = {c['id']: c for c in TREE + NEURAL}
THRESHOLDS = [.10, .15, .20, .25, .30, .40, .50, .60, .70, .80]
VOL_GATES = [0., 1., 2., 3., 4.]

SOURCE = Path(__file__).parent
OUT = WORKSPACE / '04_实验结果/v42_一倍固定成本净收益门槛'
DOC = WORKSPACE / '02_研究文档/v42'
LOG = WORKSPACE / '06_运行日志/v42'
V39 = WORKSPACE / '04_实验结果/v39_十秒统一标签'
V40 = WORKSPACE / '04_实验结果/v40_十秒内盈利机会标签'
NET_COST_MULTIPLE = 1.
MIN_NET_CNY = NET_COST_MULTIPLE * (COST.fee + COST.slippage)


def load():
    """Labels are targets only. factors must be indexed by meta.factor_row."""
    ready = read(OUT / 'labels_ready.json')
    assert ready['binary_targets'] == BINARY
    assert digest(OUT / 'labels.parquet') == ready['labels_sha256']
    meta = pd.read_parquet(V38 / 'metadata.parquet')
    labels = pd.read_parquet(OUT / 'labels.parquet')
    # Auxiliary causal targets remain in the audited v39 label table. They
    # are joined by row order only after the v42 path-label hash is checked.
    old = pd.read_parquet(V39 / 'labels.parquet')
    labels['direction10'] = old['direction10'].to_numpy()
    for name in ['range60_bps', 'rv60_bps', 'carry10_long_bps', 'carry10_short_bps']:
        labels[name] = old[name].to_numpy()
    for side in ['long', 'short']:
        cny = labels[f'max_net_within10_{side}_cny'].to_numpy(float)
        labels[f'max_net_within10_{side}_bps'] = cny / meta.notional_cny.to_numpy(float) * 10000
    pd.testing.assert_frame_equal(meta[['ts_ns', 'trade_date', 'session_id']],
                                  labels[['ts_ns', 'trade_date', 'session_id']])
    return meta, labels, pd.read_parquet(V38 / 'full_metadata.parquet'), np.load(V38 / 'factors.npy', mmap_mode='r')


def folders():
    for p in [OUT, DOC, LOG, *[OUT / n for n in
                               ['models', 'predictions', 'checkpoints', 'runs', 'curves', 'plots']]]:
        p.mkdir(parents=True, exist_ok=True)


def freeze():
    """Create a reproducibility manifest for the v42 run without freezing v39."""
    folders()
    inputs = [V38 / n for n in ['factors.npy', 'metadata.parquet', 'full_metadata.parquet',
                                'feature_catalog.csv', 'labels.parquet']]
    inputs += [OUT / n for n in ['labels.parquet', 'labels_ready.json']]
    inputs += [V39 / 'labels.parquet', V40 / 'labels.parquet']
    plan = dict(version='v42', horizon_seconds=10, costs=asdict(COST), targets=TARGETS,
                binary=BINARY, configs=CONFIGS, windows=WINDOWS, thresholds=THRESHOLDS,
                vol_gates=VOL_GATES, folds=FOLDS, seed=SEED,
                labels='decision to decision+10s: executable max net >= 120 CNY after fee/slippage and quoted spread',
                net_cost_multiple=NET_COST_MULTIPLE, min_net_cny=MIN_NET_CNY,
                cost_basis='roundtrip fixed fee20 + slippage100; quoted spread already in net, not added to this floor',
                entry='both raw and calibrated selected-side max-net forecasts >= 120CNY; direction agrees; selected-side opportunity probability gate; forecast volatility gate',
                selection='early forward dates, minimum20 scored signals each day, minimum60percent precision; below quality threshold diagnostic only',
                strategy='one lot per signal, max ten gross lots, independent lots, dynamic reversal/value exits, daily max twenty entries',
                input_hashes={str(p.resolve().relative_to(WORKSPACE)): digest(p)
                              for p in inputs},
                independent_unseen=False,
                source_hashes={p.name:digest(p) for p in SOURCE.glob('*.py')
                               if not p.name.startswith(('report','test'))})
    plan = json.loads(json.dumps(plan))
    path = OUT / 'model_plan.json'
    if path.exists():
        assert read(path) == plan, 'v42 inputs or design changed after outputs were created'
    else:
        dump(path, plan)
    return plan


def split(meta, labels, phase):
    """Causal 2s anchors, chronological calibration, full-window label purge.

    Apply each target's finite mask ONLY to fitting/scoring after this split;
    all decision points in the forecast period remain inference candidates.
    """
    past, future = FOLDS[phase]
    test = np.flatnonzero(meta.trade_date.isin(future))
    boundary = int(meta.ts_ns.iloc[test].min())
    candidates = meta.loc[meta.trade_date.isin(past), ['session_id', 'ts_ns']].copy()
    candidates['bucket'] = candidates.ts_ns // (2 * NS)
    anchors = candidates.drop_duplicates(['session_id', 'bucket']).index.to_numpy()
    anchors = anchors[labels.last_ns.iloc[anchors].to_numpy() + 10 * NS < boundary]
    cut = int(.8 * len(anchors))
    fit, cal = anchors[:cut], anchors[cut:]
    start = int(meta.ts_ns.iloc[cal[0]])
    keep = (meta.ts_ns.iloc[fit].to_numpy() + 120 * NS < start)
    keep &= labels.last_ns.iloc[fit].to_numpy() + 10 * NS < start
    fit = fit[keep]
    assert len(fit) > 100 and len(cal) > 100
    return fit, cal, test, boundary


def constants(meta, labels, fit):
    """Train-only constants for direction, returns and opportunity priors."""
    w = day_weights(meta.iloc[fit])
    direction = labels.direction10.iloc[fit].to_numpy(int)
    prior = np.bincount(direction[direction >= 0], weights=w[direction >= 0], minlength=3)
    prior = prior / prior.sum()
    values = labels[TARGETS].iloc[fit].to_numpy(float)
    mean = np.array([np.average(values[np.isfinite(values[:, j]), j],
                                weights=w[np.isfinite(values[:, j])])
                     for j in range(len(TARGETS))])
    scale = np.maximum(np.nanstd(values, axis=0), .1)
    binary = np.nanmean(labels[BINARY].iloc[fit].to_numpy(float), axis=0)
    binary = np.clip(binary, 1e-4, 1 - 1e-4)
    return prior, mean, scale, binary


def calibrate(raw, labels):
    from sklearn.metrics import log_loss
    from sklearn.linear_model import LogisticRegression
    y = labels.direction10.to_numpy(int)
    good = y >= 0
    logits = np.log(np.maximum(raw[:, :3], 1e-8))
    temps = []
    for temp in [.75, 1., 1.25, 1.5, 2.]:
        z = logits / temp
        z -= z.max(1, keepdims=True)
        p = np.exp(z); p /= p.sum(1, keepdims=True)
        temps.append((log_loss(y[good], p[good], labels=[0, 1, 2]), temp))
    bias = np.nanmean(labels[TARGETS].to_numpy(float) - raw[:, 3:9], axis=0)
    coef = []
    for j, name in enumerate(BINARY):
        target = labels[name].to_numpy(float)
        valid = np.isfinite(target)
        p = np.clip(raw[:, 9 + j], 1e-6, 1 - 1e-6)
        z = np.log(p / (1 - p))
        model = LogisticRegression(C=1, max_iter=1000).fit(z[valid, None], target[valid])
        a, b = float(model.coef_[0, 0]), float(model.intercept_[0])
        if a < 0:
            rate = float(target[valid].mean())
            a, b = 0., float(np.log(rate / (1 - rate)))
        coef.append([a, b])
    return dict(temperature=min(temps)[1], bias=bias, binary=coef)


def calibrated(raw, calibration):
    from scipy.special import expit
    raw = np.asarray(raw, float)
    z = np.log(np.maximum(raw[:, :3], 1e-8)) / calibration['temperature']
    z -= z.max(1, keepdims=True)
    direction = np.exp(z); direction /= direction.sum(1, keepdims=True)
    values = raw[:, 3:9] + calibration['bias']
    values[:, 2:4] = np.maximum(values[:, 2:4], 0.)
    q = np.clip(raw[:, 9:], 1e-6, 1 - 1e-6)
    coef = np.asarray(calibration['binary'])
    q = expit(np.log(q / (1 - q)) * coef[:, 0] + coef[:, 1])
    return np.column_stack([direction, values, q])


def save(config, phase, bundle, raw, meta, labels, test, started):
    """Persist calibrated predictions and model metadata for one forward fold."""
    from metrics42 import metrics
    stem = f"{config['id']}_{phase}"
    bundle['plan_hash'] = digest(OUT / 'model_plan.json')
    bundle['labels_hash'] = digest(OUT / 'labels.parquet')
    pred = meta.iloc[test].copy().reset_index(drop=True)
    pred[PROBS + TARGETS + OPROB] = calibrated(raw, bundle['calibration'])
    pred[['raw_' + n for n in TARGETS + OPROB]] = raw[:, 3:]
    model_path = OUT / 'models' / f'{stem}.joblib'
    pred_path = OUT / 'predictions' / f'{stem}.parquet'
    score_path = OUT / 'checkpoints' / f'{stem}_scores.csv'
    joblib.dump(bundle, model_path, compress=1)
    pred.to_parquet(pred_path, index=False)
    csv(score_path, metrics(pred, labels.iloc[test].reset_index(drop=True), bundle,
                            config['id'], phase))
    checkpoint = dict(model=config['id'], phase=phase, fit_rows=len(bundle['fit']),
                      cal_rows=len(bundle['cal']), test_rows=len(test),
                      iterations=bundle.get('iterations'), epochs=bundle.get('epochs'),
                      device=bundle['device'], seconds=time.monotonic() - started,
                      files={str(p.relative_to(OUT)): digest(p)
                             for p in [model_path, pred_path, score_path]})
    dump(OUT / 'checkpoints' / f'{stem}.json', checkpoint)
    print('DONE', stem, round(checkpoint['seconds'], 1), flush=True)


def cached(model, phase):
    path = OUT / 'checkpoints' / f'{model}_{phase}.json'
    if not path.exists():
        return False
    for name, expected in read(path)['files'].items():
        assert digest(OUT / name) == expected
    return True
