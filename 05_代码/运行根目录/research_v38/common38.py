"""Multi-task forecasts with strictly forward model and strategy selection."""
from pathlib import Path
import sys
import json
import time
from dataclasses import asdict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'research_v37'))
from common37 import (WORKSPACE, np, pd, joblib, read, dump, digest, csv,
                      COST, EX, TICK_VALUE, TICK, book_arrays, OLD, v33,
                      FEATURES, FOLDS, PHASES, day_weights)

SOURCE = Path(__file__).parent
OUT = WORKSPACE / '04_实验结果/v38_多任务多窗口与滚动持仓'
DOC = WORKSPACE / '02_研究文档/v38'
LOG = WORKSPACE / '06_运行日志/v38'
NS = 1_000_000_000
SEED = 20260922
WINDOWS = [0, 5, 10, 15, 20, 30, 45, 60]
TARGETS = ['net8_long_bps', 'net8_short_bps', 'range60_bps', 'rv60_bps',
           'carry8_long_bps', 'carry8_short_bps']
PROBS = ['p_down', 'p_flat', 'p_up']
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


def folders():
    for p in [OUT, DOC, LOG, *[OUT / n for n in ['models', 'predictions', 'checkpoints', 'runs', 'curves', 'plots']]]:
        p.mkdir(parents=True, exist_ok=True)


def freeze():
    folders()
    inputs = [v33.OUT / n for n in ['metadata.parquet', 'full_metadata.parquet', 'full_factors.npy', 'labels.parquet']]
    inputs += [ROOT / OLD['books_path']]
    plan = dict(version='v38', costs=asdict(COST), windows=WINDOWS, configs=CONFIGS,
        targets=TARGETS, folds=FOLDS, seed=SEED, independent_unseen=False,
        features='438 existing causal factors plus known calendar, cost/flow interactions, causal15/60s summaries. All full snapshots retained in sequence windows; identical120s-ready decision domain.',
        labels='8s midpoint down/flat/up at +/-1tick; executable8s net/notional known at decision;60s mid range and sqrt sum squared tick returns;8s executable holding increment versus immediate delayed liquidation. Independent task masks; no joint future-validity entry filter.',
        quality='Reuse verified8s labels. New60s and carry labels require same session, observed endpoint within2s and no quote gap>5s; carry immediate/future closing depth>=1.60s is a forecast target, not a realized policy return.',
        fitting='First decision per causal2s bucket before task mask. Last20percent historical anchors for early stopping and calibration; fit purged120s and label end+10s. No refit after calibration. Train-only task scaling, day balance, feature ranking. Shared primary neural objective with per-task masks.',
        calibration='Historical validation only: direction temperature from fixed grid; additive per-task mean residual. Keep raw and calibrated outputs, strategy net gate requires both positive.',
        ensembles='Equal-weight tree+sequence and independent best-per-task routing, chosen by June17/18 prediction scores only. No final labels used for routing.',
        entry='Direction winner p>.45/.55/.65; optional raw and calibrated8s net>0; optional predicted60s range>1.25/2 times current spread+120CNY and RV>1/2times cost. Each qualified timestamp1lot; gross plus pending<=10. Daily filled+pending<=20. Causal minimum order spacing30/120s. No forced negative-EV trades to meet frequency.',
        exits='60/120s maximum;net TP500/800 SL400/500; optional opposite probability>.5 sustained1s; optional age>=8s, unrealized signed movement<=0 and predicted carry8<=0 sustained1s. Carry is incremental liquidation value, opening cost is sunk. Close10s before session end; no entry last70s.',
        selection='Models by early task prediction scores; strategy by June17/18 only. Deployment gate >=10fills each day,<=20each,both days net positive,zero unresolved; rank net-.25maxdayDD. If no pass official cash; select best active diagnostic with>=10total then score. Final evaluates frozen candidate and matched ablations, no reselection.',
        compute='2CPU workers with6threads each plus1CUDA worker; memory mapped full factors; GPU full-factor projection before window gather.',
        inputs={str(p.resolve().relative_to(WORKSPACE)): digest(p) for p in inputs},
        code={n: digest(SOURCE / n) for n in ['common38.py', 'data38.py', 'metrics38.py', 'trees38.py', 'neural38.py']})
    plan = json.loads(json.dumps(plan))
    p = OUT / 'plan.json'
    if p.exists():
        assert read(p) == plan, 'Frozen v38 research plan or sources changed'
    else:
        dump(p, plan)
    return plan


def load():
    return (pd.read_parquet(OUT / 'metadata.parquet'), pd.read_parquet(OUT / 'labels.parquet'),
            pd.read_parquet(OUT / 'full_metadata.parquet'), np.load(OUT / 'factors.npy', mmap_mode='r'))


def split(meta, labels, phase):
    past, future = FOLDS[phase]
    test = np.flatnonzero(meta.trade_date.isin(future))
    boundary = int(meta.ts_ns.iloc[test].min())
    candidates = meta.loc[meta.trade_date.isin(past), ['session_id', 'ts_ns']].copy()
    candidates['bucket'] = candidates.ts_ns // (2*NS)
    anchors = candidates.drop_duplicates(['session_id', 'bucket']).index.to_numpy()
    anchors = anchors[(labels.last_ns.iloc[anchors].to_numpy()+10*NS < boundary)]
    cut = int(.8*len(anchors)); fit, cal = anchors[:cut], anchors[cut:]
    start = int(meta.ts_ns.iloc[cal[0]])
    keep = (meta.ts_ns.iloc[fit].to_numpy()+120*NS < start)
    keep &= labels.last_ns.iloc[fit].to_numpy()+10*NS < start
    fit = fit[keep]
    assert len(fit)>100 and len(cal)>100
    return fit, cal, test, boundary


def calibration(raw, labels):
    from sklearn.metrics import log_loss
    y = labels.direction.to_numpy(int); good = y>=0
    logits = np.log(np.maximum(raw[:, :3], 1e-8))
    scores = []
    for temp in [.75, 1., 1.25, 1.5, 2.]:
        p = np.exp(logits/temp - (logits/temp).max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        scores.append((log_loss(y[good], p[good], labels=[0, 1, 2]), temp))
    temperature = min(scores)[1]
    bias = np.nanmean(labels[TARGETS].to_numpy()-raw[:, 3:], axis=0)
    return dict(temperature=temperature, bias=bias)


def calibrated(raw, cal):
    z = np.log(np.maximum(raw[:, :3], 1e-8))/cal['temperature']
    p = np.exp(z-z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    y = raw[:, 3:]+cal['bias']
    y[:, 2:4] = np.maximum(y[:, 2:4], 0.)
    return np.column_stack([p, y])


def save(config, phase, bundle, raw, meta, labels, test, started):
    from metrics38 import score
    stem = f"{config['id']}_{phase}"
    bundle['plan_hash'] = digest(OUT / 'plan.json')
    bundle['labels_hash'] = digest(OUT / 'labels.parquet')
    pred = meta.iloc[test].copy().reset_index(drop=True)
    pred[PROBS+TARGETS] = calibrated(raw, bundle['calibration'])
    pred[['raw_'+n for n in TARGETS]] = raw[:, 3:]
    mp = OUT / 'models' / f'{stem}.joblib'; pp = OUT / 'predictions' / f'{stem}.parquet'
    joblib.dump(bundle, mp, compress=1); pred.to_parquet(pp, index=False)
    scores = score(pred, labels.iloc[test].reset_index(drop=True), bundle, config['id'], phase)
    sp = OUT / 'checkpoints' / f'{stem}_scores.csv'; csv(sp, scores)
    cp = dict(model=config['id'], phase=phase, seconds=time.monotonic()-started,
              fit_rows=len(bundle['fit']), cal_rows=len(bundle['cal']), test_rows=len(test),
              selected_iterations=bundle.get('iterations'), epochs=bundle.get('epochs'),
              device=bundle['device'], parameter_count=bundle.get('parameter_count'),
              files={str(p.relative_to(OUT)):digest(p) for p in [mp, pp, sp]})
    dump(OUT / 'checkpoints' / f'{stem}.json', cp)
    print('COMPLETE', stem, round(cp['seconds'], 1), flush=True)


def cached(model, phase):
    p = OUT / 'checkpoints' / f'{model}_{phase}.json'
    if not p.exists():
        return False
    for name, expected in read(p)['files'].items():
        assert digest(OUT/name)==expected
    return True


def constants(meta, labels, fit):
    w = day_weights(meta.iloc[fit]); y = labels.direction.iloc[fit].to_numpy(int)
    p = np.bincount(y[y>=0], weights=w[y>=0], minlength=3); p /= p.sum()
    a = labels[TARGETS].iloc[fit].to_numpy(float)
    mean = np.array([np.average(a[np.isfinite(a[:,j]),j], weights=w[np.isfinite(a[:,j])]) for j in range(len(TARGETS))])
    scale = np.maximum(np.nanstd(a, axis=0), .1)
    return p, mean, scale
