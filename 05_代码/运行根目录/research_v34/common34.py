"""Frozen learning-rate and training-budget comparisons on v33 data."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'research_v33'))
import common33 as prior
from common33 import (WORKSPACE, np, pd, joblib, read, dump, digest, csv, COST, EX,
    TICK_VALUE, DATES, META, SIDES, OLD, FOLDS, PHASES, FEATURES, SEED, OUTPUTS, NET,
    CAPACITY, split, inner_split, constants, day_weights, policy, scenarios,
    statistics, simulate, load)
from metrics33 import score, directional_precision
import time

SOURCE = Path(__file__).parent
OUT = WORKSPACE / '04_实验结果/v34_低学习率增轮调参'
DOC = WORKSPACE / '02_研究文档/v34'
LOG = WORKSPACE / '06_运行日志/v34'
TREE_PATHS = [dict(id=f'cat_d4_lr{tag}', kind='cat', depth=4, lr=lr, seconds=0,
                   family='cat438_current')
              for tag, lr in [('040', .04), ('020', .02), ('010', .01), ('005', .005)]]
TREE_PATHS += [dict(id=f'cat_d{d}_lr{tag}', kind='cat', depth=d, lr=lr, seconds=0,
                    family='cat438_current')
               for d, tag, lr in [(5, '030', .03), (6, '020', .02), (6, '010', .01)]]
TREE_PATHS += [dict(id=f'lgb_d4_lr{tag}', kind='lgb', depth=4, lr=lr, seconds=0,
                    family='lgb438_current')
               for tag, lr in [('040', .04), ('020', .02), ('010', .01), ('005', .005)]]
NEURAL = [dict(id=f"{c['id']}_lr{tag}_e40", kind=c['kind'], seconds=c['seconds'],
               family=c['id'], lr=lr, max_epochs=40, patience=8)
          for c in prior.CONFIGS if c['kind'] not in ['cat', 'lgb']
          for tag, lr in [('600', .0006), ('300', .0003), ('100', .0001)]]
BASELINES = [dict(**c, family=c['id'], baseline=True) for c in prior.CONFIGS]


def counts(config):
    return [300 if config['kind'] == 'cat' else 220, 500, 700, 1000, 2000, 3000]


def tree_config(path, n):
    return dict(path, id=f"{path['id']}_n{n}", path_id=path['id'], rounds=n)


CONFIGS = BASELINES + [tree_config(p, n) for p in TREE_PATHS for n in counts(p)] + NEURAL
CONFIG_BY_ID = {c['id']: c for c in CONFIGS}
CONTROLS = ['cat_d4_lr040_n3000', 'lgb_d4_lr040_n3000'] + [
    c['id'] for c in NEURAL if c['lr'] == .0006]


def folders():
    for p in [OUT, DOC, LOG, *[OUT / n for n in ['models', 'predictions', 'checkpoints', 'trades']]]:
        p.mkdir(parents=True, exist_ok=True)


def freeze():
    folders()
    for n, h in read(prior.OUT / 'prepared.json')['files'].items():
        assert digest(prior.OUT / n) == h, n
    plan = dict(version='v34', seed=SEED, prior_plan=digest(prior.OUT / 'plan.json'),
        prior_manifest=digest(prior.OUT / 'manifest.json'),
        data=read(prior.OUT / 'prepared.json')['files'],
        tree_paths=TREE_PATHS, tree_counts={p['id']: counts(p) for p in TREE_PATHS},
        neural=NEURAL, controls=CONTROLS, baselines=[c['id'] for c in BASELINES], folds=FOLDS,
        fixed='Exact v33 438 factors,180512 decision rows,2s training anchors,8s midpoint direction and executable net return in bps; cost20+50+50CNY;complete0/30/60/120s input;same seeds/weights/architecture/loss.',
        tree_training='Fit each early path through3000 trees without early stopping. Score exact prefixes. Final refit only selected counts. Cat depth4 lr.04/.02/.01/.005 plus historical d5/.03 and d6/.02/.01;LGB depth4 lr.04/.02/.01/.005.',
        neural_training='Same v33 networks,loss,batches,optimizer and temporal inner split;max40 epochs,patience8;lr.0006/.0003/.0001. Select epoch only on purged last20percent of training fold,refit full fold. Original8epoch/patience2 models reused as baseline.',
        selection='Mean June17/18 accuracy/max,logloss/min,mean two-side RMSE/min separately per8 families including v33 baseline. Tie:logloss for accuracy,accuracy for other roles,then smaller budget,id. Include fixed original-lr3000/40epoch controls. Freeze models before final fitting.',
        strategy='Only selected model union plus8 baselines and8 controls;11 v33 recipes each,fixed8s exits. Choose on17/18:>=10 trades,both days positive,no unresolved;rank net-.25*max daily MTMdd;otherwise cash. Freeze before final fit;stress3 scenarios for each early-selected recipe.',
        interpretation='Seven dates repeatedly researched,not new independent unseen data. Learning-rate search winner is selected on early folds;no final-date selection.',
        independent_unseen=False,
        code={n: digest(SOURCE / n) for n in ['common34.py', 'trees34.py', 'neural34.py', 'select34.py', 'evaluate34.py', 'run34.py']},
        reused_code={str(p.relative_to(WORKSPACE)): digest(p) for p in [
            prior.SOURCE / n for n in ['common33.py', 'sequence33.py', 'neural33.py', 'metrics33.py', 'evaluate33.py']]} )
    plan = __import__('json').loads(__import__('json').dumps(plan))
    path = OUT / 'plan.json'
    if path.exists():
        assert read(path) == plan, 'Frozen plan changed'
    else:
        dump(path, plan)
    return plan


def cached(stem):
    p = OUT / 'checkpoints' / f'{stem}.json'
    if not p.exists():
        return False
    r = read(p)
    assert r['plan_hash'] == digest(OUT / 'plan.json')
    for name, expected in r['files'].items():
        assert digest(OUT / name) == expected, name
    return True


def prediction_path(model, phase):
    folder = prior.OUT if CONFIG_BY_ID[model].get('baseline') else OUT
    return folder / 'predictions' / f'{model}_{phase}.parquet'


def save_prediction(config, phase, pred, truth, prior_p, mean):
    stem = f"{config['id']}_{phase}"
    p = OUT / 'predictions' / f'{stem}.parquet'
    pred.to_parquet(p, index=False)
    sc = score(pred, truth, pred, prior_p, mean, config, phase)
    for k in ['family', 'lr', 'rounds', 'max_epochs']:
        sc[k] = config.get(k)
    s = OUT / 'checkpoints' / f'{stem}_scores.csv'
    csv(s, sc)
    q = OUT / 'checkpoints' / f'{stem}_precision.csv'
    csv(q, directional_precision(truth, pred, config, phase))
    return [p, s, q]


def checkpoint(stem, config, phase, bundle, files, started, **extra):
    r = dict(model=config['id'], phase=phase, family=config['family'], kind=config['kind'],
        history_seconds=config['seconds'], lr=config['lr'], train_rows=len(bundle['train_rows']),
        boundary=bundle['boundary'], labels_last_ns=bundle['labels_last_ns'],
        seconds=time.monotonic()-started, plan_hash=digest(OUT / 'plan.json'), **extra,
        files={str(p.relative_to(OUT)): digest(p) for p in files})
    dump(OUT / 'checkpoints' / f'{stem}.json', r)
    print('COMPLETE', stem, round(r['seconds'], 1), flush=True)
    return r
