"""Exact boosting prefixes on paired eight-second direction/return targets."""
from common34 import *
from train32 import estimators
from concurrent.futures import ProcessPoolExecutor, as_completed
from threadpoolctl import threadpool_limits
import multiprocessing
import argparse


def models(config, n):
    direction, net = estimators(config['kind'])
    if config['kind'] == 'cat':
        p = dict(iterations=n, depth=config['depth'], learning_rate=config['lr'], thread_count=4)
    else:
        p = dict(n_estimators=n, max_depth=config['depth'], learning_rate=config['lr'], n_jobs=4)
    return direction.set_params(**p), net.set_params(**p)


def predict(bundle, x, count):
    if bundle['config']['kind'] == 'cat':
        p = bundle['direction'].predict_proba(x, ntree_end=count, thread_count=4)
        y = bundle['net'].predict(x, ntree_end=count, thread_count=4)
    else:
        p = bundle['direction'].predict_proba(x, num_iteration=count)
        y = np.column_stack([m.predict(x, num_iteration=count) for m in bundle['net']])
    p = np.asarray(p, float); p /= p.sum(1, keepdims=True)
    return np.column_stack([p, y])


def train(path, phase, checkpoints):
    stem = f"{path['id']}_{phase}"
    if cached(stem):
        r = read(OUT / 'checkpoints' / f'{stem}.json')
        assert r['counts'] == checkpoints
        return r
    threadpool_limits(4); started = time.monotonic()
    meta, labels, _, factors = load()
    train_rows, test, boundary = split(meta, labels, phase)
    src = meta.factor_row.to_numpy()
    x = np.asarray(factors[src[train_rows]]); xt = np.asarray(factors[src[test]])
    w = day_weights(meta.iloc[train_rows]); y = labels[NET].iloc[train_rows].to_numpy()
    d, net = models(path, max(checkpoints))
    d.fit(x, labels.direction_8.iloc[train_rows].to_numpy(int), sample_weight=w)
    if path['kind'] == 'lgb':
        from sklearn.base import clone
        net = [clone(net).fit(x, y[:, j], sample_weight=w) for j in range(2)]
    else:
        net.fit(x, y, sample_weight=w)
    prior_p, mean = constants(meta, labels, train_rows)
    bundle = dict(config=path, direction=d, net=net, train_rows=train_rows, counts=checkpoints,
        prior=prior_p, mean=mean, boundary=boundary, features=FEATURES,
        labels_last_ns=int(labels.last_ns_8.iloc[train_rows].max()))
    mp = OUT / 'models' / f'{stem}.joblib'; joblib.dump(bundle, mp); files = [mp]
    for n in checkpoints:
        c = tree_config(path, n)
        pred = meta.iloc[test][META + ['notional_cny']].copy().reset_index(drop=True)
        pred[OUTPUTS] = predict(bundle, xt, n)
        files += save_prediction(c, phase, pred, labels.iloc[test].reset_index(drop=True), prior_p, mean)
    return checkpoint(stem, path, phase, bundle, files, started, counts=checkpoints,
                      estimator_fits=3 if path['kind'] == 'lgb' else 2)


def main(phase):
    freeze()
    if phase == 'early':
        tasks = [(p, ph, counts(p)) for ph in PHASES[:2] for p in TREE_PATHS]
    else:
        selected = read(OUT / 'model_selection.json')['models']
        tasks = []
        for p in TREE_PATHS:
            ns = sorted({CONFIG_BY_ID[m]['rounds'] for m in selected
                         if CONFIG_BY_ID[m].get('path_id') == p['id']})
            if ns: tasks.append((p, 'final', ns))
    with ProcessPoolExecutor(max_workers=3, max_tasks_per_child=1,
                             mp_context=multiprocessing.get_context('spawn')) as pool:
        for f in as_completed([pool.submit(train, *task) for task in tasks]):
            f.result()


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('phase', choices=['early', 'final'])
    main(p.parse_args().phase)
