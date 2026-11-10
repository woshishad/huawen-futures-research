"""Fit cost-dependent targets again with strictly forward training boundaries."""
from common31 import *
from concurrent.futures import ProcessPoolExecutor, as_completed
from sklearn.metrics import mean_squared_error, average_precision_score, log_loss, accuracy_score
from sklearn.preprocessing import StandardScaler
import argparse
import os


def targets(config):
    task = config['target']
    if task == 'direction':
        return ['direction']
    if task == 'amplitude':
        return ['range8']
    if task == 'excursion':
        return [f'{prefix}_{s}' for prefix in ['mfe', 'mae'] for s in SIDES]
    hs = [5, 8, 10, 30, 60, 120] if task == 'fixed' else [8, 30, 60, 120] if task == 'policy' else [8]
    prefix = 'fixed' if task.startswith('fixed') else 'h'
    return [f'{prefix}{h}_{s}' for h in hs for s in SIDES]


def estimator(kind, classification=False, quantile=None):
    if kind in ['cat', 'decomposed']:
        from catboost import CatBoostRegressor, CatBoostClassifier
        params = dict(iterations=300, depth=4, learning_rate=.04, l2_leaf_reg=30,
                      random_seed=SEED, thread_count=5, verbose=False, allow_writing_files=False)
        return (CatBoostClassifier(loss_function='MultiClass', **params) if classification else
                CatBoostRegressor(loss_function='MultiRMSE', **params))
    if kind in ['lgb', 'quantile', 'excursion']:
        from lightgbm import LGBMRegressor, LGBMClassifier
        params = dict(n_estimators=220, max_depth=4, num_leaves=15, min_child_samples=150,
                      learning_rate=.04, reg_lambda=30, n_jobs=5, random_state=SEED,
                      deterministic=True, force_col_wise=True, verbosity=-1)
        if classification:
            return LGBMClassifier(**params)
        if quantile is not None:
            params.update(objective='quantile', alpha=quantile)
        return LGBMRegressor(**params)
    if kind == 'extra':
        from sklearn.ensemble import ExtraTreesRegressor
        return ExtraTreesRegressor(n_estimators=120, max_depth=10, min_samples_leaf=80,
                                   max_features=.7, n_jobs=5, random_state=SEED)
    if kind == 'xgb':
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=180, max_depth=3, learning_rate=.04, reg_lambda=30,
                            min_child_weight=100, n_jobs=5, tree_method='hist', random_state=SEED)
    if kind == 'ridge':
        from sklearn.linear_model import Ridge
        return Ridge(alpha=100.)
    if kind == 'logistic':
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(C=.05, max_iter=600, random_state=SEED)
    if kind == 'hist':
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(max_iter=150, max_depth=3, max_leaf_nodes=7,
                     min_samples_leaf=150, l2_regularization=30, early_stopping=False, random_state=SEED)
    raise ValueError(kind)


def fit_job(config, phase):
    folders()
    stem = f"{config['id']}_{phase}"
    check = OUT / 'checkpoints' / f'{stem}.json'
    if check.exists():
        record = read(check)
        for name, expected in record['files'].items():
            assert digest(OUT / name) == expected
        return record
    start = time.monotonic()
    meta, x, labels = load()
    names = targets(config)
    train, test, boundary = split(meta, labels, phase, config['stride'], names)
    if config['target'] == 'direction':
        train = train[labels.direction.iloc[train].ge(0).to_numpy()]
    cols = feature_columns(config)
    if config.get('select', 10000) < len(cols):
        from sklearn.feature_selection import f_regression
        y = labels[names].iloc[train].to_numpy()
        score_target = y[:, 0] - y[:, 1] if y.shape[1] > 1 else y[:, 0]
        ranking, _ = f_regression(np.asarray(x[np.ix_(train, cols)]), score_target)
        order = np.argsort(-np.nan_to_num(ranking, nan=0.))[:config['select']]
        cols = [cols[j] for j in order]
    xt, xv = np.asarray(x[np.ix_(train, cols)]), np.asarray(x[np.ix_(test, cols)])
    y = labels[names].iloc[train].to_numpy(float)
    w = day_weights(meta.iloc[train])
    scaler = None
    if config['kind'] in ['ridge', 'logistic']:
        scaler = StandardScaler().fit(xt)
        xt, xv = scaler.transform(xt), scaler.transform(xv)
    scores = meta.iloc[test].copy().reset_index(drop=True)
    models, records = {}, []
    kind = config['kind']
    if config['target'] == 'direction':
        model = estimator(kind, True).fit(xt, y[:, 0].astype(int), sample_weight=w)
        p = model.predict_proba(xv)
        assert list(model.classes_) == [0, 1, 2]
        scores[['p_down', 'p_flat', 'p_up']] = p
        known = labels.direction.iloc[test].isin([0, 1, 2]).to_numpy()
        truth = labels.direction.iloc[test].to_numpy()[known].astype(int)
        records.append(dict(target='direction', samples=int(known.sum()), accuracy=accuracy_score(truth, p[known].argmax(1)),
                            logloss=log_loss(truth, p[known], labels=[0, 1, 2])))
        models['direction'] = model
    elif kind == 'decomposed':
        from catboost import CatBoostClassifier
        for j, n in enumerate(names):
            binary = y[:, j] > 0
            model = CatBoostClassifier(iterations=300, depth=4, learning_rate=.04, l2_leaf_reg=30,
                random_seed=SEED, thread_count=5, verbose=False, allow_writing_files=False)
            model.fit(xt, binary.astype(int), sample_weight=w)
            p = model.predict_proba(xv)[:, 1]
            gain = np.average(y[binary, j], weights=w[binary]) if binary.any() else 0.
            loss = np.average(-y[~binary, j], weights=w[~binary]) if (~binary).any() else 0.
            scores[f'ev_{n}'] = p * gain - (1 - p) * loss
            scores[f'profit_{n}'] = p
            models[n] = dict(model=model, gain=gain, loss=loss)
    else:
        if kind in ['cat', 'extra', 'ridge', 'xgb']:
            model = estimator(kind).fit(xt, y if y.shape[1] > 1 or kind == 'cat' else y.ravel(), sample_weight=w)
            pred = np.asarray(model.predict(xv)).reshape(len(xv), len(names))
            models['joint'] = model
        else:
            pred = np.empty((len(xv), len(names)))
            for j, n in enumerate(names):
                model = estimator(kind).fit(xt, y[:, j], sample_weight=w)
                pred[:, j] = model.predict(xv)
                models[n] = model
        for j, n in enumerate(names):
            scores[f'ev_{n}'] = pred[:, j]
        if kind in ['quantile', 'excursion']:
            for j, n in enumerate(names):
                for q in ([.1, .5, .9] if kind == 'quantile' else [.8]):
                    model = estimator(kind, quantile=q).fit(xt, y[:, j], sample_weight=w)
                    scores[f'q{int(q*100)}_{n}'] = model.predict(xv)
                    models[f'q{q}_{n}'] = model
    if config['target'] != 'direction':
        for j, n in enumerate(names):
            actual = labels[n].iloc[test].to_numpy(float)
            p = scores[f'ev_{n}'].to_numpy()
            good = np.isfinite(actual)
            baseline = float(np.average(y[:, j], weights=w))
            r = dict(target=n, samples=int(good.sum()), rmse=float(np.sqrt(mean_squared_error(actual[good], p[good]))),
                     constant_rmse=float(np.sqrt(np.mean((actual[good] - baseline)**2))),
                     positive_rate=float((actual[good] > 0).mean()), predicted_positive=int((p[good] > 0).sum()))
            if (actual[good] > 0).any():
                r['profit_ap'] = float(average_precision_score(actual[good] > 0,
                    scores.get(f'profit_{n}', scores[f'ev_{n}']).to_numpy()[good]))
            records.append(r)
    modelpath = OUT / 'models' / f'{stem}.joblib'
    predpath = OUT / 'predictions' / f'{stem}.parquet'
    bundle = dict(config=config, models=models, scaler=scaler, columns=cols,
                  features=[FEATURES[i] for i in cols], targets=names, train=train,
                  boundary=boundary, training_last_ns=int(meta.ts_ns.iloc[train].max()),
                  labels_last_ns=int(labels.last_ns.iloc[train].max()))
    assert bundle['labels_last_ns'] < boundary
    joblib.dump(bundle, modelpath)
    scores.to_parquet(predpath, index=False)
    csv(OUT / 'checkpoints' / f'{stem}_scores.csv', pd.DataFrame(records).assign(model=config['id'], phase=phase))
    record = dict(model=config['id'], phase=phase, train_rows=len(train), test_rows=len(test),
                  features=len(cols), seconds=time.monotonic()-start, new_fits=len(models),
                  training_last_ns=bundle['training_last_ns'], labels_last_ns=bundle['labels_last_ns'],
                  boundary=boundary, files={str(p.relative_to(OUT)): digest(p) for p in [modelpath, predpath]})
    dump(check, record)
    print('TRAINED', stem, len(train), len(cols), round(record['seconds'], 1), flush=True)
    return record


def main():
    p = argparse.ArgumentParser()
    p.add_argument('phase', choices=['early', 'final'])
    p.add_argument('--workers', type=int, default=2)
    args = p.parse_args()
    freeze()
    phases = PHASES[:2] if args.phase == 'early' else ['final']
    if args.phase == 'final':
        assert (OUT / 'frozen_selection.json').exists()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = [pool.submit(fit_job, c, phase) for c in configs() for phase in phases]
        for future in as_completed(tasks):
            future.result()
    print('CPU COMPLETE', args.phase, len(tasks), flush=True)


if __name__ == '__main__':
    main()
