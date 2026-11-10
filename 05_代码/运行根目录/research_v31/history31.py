"""Paired original raw-history and complete-factor-history tree comparisons."""
from common31 import *
from sequence14 import MatrixBuilder
from sequence15 import FactorWindows
from model14 import classifier
from model11 import value
from sklearn.metrics import mean_squared_error, average_precision_score
import argparse
import gc
import subprocess
import ctypes


def fit_head(kind, x, y, weights):
    if kind == 'lgb' and len(np.unique(y)) >= 2:
        from lightgbm import LGBMClassifier
        model = LGBMClassifier(n_estimators=100, max_depth=4, num_leaves=15, learning_rate=.05,
            min_child_samples=80, reg_lambda=30., max_bin=31, colsample_bytree=.35,
            n_jobs=8, random_state=2026, verbosity=-1, deterministic=True,
            force_col_wise=True, histogram_pool_size=128)
        fitted = model.fit(x, y, sample_weight=weights)
        gc.collect()
        ctypes.CDLL(None).malloc_trim(0)
        return fitted
    if kind != 'xgb' or len(np.unique(y)) < 2:
        fitted = classifier(kind, x, y, weights, threads=8)
        gc.collect()
        ctypes.CDLL(None).malloc_trim(0)
        return fitted
    from xgboost import XGBClassifier
    # Histogram eviction changes the memory budget, not the tree search space.
    model = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=.05,
        min_child_weight=15, reg_lambda=30., max_bin=32, colsample_bytree=.35,
        tree_method='hist', n_jobs=8, random_state=2026, eval_metric='logloss',
        max_cached_hist_node=2)
    fitted = model.fit(x, y, sample_weight=weights)
    gc.collect()
    ctypes.CDLL(None).malloc_trim(0)
    return fitted


def configurations():
    return [dict(id=f'{representation}_{kind}_{seconds}s', representation=representation,
                 kind=kind, seconds=seconds, versions=[14 if representation == 'raw' else 15])
            for representation in ['raw', 'factor'] for seconds in [0, 60, 120]
            for kind in ['cat', 'lgb', 'xgb', 'extra']]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['early', 'final'])
    parser.add_argument('--worker')
    parser.add_argument('--fold')
    args = parser.parse_args()
    freeze()
    phases = PHASES[:2] if args.phase == 'early' else ['final']
    if args.phase == 'final':
        assert (OUT/'frozen_selection.json').exists()
    if args.worker is None:
        for representation in ['raw', 'factor']:
            for seconds in [0, 60, 120]:
                group = [c for c in configurations() if c['representation'] == representation and c['seconds'] == seconds]
                for phase in phases:
                    for c in group:
                        checkpoint = OUT/'checkpoints'/f"{c['id']}_{phase}.json"
                        if checkpoint.exists():
                            continue
                        subprocess.run([sys.executable, str(Path(__file__).resolve()), args.phase,
                                        '--worker', c['id'], '--fold', phase], check=True, cwd=ROOT)
                    matrix_path = OUT/'matrices'/f'{representation}_{seconds}_{phase}.npy'
                    if matrix_path.exists():
                        matrix_path.unlink()
        return
    meta, x, labels = load()
    full = pd.read_parquet(ROOT/'output_v15/metadata.parquet')
    factors, _ = cost_factors(np.load(ROOT/'output_v15/factors.npy', mmap_mode='r'))
    fb = FactorWindows(full, factors)
    raw_data = pd.concat([meta.reset_index(drop=True), pd.DataFrame(np.asarray(x), columns=FEATURES)
                         .drop(columns=[c for c in FEATURES if c in meta])], axis=1)
    rb = MatrixBuilder(pd.read_parquet(ROOT/'output_v14/stream.parquet'), raw_data)
    phases = [args.fold]
    for representation in ['raw', 'factor']:
        for seconds in [0, 60, 120]:
            if not any(c['id'] == args.worker and c['representation'] == representation and c['seconds'] == seconds for c in configurations()):
                continue
            for phase in phases:
                train, test, boundary = split(meta, labels, phase, 8, ['h8_long', 'h8_short'])
                def matrix(rows):
                    return rb.matrix(rows, seconds) if representation == 'raw' else fb.matrix(meta.factor_row.iloc[rows].to_numpy(), seconds)
                batch = 128 if seconds else 1024
                sample = matrix(train[:1])
                width = sample.shape[1]
                path = OUT/'matrices'/f'{representation}_{seconds}_{phase}.npy'
                configs_here = [c for c in configurations() if c['id'] == args.worker]
                if all((OUT/'checkpoints'/f"{c['id']}_{phase}.json").exists() for c in configs_here):
                    continue
                if path.exists():
                    cache = np.load(path, mmap_mode='r')
                    assert cache.shape == (len(train), width)
                    for j in [0, len(train)//2, len(train)-1]:
                        np.testing.assert_array_equal(cache[j:j+1], matrix(train[j:j+1]))
                else:
                    cache = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32, shape=(len(train), width))
                    for start in range(0, len(train), batch):
                        cache[start:start+batch] = matrix(train[start:start+batch])
                    cache.flush()
                print('MATRIX', representation, seconds, phase, cache.shape, flush=True)
                filled = labels.filled_h8_long.iloc[train].to_numpy(bool)
                w = day_weights(meta.iloc[train])
                for config in configs_here:
                    stem = f"{config['id']}_{phase}"
                    check = OUT/'checkpoints'/f'{stem}.json'
                    if check.exists():
                        continue
                    start = time.monotonic()
                    models = {'fill': fit_head(config['kind'], cache, filled.astype(int), w)}
                    for side in SIDES:
                        y = labels[f'h8_{side}'].iloc[train].to_numpy(float)
                        positive = filled & (y > 0)
                        negative = filled & (y <= 0)
                        models[f'profit_{side}'] = fit_head(config['kind'], cache, (y > 0).astype(int), w*filled)
                        models[f'gain_{side}'] = float(np.average(y[positive], weights=w[positive])) if positive.any() else 0.
                        models[f'loss_{side}'] = float(np.average(-y[negative], weights=w[negative])) if negative.any() else 0.
                    parts = []
                    for offset in range(0, len(test), batch):
                        r = test[offset:offset+batch]
                        xv = matrix(r)
                        pfill = value(models['fill'], xv, True)
                        vals = {}
                        for side in SIDES:
                            p = value(models[f'profit_{side}'], xv, True)
                            vals[f'ev_h8_{side}'] = pfill*(p*models[f'gain_{side}'] - (1-p)*models[f'loss_{side}'])
                            vals[f'profit_h8_{side}'] = pfill*p
                        parts.append(pd.DataFrame(vals))
                    scores = pd.concat([meta.iloc[test].reset_index(drop=True), pd.concat(parts, ignore_index=True)], axis=1)
                    records = []
                    for side in SIDES:
                        y = labels[f'h8_{side}'].iloc[test].to_numpy(float)
                        valid = np.isfinite(y)
                        p = scores[f'ev_h8_{side}'].to_numpy()
                        baseline = float(np.average(labels[f'h8_{side}'].iloc[train], weights=w))
                        records.append(dict(model=config['id'], phase=phase, target=f'h8_{side}', samples=int(valid.sum()),
                            rmse=float(np.sqrt(mean_squared_error(y[valid], p[valid]))),
                            constant_rmse=float(np.sqrt(np.mean((y[valid]-baseline)**2))),
                            profit_ap=float(average_precision_score(y[valid] > 0, scores[f'profit_h8_{side}'].to_numpy()[valid])),
                            positive_rate=float((y[valid] > 0).mean()), predicted_positive=int((p[valid] > 0).sum())))
                    mp, pp = OUT/'models'/f'{stem}.joblib', OUT/'predictions'/f'{stem}.parquet'
                    joblib.dump(dict(config=config, models=models, width=width, train_rows=train,
                                     boundary=boundary, features=FEATURES), mp)
                    scores.to_parquet(pp, index=False)
                    csv(OUT/'checkpoints'/f'{stem}_scores.csv', pd.DataFrame(records))
                    dump(check, dict(model=config['id'], phase=phase, train_rows=len(train), test_rows=len(test),
                        features=width, history_seconds=seconds, seconds=time.monotonic()-start, new_fits=3,
                        labels_last_ns=int(labels.last_ns.iloc[train].max()), boundary=boundary,
                        training_last_ns=int(meta.ts_ns.iloc[train].max()),
                        files={str(p.relative_to(OUT)): digest(p) for p in [mp, pp]}))
                    print('HISTORY COMPLETE', stem, round(time.monotonic()-start, 1), flush=True)
                    del models, scores
                    gc.collect()
                del cache
                gc.collect()


if __name__ == '__main__':
    main()
