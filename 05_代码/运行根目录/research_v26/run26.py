"""Fit long boosting paths; select counts only from early forward folds."""
from common26 import *
from catboost import CatBoostClassifier
from concurrent.futures import ProcessPoolExecutor, as_completed
from threadpoolctl import threadpool_limits
import multiprocessing
import resource
import time
import os
import subprocess


def train(config, phase, counts):
    threadpool_limits(6)
    start = time.monotonic()
    stem = f'{config}_{phase}'
    check = OUT/'checkpoints'/f'{stem}.json'
    if check.exists():
        record = read(check)
        assert record['counts'] == counts and record['plan_hash'] == digest(OUT/'plan.json')
        for name, h in record['files'].items():
            assert digest(OUT/name) == h, name
        return record
    b, lab, ready = load_context()
    rows, test, boundary = split_rows(b, lab, ready, phase)
    x = feature_matrix(b, lab, rows)
    xt = feature_matrix(b, lab, test)
    w = day_weights(b.data.iloc[rows])
    y = lab.direction.iloc[rows].to_numpy(int)
    prior = np.bincount(y, weights=w, minlength=3)/w.sum()
    params = {**PARAMS, **CONFIGS[config], 'iterations':max(counts), 'thread_count':6,
              'loss_function':'MultiClass'}
    model = CatBoostClassifier(**params)
    kwargs = {}
    if phase in EARLY:
        valid = eligible(b.data.iloc[test]).to_numpy() & lab.resolved.iloc[test].to_numpy(bool)
        kwargs = dict(eval_set=(xt[valid], lab.direction.iloc[test].to_numpy(int)[valid]),
                      use_best_model=False, metric_period=250)
    model.fit(x, y, sample_weight=w, **kwargs)
    assert model.tree_count_ == max(counts)
    bundle = dict(model=model, config=config, params=params, phase=phase, counts=counts,
        training_rows=rows, features=FEATURES+['past_range8', 'past_rv8'], class_prior=prior,
        last_decision_ns=int(b.times[rows].max()), last_label_ns=int(lab.last_label_ns.iloc[rows].max()),
        next_ns=boundary, train_dates=FOLDS[phase][0])
    model_path = OUT/'models'/f'{stem}.joblib'
    joblib.dump(bundle, model_path)
    curve = model.get_evals_result()
    dump(OUT/'curves'/f'{stem}.json', curve)
    files = [model_path, OUT/'curves'/f'{stem}.json']
    rows_metrics = []
    for n in counts:
        scores = b.data.iloc[test][META].copy().reset_index(drop=True)
        scores[PROB] = model.predict_proba(xt, ntree_end=n, thread_count=6)
        scores[['past_range8', 'past_rv8']] = lab.iloc[test][['past_range8', 'past_rv8']].to_numpy()
        path = OUT/'predictions'/f'{model_id(config, n)}_{phase}.parquet'
        scores.to_parquet(path, index=False)
        files.append(path)
        if phase in EARLY:
            rows_metrics.append(dict(config=config, rounds=n, phase=phase, **metrics(scores, lab, prior)))
    mpath = OUT/'curves'/f'{stem}.csv'
    csv(mpath, pd.DataFrame(rows_metrics))
    files.append(mpath)
    record = dict(config=config, phase=phase, counts=counts, train_rows=len(rows), predictions=len(test),
        seconds=time.monotonic()-start, peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
        last_decision_ns=bundle['last_decision_ns'], last_label_ns=bundle['last_label_ns'], next_ns=boundary,
        plan_hash=digest(OUT/'plan.json'), files={str(p.relative_to(OUT)):digest(p) for p in files})
    dump(check, record)
    print('DONE', config, phase, counts, f"{record['seconds']:.1f}s", flush=True)
    return record


def pool_train(tasks):
    with ProcessPoolExecutor(max_workers=3, max_tasks_per_child=1, mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = [pool.submit(train, *task) for task in tasks]
        for f in as_completed(futures):
            r = f.result()
            print('CHECKPOINT', r['config'], r['phase'], flush=True)


def main():
    start = time.monotonic()
    freeze()
    if not (OUT/'hardware.json').exists():
        dump(OUT/'hardware.json', dict(cpu=subprocess.check_output(['lscpu'], text=True),
            gpu=subprocess.check_output(['nvidia-smi'], text=True), memory=Path('/proc/meminfo').read_text(),
            catboost_version=__import__('catboost').__version__, python=sys.version, cpu_count=os.cpu_count()))
    pool_train([(c, phase, ROUNDS) for phase in EARLY for c in CONFIGS])
    early = pd.concat([pd.read_csv(OUT/'curves'/f'{c}_{phase}.csv') for phase in EARLY for c in CONFIGS], ignore_index=True)
    csv(OUT/'early_scores.csv', early)
    table = ranking(early)
    csv(OUT/'parameter_ranking.csv', table.sort_values('mean_accuracy', ascending=False))
    selected = winners(table)
    selected.update(baseline=dict(config='base', rounds=250, id='base_n250'),
                    rounds_only=dict(config='base', rounds=3000, id='base_n3000'))
    selection = dict(roles=selected, selection_dates=EARLY, early_scores_hash=digest(OUT/'early_scores.csv'),
                     plan_hash=digest(OUT/'plan.json'), independent_unseen=False)
    path = OUT/'model_selection.json'
    if path.exists():
        assert read(path) == selection
    else:
        dump(path, selection)
    print('FROZEN_SELECTION', selection, flush=True)
    from evaluate26 import early_strategy
    early_strategy(selection)
    by_config = {}
    for row in selected.values():
        by_config.setdefault(row['config'], set()).add(row['rounds'])
    pool_train([(c, 'final', sorted(counts)) for c, counts in by_config.items()])
    from evaluate26 import evaluate_final
    evaluate_final(selection)
    records = [read(p) for p in sorted((OUT/'checkpoints').glob('*.json'))]
    csv(OUT/'resources.csv', pd.DataFrame([{k:v for k,v in r.items() if k != 'files'} for r in records]))
    dump(OUT/'complete.json', dict(completed=True, wall_seconds=time.monotonic()-start,
        training_paths=len(records), early_configurations=len(table), final_roles=selected, independent_unseen=False))


if __name__ == '__main__':
    main()
