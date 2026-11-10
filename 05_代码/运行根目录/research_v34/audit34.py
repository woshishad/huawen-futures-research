"""Reproduce saved models, forward choices and independent trade execution."""
from common34 import *
from trees34 import predict as tree_predict
from neural33 import predict as neural_predict
from trees33 import predict as baseline_predict
from evaluate34 import recipes, signals
from select34 import rank, select
from audit29 import replay
import torch
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing


def audit_model_trades(model, records):
    books = joblib.load(ROOT / OLD['books_path'])
    pred = pd.read_parquet(prediction_path(model, 'final'))
    registered = {r['id']: r for r in recipes()}
    trade_checks = 0
    for r in pd.DataFrame(records).itertuples(index=False):
        s = signals(pred, registered[r.id]); s = s[s[['pred_long', 'pred_short']].max(axis=1) > 0]
        ex, cost = scenarios(r.stress); actual, audit = replay(s, books, None, policy(), ex, cost)
        saved = pd.read_csv(OUT / 'trades' / f'{r.tag}.csv', dtype={'prediction_ns': 'Int64', 'confirmation_start_ns': 'Int64'})
        assert len(actual) == len(saved) == r.trades
        if len(actual):
            pd.testing.assert_frame_equal(actual, saved[actual.columns], check_dtype=False, atol=1e-7, rtol=1e-12)
            np.testing.assert_allclose(saved.fee_cny, cost.fee)
            np.testing.assert_allclose(saved.slippage_cny, cost.slippage)
            np.testing.assert_allclose(saved.trigger_ns-saved.decision_ns, 8e9)
        np.testing.assert_allclose(saved.net_cny.sum(), r.net_cny)
        assert audit == read(OUT / 'trades' / f'{r.tag}.json')['audit']
        trade_checks += len(saved)
    return dict(model=model, replays=len(records), trade_records=trade_checks)


def main():
    freeze(); assert read(OUT / 'pipeline_complete.json')['completed']
    assert re.search(r'Ran 3 tests', (LOG / 'test34.py_run.log').read_text())
    assert (LOG / 'test34.py_run.log').read_text().rstrip().endswith('OK')
    assert read(prior.OUT / 'audit.json')['passed']
    hashes = read(OUT / 'pipeline_complete.json')['selection_hashes']
    for n, h in hashes.items(): assert digest(OUT / n) == h
    torch.set_num_threads(2)
    meta, labels, full, factors = load(); index = pd.Index(meta.ts_ns)
    selection = read(OUT / 'model_selection.json')
    early = pd.read_csv(OUT / 'early_scores.csv')
    actual_roles = select(rank(early))
    saved_roles = pd.DataFrame(selection['roles'])
    pd.testing.assert_frame_equal(pd.DataFrame(actual_roles), saved_roles, check_exact=False, atol=1e-12, rtol=1e-12)
    assert set(selection['models']) == {r['model'] for r in actual_roles} | set(CONTROLS) | {c['id'] for c in BASELINES}
    print('SELECTION_REPRODUCED', len(selection['models']), flush=True)
    reproductions = []; resources = []; probes = []; neural_controls = []; prediction_files = 0
    for path in sorted((OUT / 'checkpoints').glob('*.json')):
        record = read(path); resources.append({k: v for k, v in record.items() if k != 'files'})
        assert record['plan_hash'] == digest(OUT / 'plan.json')
        for name, h in record['files'].items(): assert digest(OUT / name) == h, name
        bundle = joblib.load(OUT / 'models' / f'{path.stem}.joblib')
        train_rows, test, boundary = split(meta, labels, record['phase'])
        np.testing.assert_array_equal(bundle['train_rows'], train_rows)
        assert bundle['labels_last_ns'] + 10_000_000_000 < boundary
        if 'state' in bundle:
            inner, valid = inner_split(meta, labels, train_rows)
            np.testing.assert_array_equal(inner, bundle['inner_rows'])
            np.testing.assert_array_equal(valid, bundle['validation_rows'])
            sample_x = np.asarray(factors[meta.factor_row.to_numpy()[train_rows]], float)
            np.testing.assert_allclose(bundle['mean_features'], sample_x.mean(0), atol=1e-6, rtol=1e-6)
            del sample_x
            curves = pd.DataFrame(bundle['early_history'])
            assert 1 <= bundle['epochs'] <= bundle['config']['max_epochs']
            chosen_loss = curves.set_index('epoch').loc[bundle['epochs'], 'validation_loss']
            assert chosen_loss <= curves.validation_loss.min()+1.00001e-5
            configurations = [bundle['config']]
            if record['phase'] == 'final' and record['history_seconds'] > 0:
                probe_rows = test[np.linspace(0, len(test)-1, 201).astype(int)]
                complete = neural_predict(bundle, full, factors, meta, probe_rows)
                for keep in [0] + ([30] if record['history_seconds'] > 30 else []):
                    truncated = neural_predict(bundle, full, factors, meta, probe_rows, history_override=keep)
                    probes.append(dict(model=record['model'], original_seconds=record['history_seconds'],
                        retained_seconds=keep, rows=len(probe_rows),
                        mean_probability_change=float(abs(complete[:, :3]-truncated[:, :3]).mean()),
                        max_probability_change=float(abs(complete[:, :3]-truncated[:, :3]).max()),
                        direction_changed=int((complete[:, :3].argmax(1) != truncated[:, :3].argmax(1)).sum()),
                        mean_return_change_bps=float(abs(complete[:, 3:]-truncated[:, 3:]).mean())))
        else:
            configurations = [tree_config(bundle['config'], n) for n in record['counts']]
        for c in configurations:
            p = pd.read_parquet(prediction_path(c['id'], record['phase']))
            np.testing.assert_array_equal(p.ts_ns, meta.ts_ns.iloc[test])
            assert np.isfinite(p[OUTPUTS]).all().all()
            if 'state' in bundle and c['lr'] == .0006:
                old_bundle = joblib.load(prior.OUT / 'models' / f"{c['family']}_{record['phase']}.joblib")
                same_epoch = old_bundle['epochs'] == bundle['epochs']
                error = None
                if same_epoch:
                    old_pred = pd.read_parquet(prediction_path(c['family'], record['phase']))
                    np.testing.assert_array_equal(p.ts_ns, old_pred.ts_ns)
                    np.testing.assert_allclose(p[OUTPUTS], old_pred[OUTPUTS], atol=1e-4, rtol=1e-5)
                    error = float(abs(p[OUTPUTS].to_numpy()-old_pred[OUTPUTS].to_numpy()).max())
                neural_controls.append(dict(model=c['id'], phase=record['phase'], same_epoch=same_epoch,
                    old_epochs=old_bundle['epochs'], new_epochs=bundle['epochs'], max_abs_error=error))
                del old_bundle
            chosen = p.iloc[np.linspace(0, len(p)-1, 11).astype(int)]
            rows = index.get_indexer(chosen.ts_ns)
            if 'state' in bundle:
                pred = neural_predict(bundle, full, factors, meta, rows)
            else:
                pred = tree_predict(bundle, np.asarray(factors[meta.factor_row.to_numpy()[rows]]), c['rounds'])
            np.testing.assert_allclose(pred, chosen[OUTPUTS].to_numpy(), atol=1e-4, rtol=1e-5)
            sc = pd.read_csv(OUT / 'checkpoints' / f"{c['id']}_{record['phase']}_scores.csv")
            truth = labels.iloc[test]; valid = truth.direction_valid_8.to_numpy()
            accuracy = (p.loc[valid, OUTPUTS[:3]].to_numpy().argmax(1) == truth.direction_8.to_numpy()[valid]).mean()
            np.testing.assert_allclose(accuracy, sc.loc[sc.day.eq('all') & sc.target.eq('direction'), 'accuracy'].iloc[0], atol=1e-12)
            for side in SIDES:
                y = truth[f'return_{side}_bps'].to_numpy(); ok = np.isfinite(y)
                rmse = np.sqrt(np.mean((p[f'return_{side}_bps'].to_numpy()[ok]-y[ok])**2))
                np.testing.assert_allclose(rmse, sc.loc[sc.day.eq('all') & sc.target.eq(f'return_{side}'), 'rmse_bps'].iloc[0], atol=1e-12)
            reproductions.append(dict(model=c['id'], phase=record['phase'], rows=len(rows),
                max_abs_error=float(abs(pred-chosen[OUTPUTS].to_numpy()).max())))
            prediction_files += 1
        print('REPRODUCED', path.stem, flush=True)
    csv(OUT / 'model_reproduction.csv', pd.DataFrame(reproductions))
    csv(OUT / 'training_resources.csv', pd.DataFrame(resources))
    csv(OUT / 'history_dependence.csv', pd.DataFrame(probes))
    csv(OUT / 'neural_original_rate_controls.csv', pd.DataFrame(neural_controls))
    prefix_checks = []
    for phase in PHASES[:2]:
        for kind, base, model in [('cat', 'cat438_current', 'cat_d4_lr040_n300'),
                                  ('lgb', 'lgb438_current', 'lgb_d4_lr040_n220')]:
            a = pd.read_parquet(prediction_path(model, phase))
            b = pd.read_parquet(prediction_path(base, phase))
            np.testing.assert_array_equal(a.ts_ns, b.ts_ns)
            np.testing.assert_allclose(a[OUTPUTS], b[OUTPUTS], atol=1e-10, rtol=1e-10)
            prefix_checks.append(dict(phase=phase, model=model, baseline=base, rows=len(a),
                                      max_abs_error=float(abs(a[OUTPUTS].to_numpy()-b[OUTPUTS].to_numpy()).max())))
    csv(OUT / 'baseline_prefix_reproduction.csv', pd.DataFrame(prefix_checks))
    for base in BASELINES:
        for phase in PHASES:
            r = read(prior.OUT / 'checkpoints' / f"{base['id']}_{phase}.json")
            for n, h in r['files'].items(): assert digest(prior.OUT / n) == h
    final = pd.read_csv(OUT / 'strategies_final.csv'); trade_checks = 0; replay_records = []
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context('spawn')) as pool:
        tasks = [pool.submit(audit_model_trades, model, g.to_dict('records')) for model, g in final.groupby('model')]
        for task in as_completed(tasks):
            r = task.result(); trade_checks += r['trade_records']; replay_records.append(r)
            print('REPLAY_AUDIT', r, flush=True)
    csv(OUT / 'independent_replays.csv', pd.DataFrame(replay_records))
    ledger = 0
    for p in (OUT / 'trades').glob('*.csv'):
        t = pd.read_csv(p)[['net_cny', 'gross_cny', 'fee_cny', 'slippage_cny']].to_numpy(float)
        np.testing.assert_allclose(t[:, 0], t[:, 1]-t[:, 2]-t[:, 3]); ledger += 1
    # Original models must produce exactly the same baseline trades as v33.
    old = pd.read_csv(prior.OUT / 'strategies_final.csv')
    baseline = final[final.model.isin([c['id'] for c in BASELINES]) & final.stress.eq('base')]
    old = old[old.stress.eq('base')].set_index('id')
    for r in baseline.itertuples(index=False):
        assert r.trades == old.loc[r.id, 'trades']
        np.testing.assert_allclose(r.net_cny, old.loc[r.id, 'net_cny'])
    result = dict(passed=True, focused_tests=3, inherited_v33_audit=True,
        new_model_packages=len(resources), prediction_files_reproduced=prediction_files,
        baseline_prefix_checks=len(prefix_checks), unchanged_baseline_strategies=len(baseline),
        max_prediction_error=max(r['max_abs_error'] for r in reproductions),
        independent_final_replays=len(final), independent_trade_records=trade_checks,
        cash_ledger_files=ledger, history_probe_comparisons=len(probes), early_model_selection_reproduced=True,
        same_v33_training_and_test_rows=True, labels_features_unchanged=True,
        selection_unchanged=True, independent_unseen=False)
    dump(OUT / 'audit.json', result); print('AUDIT_PASSED', result, flush=True)


if __name__ == '__main__': main()
