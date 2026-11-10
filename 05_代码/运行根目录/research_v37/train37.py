"""Fit net and profit models; calibrate only on a later historical block."""
from common37 import *
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.linear_model import LogisticRegression
import argparse
import time


def logit(p):
    p = np.clip(np.asarray(p), 1e-5, 1-1e-5)
    return np.log(p/(1-p))


def split(meta, labels, phase):
    past, future = FOLDS[phase]
    test = np.flatnonzero(meta.trade_date.isin(future))
    boundary = int(meta.ts_ns.iloc[test[0]])
    history = labels[labels.trade_date.isin(past) & labels.valid & (labels.last_ns+10*NS < boundary)].copy()
    cut = int(len(history)*.75)
    cal = history.iloc[cut:].copy(); cal_boundary = int(cal.ts_ns.iloc[0])
    fit = history.iloc[:cut]
    fit = fit[(fit.ts_ns+120*NS < cal_boundary) & (fit.last_ns+10*NS < cal_boundary)]
    assert len(fit) > 1000 and len(cal) > 500
    return fit, cal, test, boundary, cal_boundary


def rank_features(x, importance):
    sample = np.asarray(x[::max(1, len(x)//4000)], dtype=float)
    sd = sample.std(0); sample = (sample-sample.mean(0))/np.maximum(sd, 1e-9)
    corr = sample.T@sample/len(sample); selected = []
    for col in np.argsort(-importance):
        if sd[col] > 1e-9 and (not selected or abs(corr[col, selected]).max() < .97):
            selected.append(int(col))
        if len(selected) == 64:
            return selected
    raise AssertionError('Fewer than64 variable, nonredundant fit features')


def estimates(bundle, values):
    x = np.asarray(values[:, bundle['columns']])
    direct = bundle['reg'].predict(x)*100
    raw_p = bundle['clf'].predict_proba(x)
    calibrated_p = np.empty_like(raw_p)
    for j, model in enumerate(bundle['calibrators']):
        calibrated_p[:, j] = model.predict_proba(logit(raw_p[:, j]).reshape(-1, 1))[:, 1] if hasattr(model, 'predict_proba') else model
    raw_payoff = raw_p*bundle['gain']-(1-raw_p)*bundle['loss']
    cal_payoff = calibrated_p*bundle['gain']-(1-calibrated_p)*bundle['loss']
    return dict(direct_raw=direct, direct_cal=direct+bundle['correction'], payoff_raw=raw_payoff,
                payoff_cal=cal_payoff, profit_raw=raw_p, profit_cal=calibrated_p)


def fit_one(phase, model):
    stem = f'{model}_{phase}'; checkpoint = OUT / 'checkpoints' / f'{stem}.json'
    if checkpoint.exists():
        saved = read(checkpoint)
        assert saved['plan_hash'] == digest(OUT / 'plan.json')
        for name, h in saved['files'].items():
            assert digest(OUT / name) == h
        return
    started = time.monotonic(); meta, x, labels = load()
    fit, cal, test, boundary, cal_boundary = split(meta, labels, phase)
    fit_idx = fit.row_id.to_numpy(); cal_idx = cal.row_id.to_numpy()
    if model == 'full438':
        cols = list(range(438))
    else:
        cols = read(OUT / 'checkpoints' / f'features_{phase}.json')['columns']
    xf = np.asarray(x[np.ix_(fit_idx, cols)]); xc = np.asarray(x[np.ix_(cal_idx, cols)])
    yf = fit[TARGETS].to_numpy(float); yc = cal[TARGETS].to_numpy(float)
    wf = day_weights(meta.iloc[fit_idx]); wc = day_weights(meta.iloc[cal_idx])
    params = dict(CONFIGS[model], random_seed=SEED, border_count=64, thread_count=6,
                  verbose=False, allow_writing_files=False)
    print('FIT_START', stem, 'fit', len(fit), 'cal', len(cal), 'features', len(cols), flush=True)
    reg = CatBoostRegressor(loss_function='MultiRMSE', **params).fit(xf, yf/100, sample_weight=wf)
    if model == 'full438':
        selected = rank_features(xf, reg.feature_importances_)
        dump(OUT / 'checkpoints' / f'features_{phase}.json', dict(columns=selected,
             names=[FEATURES[i] for i in selected], fit_end=int(fit.last_ns.max()), calibration_start=cal_boundary))
    print('REG_FIT', stem, round(time.monotonic()-started, 1), flush=True)
    clf = CatBoostClassifier(loss_function='MultiLogloss', **params).fit(xf, (yf > 0).astype(int), sample_weight=wf)
    pc = clf.predict_proba(xc); calibrators = []; gains = []; losses = []
    for j in range(len(TARGETS)):
        y = (yc[:, j] > 0).astype(int)
        calibration = LogisticRegression(C=1., max_iter=500, random_state=SEED).fit(
            logit(pc[:, j]).reshape(-1, 1), y, sample_weight=wc) if len(np.unique(y)) == 2 else float(y.mean())
        calibrators.append(calibration)
        pos = yf[:, j] > 0
        gains.append(float(np.average(yf[pos, j], weights=wf[pos])) if pos.any() else 0.)
        losses.append(float(np.average(-yf[~pos, j], weights=wf[~pos])) if (~pos).any() else 0.)
    correction = np.average(yc-reg.predict(xc)*100, axis=0, weights=wc)
    bundle = dict(reg=reg, clf=clf, calibrators=calibrators, gain=np.array(gains), loss=np.array(losses),
        correction=correction, columns=cols, fit_rows=fit_idx, cal_rows=cal_idx, phase=phase,
        fit_label_end=int(fit.last_ns.max()), cal_start=cal_boundary,
        cal_label_end=int(cal.last_ns.max()), evaluation_start=boundary,
        plan_hash=digest(OUT / 'plan.json'), labels_hash=digest(OUT / 'labels.parquet'))
    outputs = estimates(bundle, np.asarray(x[test]))
    pred = meta.iloc[test].copy().reset_index(drop=True)
    for kind, values in outputs.items():
        for j, target in enumerate(TARGETS):
            pred[f'{kind}_{target}'] = values[:, j]
    model_path = OUT / 'models' / f'{stem}.joblib'; pred_path = OUT / 'predictions' / f'{stem}.parquet'
    joblib.dump(bundle, model_path); pred.to_parquet(pred_path, index=False)
    truth = labels[labels.trade_date.isin(FOLDS[phase][1]) & labels.valid]
    k = np.searchsorted(pred.ts_ns.to_numpy(), truth.ts_ns.to_numpy())
    np.testing.assert_array_equal(pred.ts_ns.iloc[k], truth.ts_ns)
    metrics = []
    for j, target in enumerate(TARGETS):
        y = truth[target].to_numpy(); constant = np.average(yf[:, j], weights=wf)
        for mode in ['direct', 'payoff']:
            est = outputs[f'{mode}_cal'][k, j]; raw = outputs[f'{mode}_raw'][k, j]
            metrics.append(dict(model=model, phase=phase, target=target, mode=mode, samples=len(y),
                rmse_cny=float(np.sqrt(np.mean((est-y)**2))), constant_rmse_cny=float(np.sqrt(np.mean((constant-y)**2))),
                mean_prediction=float(est.mean()), mean_actual=float(y.mean()),
                positive_both=int(((est > 0) & (raw > 0)).sum()),
                brier=float(np.mean((outputs['profit_cal'][k, j]-(y > 0))**2))))
    score_path = OUT / 'checkpoints' / f'{stem}_scores.csv'; csv(score_path, pd.DataFrame(metrics))
    result = dict(model=model, phase=phase, feature_count=len(cols), fit_rows=len(fit), calibration_rows=len(cal),
        fit_label_end=bundle['fit_label_end'], calibration_start=cal_boundary,
        calibration_label_end=bundle['cal_label_end'], evaluation_start=boundary,
        plan_hash=bundle['plan_hash'], seconds=time.monotonic()-started,
        files={str(p.relative_to(OUT)): digest(p) for p in [model_path, pred_path, score_path]})
    dump(checkpoint, result)
    print('TRAINED', stem, round(result['seconds'], 1), flush=True)


def main():
    p = argparse.ArgumentParser(); p.add_argument('phase', choices=['early', 'final']); args = p.parse_args()
    freeze()
    if args.phase == 'final':
        assert (OUT / 'selection.json').exists()
    for phase in PHASES[:2] if args.phase == 'early' else ['final']:
        for model in CONFIGS:
            fit_one(phase, model)


if __name__ == '__main__':
    main()
