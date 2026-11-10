"""Paired direction/volatility filters with short and longer execution policies."""

from common21 import *
from prepare21 import prepare
from model21 import train
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss, mean_absolute_error, average_precision_score, roc_auc_score


def forecasts(phase):
    direction = pd.read_parquet(OUT / "predictions" / f"direction_{phase}.parquet")
    amplitude = pd.read_parquet(OUT / "predictions" / f"range_{phase}.parquet")
    np.testing.assert_array_equal(direction.ts_ns, amplitude.ts_ns)
    direction["predicted_range8"] = amplitude.predicted_range8.to_numpy()
    return direction


def prediction_metrics(phase):
    scores = forecasts(phase)
    labels = pd.read_parquet(OUT / "方向振幅标签.parquet").set_index("ts_ns").loc[scores.ts_ns].reset_index()
    valid = eligible(scores).to_numpy() & labels.resolved.to_numpy(bool)
    dm = joblib.load(OUT / "models" / f"direction_{phase}.joblib")
    rm = joblib.load(OUT / "models" / f"range_{phase}.joblib")
    rows = []
    for scope in [phase]+list(scores.trade_date.unique()) if phase == "final" else [phase]:
        mask = valid if scope == "final" else valid & scores.trade_date.eq(scope).to_numpy()
        p = scores.loc[mask, ["p_down", "p_flat", "p_up"]].to_numpy()
        y = labels.direction[mask].to_numpy(int)
        actual = labels.range8[mask].to_numpy()
        predicted = scores.predicted_range8[mask].to_numpy()
        past = scores.past_range8[mask].to_numpy()
        cost = cost_ticks(scores.loc[mask])+1.
        large = actual >= cost
        gate = predicted >= cost
        confidence = p.max(axis=1) > .5
        row = dict(phase=phase, scope=scope, samples=int(mask.sum()), accuracy=float(accuracy_score(y, p.argmax(axis=1))),
            majority_accuracy=float(np.mean(y == np.argmax(dm["class_prior"]))), balanced_accuracy=float(balanced_accuracy_score(y, p.argmax(axis=1))),
            logloss=float(log_loss(y, p, labels=[0, 1, 2])),
            range_mae=float(mean_absolute_error(actual, predicted)), past_range_mae=float(mean_absolute_error(actual, past)),
            constant_range_mae=float(mean_absolute_error(actual, np.full(len(actual), rm["baseline_range"]))),
            range_rmse=float(np.sqrt(np.mean((actual-predicted)**2))),
            large_rate=float(large.mean()), large_ap=float(average_precision_score(large, predicted-cost)),
            large_auc=float(roc_auc_score(large, predicted-cost)), amplitude_gate=int(gate.sum()),
            gate_precision=float(large[gate].mean()) if gate.any() else None,
            gate_recall=float((gate & large).sum()/large.sum()) if large.any() else None,
            confident_samples=int(confidence.sum()), confident_accuracy=float((p.argmax(axis=1)[confidence] == y[confidence]).mean()) if confidence.any() else None)
        rows.append(row)
    csv(OUT / f"预测指标_{phase}.csv", pd.DataFrame(rows))
    print("METRICS", pd.DataFrame(rows).to_string(index=False), flush=True)


def evaluate(phase):
    f = forecasts(phase)
    records, daily, directions, coverage = [], [], [], []
    for entry in ENTRIES:
        base = pd.read_parquet(PREVIOUS / "signals" / f"{entry}_{phase}.parquet")
        for variant in VARIANTS:
            scores = apply_filter(base, f, variant)
            scores.to_parquet(OUT / "signals" / f"{entry}_{variant}_{phase}.parquet", index=False)
            mask = eligible(scores) & scores[["pred_long", "pred_short"]].max(axis=1).gt(0)
            coverage.append(dict(entry=entry, variant=variant, phase=phase, candidates=int(mask.sum()),
                long_candidates=int((mask & scores.pred_long.ge(scores.pred_short)).sum()), short_candidates=int((mask & scores.pred_short.gt(scores.pred_long)).sum())))
            for policy, settings in POLICIES.items():
                labels = pd.read_parquet(PREVIOUS / "outcomes" / f"{policy}.parquet")
                trades, audit = simulate(scores, settings, labels=labels)
                stem = f"{entry}_{variant}_{policy}_{phase}"
                csv(OUT / "trades" / f"{stem}.csv", trades)
                dump(OUT / "trades" / f"{stem}.json", audit)
                records.append(dict(entry=entry, variant=variant, policy=policy, phase=phase, **statistics(trades, audit)))
                for day in scores.trade_date.unique():
                    t = trades[trades.trade_date.eq(day)]
                    daily.append(dict(entry=entry, variant=variant, policy=policy, phase=phase, date=day, **statistics(t, {})))
                for side, sign in (("long", 1), ("short", -1)):
                    t = trades[trades.direction.eq(sign)]
                    directions.append(dict(entry=entry, variant=variant, policy=policy, phase=phase, side=side,
                        trades=len(t), net_cny=float(t.net_cny.sum()), wins=int(t.net_cny.gt(0).sum())))
    for label, rows in (("策略结果", records), ("逐日结果", daily), ("多空结果", directions), ("信号覆盖", coverage)):
        csv(OUT / f"{label}_{phase}.csv", pd.DataFrame(rows))
    result = pd.DataFrame(records)
    print(result.query("policy=='hold60'")[["entry", "variant", "trades", "net_cny", "mtm_drawdown"]].to_string(index=False), flush=True)
    return result


def fit_phase(phase):
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context("spawn")) as pool:
        for future in as_completed([pool.submit(train, task, phase) for task in ("direction", "range")]):
            print("COMPLETE", future.result()["task"], phase, flush=True)


def main():
    prepare()
    fit_phase(DATES[2])
    prediction_metrics(DATES[2])
    fit_phase(DATES[3])
    prediction_metrics(DATES[3])
    early = evaluate(DATES[3])
    active = early[early.variant.ne("base") & early.trades.ge(3) & early.net_cny.gt(0) & early.unresolved_positions.eq(0)]
    ordered = active.sort_values(["utility", "entry", "variant", "policy"], ascending=[False, True, True, True])
    candidate = ordered.iloc[0] if len(ordered) else None
    selection = dict(entry=candidate.entry if candidate is not None else None, variant=candidate.variant if candidate is not None else None,
                     policy=candidate.policy if candidate is not None else "cash", early_pass=candidate is not None,
                     early_net=float(candidate.net_cny) if candidate is not None else None, independent_unseen=False, production_policy="cash")
    path = OUT / "frozen_selection.json"
    if path.exists():
        assert read(path) == selection
    else:
        dump(path, selection)
    print("SELECTION", selection, flush=True)
    fit_phase("final")
    prediction_metrics("final")
    evaluate("final")
    records = [read(p) for p in sorted((OUT / "checkpoints").glob("*.json"))]
    csv(OUT / "资源与耗时.csv", pd.DataFrame([{k: v for k, v in r.items() if k != "files"} for r in records]))
    dump(OUT / "complete.json", dict(completed=True, model_bundles=len(records), strategy_replays=64, independent_unseen=False))


if __name__ == "__main__":
    main()
