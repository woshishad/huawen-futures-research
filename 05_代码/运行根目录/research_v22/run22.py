"""Time-forward side-space forecasts and preregistered entry-filter comparisons."""

from common22 import *
from prepare22 import prepare
from model22 import train
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from sklearn.metrics import mean_absolute_error, mean_pinball_loss, average_precision_score, roc_auc_score


def metrics(phase):
    f = forecasts(phase)
    labels = pd.read_parquet(OUT / "多空净空间标签.parquet").set_index("ts_ns").loc[f.ts_ns].reset_index()
    valid = eligible(f).to_numpy() & labels.resolved.to_numpy(bool)
    rows, gates = [], []
    scopes = [phase]+list(f.trade_date.unique()) if phase == "final" else [phase]
    for scope in scopes:
        mask = valid if scope == "final" else valid & f.trade_date.eq(scope).to_numpy()
        for task, cfg in TASKS.items():
            y, p = labels.loc[mask, cfg["target"]].to_numpy(), f.loc[mask, task].to_numpy()
            bundle = joblib.load(OUT / "models" / f"{task}_{phase}.joblib")
            baseline = np.full(len(y), bundle["baseline"])
            q = cfg["quantile"]
            row = dict(phase=phase, scope=scope, task=task, samples=len(y), mae=float(mean_absolute_error(y, p)),
                baseline_mae=float(mean_absolute_error(y, baseline)), rmse=float(np.sqrt(np.mean((y-p)**2))),
                baseline_rmse=float(np.sqrt(np.mean((y-baseline)**2))),
                quantile_coverage=float((y <= p).mean()) if q else None,
                pinball=float(mean_pinball_loss(y, p, alpha=q)) if q else None,
                baseline_pinball=float(mean_pinball_loss(y, baseline, alpha=q)) if q else None)
            if task.startswith("mfe"):
                opportunity = y > 0
                row.update(positive_rate=float(opportunity.mean()), event_ap=float(average_precision_score(opportunity, p)),
                    event_auc=float(roc_auc_score(opportunity, p)) if len(np.unique(opportunity)) > 1 else None)
            rows.append(row)
        for side, direction in (("long", "p_up"), ("short", "p_down")):
            for gate in ("direction", "predicted_amplitude", "mean_space", "upper_space", "upper_risk"):
                keep = mask & (f[direction].to_numpy() > .5)
                if gate == "predicted_amplitude":
                    keep &= f.predicted_range8.to_numpy() >= cost_ticks(f)+1
                if gate == "mean_space":
                    keep &= f[f"mfe_mean_{side}"].to_numpy() > 0
                if gate in ("upper_space", "upper_risk"):
                    keep &= f[f"mfe_q80_{side}"].to_numpy() >= 1
                if gate == "upper_risk":
                    keep &= f[f"mae_q80_{side}"].to_numpy() <= 10
                y = labels.loc[keep, f"mfe_net_{side}"]
                gates.append(dict(phase=phase, scope=scope, side=side, gate=gate, samples=int(keep.sum()),
                    positive_rate=float(y.gt(0).mean()) if len(y) else None,
                    actual_mean_mfe=float(y.mean()) if len(y) else None,
                    buffered_rate=float(y.ge(1).mean()) if len(y) else None,
                    stop_before_profit_avoided=float(labels.loc[keep, f"profit_before_stop_{side}"].mean()) if len(y) else None,
                    actual_mae_mean=float(labels.loc[keep, f"mae_net_{side}"].mean()) if len(y) else None))
    csv(OUT / f"预测指标_{phase}.csv", pd.DataFrame(rows))
    csv(OUT / f"多空过滤诊断_{phase}.csv", pd.DataFrame(gates))
    print("METRICS", phase, int(valid.sum()), flush=True)


def evaluate(phase):
    f = forecasts(phase)
    results, days, sides, coverage = [], [], [], []
    for entry in ENTRIES:
        original = pd.read_parquet(PRIOR20 / "signals" / f"{entry}_{phase}.parquet")
        for variant in VARIANTS:
            scores = apply_filter(original, f, variant)
            if variant in ("direction", "predicted_amplitude"):
                pd.testing.assert_frame_equal(scores, pd.read_parquet(PRIOR21 / "signals" / f"{entry}_{variant}_{phase}.parquet"))
            scores.to_parquet(OUT / "signals" / f"{entry}_{variant}_{phase}.parquet", index=False)
            candidate = eligible(scores) & scores[["pred_long", "pred_short"]].max(axis=1).gt(0)
            coverage.append(dict(entry=entry, variant=variant, phase=phase, candidates=int(candidate.sum()),
                long_candidates=int((candidate & scores.pred_long.ge(scores.pred_short)).sum()),
                short_candidates=int((candidate & scores.pred_short.gt(scores.pred_long)).sum())))
            for policy, settings in POLICIES.items():
                labels = pd.read_parquet(PRIOR20 / "outcomes" / f"{policy}.parquet")
                trades, audit = simulate(scores, settings, labels=labels)
                stem = f"{entry}_{variant}_{policy}_{phase}"
                csv(OUT / "trades" / f"{stem}.csv", trades)
                dump(OUT / "trades" / f"{stem}.json", audit)
                results.append(dict(entry=entry, variant=variant, policy=policy, phase=phase, **statistics(trades, audit)))
                for day in scores.trade_date.unique():
                    days.append(dict(entry=entry, variant=variant, policy=policy, phase=phase, date=day,
                        **statistics(trades[trades.trade_date.eq(day)], {})))
                for side, sign in (("long", 1), ("short", -1)):
                    subset = trades[trades.direction.eq(sign)]
                    sides.append(dict(entry=entry, variant=variant, policy=policy, phase=phase, side=side,
                        trades=len(subset), net_cny=float(subset.net_cny.sum()), wins=int(subset.net_cny.gt(0).sum())))
    for label, values in (("策略结果", results), ("逐日结果", days), ("多空结果", sides), ("信号覆盖", coverage)):
        csv(OUT / f"{label}_{phase}.csv", pd.DataFrame(values))
    frame = pd.DataFrame(results)
    print(frame.query("policy=='hold60'")[["entry", "variant", "trades", "net_cny", "mtm_drawdown"]].to_string(index=False), flush=True)
    return frame


def fit(phase):
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context("spawn")) as pool:
        for future in as_completed([pool.submit(train, task, phase) for task in TASKS]):
            future.result()


def main():
    prepare()
    for phase in (DATES[2], DATES[3]):
        fit(phase)
        metrics(phase)
    early = evaluate(DATES[3])
    allowed = early.entry.isin(["cat_positive", "stack_rules_positive"]) & early.variant.isin(["mean_space", "upper_space", "upper_risk"])
    candidates = early[allowed & early.trades.ge(3) & early.net_cny.gt(0) & early.unresolved_positions.eq(0)]
    candidates = candidates.sort_values(["utility", "entry", "variant", "policy"], ascending=[False, True, True, True])
    row = candidates.iloc[0] if len(candidates) else None
    selection = dict(entry=row.entry if row is not None else None, variant=row.variant if row is not None else None,
        policy=row.policy if row is not None else "cash", early_pass=row is not None,
        early_net=float(row.net_cny) if row is not None else None, independent_unseen=False, production_policy="cash")
    path = OUT / "frozen_selection.json"
    if path.exists():
        assert read(path) == selection
    else:
        dump(path, selection)
    print("SELECTION", selection, flush=True)
    fit("final")
    metrics("final")
    evaluate("final")
    records = [read(p) for p in sorted((OUT / "checkpoints").glob("*.json"))]
    csv(OUT / "资源与耗时.csv", pd.DataFrame([{k: v for k, v in r.items() if k != "files"} for r in records]))
    dump(OUT / "complete.json", dict(completed=True, model_bundles=len(records), strategy_replays=80, independent_unseen=False))


if __name__ == "__main__":
    main()
