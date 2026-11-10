"""Preregistered no-short-cost-gate experiment using already fitted forecasts."""

from common23 import *
from dataclasses import asdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from threadpoolctl import threadpool_limits
import multiprocessing
import time
import resource


def freeze():
    for folder in (OUT, DOC, LOG, OUT / "signals", OUT / "trades", OUT / "stress_trades", OUT / "checkpoints"):
        folder.mkdir(parents=True, exist_ok=True)
    path = OUT / "plan.json"
    if path.exists():
        p = read(path)
        for name, h in p["code"].items():
            assert digest(SOURCE / name) == h, name
        for name, h in p["inputs"].items():
            assert digest(WORKSPACE / name) == h, name
        return p
    protected = dict(read(PRIOR22 / "plan.json")["protected"])
    manifest = PRIOR22 / "本轮最终清单.json"
    protected.update(read(manifest))
    protected[str(manifest.relative_to(WORKSPACE))] = digest(manifest)
    for name, h in protected.items():
        assert digest(WORKSPACE / name) == h, name
    p = dict(version="v23", prediction_label_seconds=8, newly_trained_models=0, entries=ENTRIES, policies=POLICIES,
        phases=PHASES, primary_policy="hold60", sensitivity_policies=["hold30", "hold120", "trail60"],
        entry_definitions=dict(legacy_rules_direction="v21 positive8s rule fusion plus p(direction)>.5, control only",
            direction_only="p(up)>.5 long / p(down)>.5 short, no net return or excursion gate",
            direction_vol_q75="direction_only plus predicted8s range >= prior OOF day 75th percentile, no cost threshold",
            cat_rank99_direction="existing prior-calibrated CatBoost rank99 signal plus directional agreement; no absolute net>0 gate",
            gru_rank99_direction="existing prior-calibrated full60s GRU rank99 signal plus directional agreement; no absolute net>0 gate"),
        volatility_reference="June17 OOF predictions for June18, June18 OOF for final; first eligible row per session/second, no future label validity filter",
        labels="all frozen predictive models retain original 8s labels; no8s mandatory close, break-even or positive net space for new branches",
        execution=asdict(EX), fees=asdict(FEES),
        exit_policy="same-session deadlines decision+H capped at known session close-2s, latency and integer bid/ask/slip; stops/takes use executable net marks; no next-session quote borrowing",
        selection="June18 new-entry hold60 only: >=3 trades, net>0, no unresolved; rank net-.25*MTM DD then entry lexical; freeze before final evaluation; otherwise cash",
        stress=["latency500ms", "extra_tick_each_side", "extra_fee40"],
        resources=dict(workers=3, threads_per_worker=5, gpu="reuse existing full60s GRU scores"),
        independent_unseen=False, production_policy="cash",
        code={f.name: digest(f) for f in SOURCE.glob("*.py")}, protected=protected,
        inputs={str((ROOT / OLD["books_path"]).relative_to(WORKSPACE)): digest(ROOT / OLD["books_path"])})
    dump(path, p)
    return p


def prepare():
    freeze()
    if (OUT / "prepared.json").exists():
        for name, h in read(OUT / "prepared.json")["files"].items():
            assert digest(OUT / name) == h
        return
    references, coverage, files = [], [], []
    for phase in PHASES:
        f = forecasts21(phase)
        ref = forecasts21(DATES[2] if phase == DATES[3] else DATES[3])
        threshold = relative_threshold(ref, f)
        references.append(dict(phase=phase, **threshold))
        for entry in ENTRIES:
            source = None
            if entry == "legacy_rules_direction":
                source = pd.read_parquet(PRIOR20 / "signals" / f"stack_rules_positive_{phase}.parquet")
            elif entry in ("cat_rank99_direction", "gru_rank99_direction"):
                source = pd.read_parquet(PRIOR20 / "signals" / f"{entry.removesuffix('_direction')}_{phase}.parquet")
            signals = direction_signal(f, source, threshold["threshold"] if entry == "direction_vol_q75" else None)
            if entry in ("legacy_rules_direction", "gru_rank99_direction"):
                prior_name = "stack_rules_positive" if entry == "legacy_rules_direction" else "gru_rank99"
                pd.testing.assert_frame_equal(signals, pd.read_parquet(PRIOR21 / "signals" / f"{prior_name}_direction_{phase}.parquet"))
            name = f"signals/{entry}_{phase}.parquet"
            signals.to_parquet(OUT / name, index=False)
            files.append(name)
            valid = eligible(signals) & signals[["pred_long", "pred_short"]].max(axis=1).gt(0)
            coverage.append(dict(phase=phase, entry=entry, total_rows=len(signals), eligible=int(eligible(signals).sum()),
                candidates=int(valid.sum()), long_candidates=int((valid & signals.pred_long.ge(signals.pred_short)).sum()),
                short_candidates=int((valid & signals.pred_short.gt(signals.pred_long)).sum())))
    dump(OUT / "历史波动门槛.json", references)
    csv(OUT / "信号覆盖.csv", pd.DataFrame(coverage))
    files += ["历史波动门槛.json", "信号覆盖.csv"]
    dump(OUT / "prepared.json", dict(signal_streams=len(coverage), files={name: digest(OUT / name) for name in files}))
    print("PREPARED", references, flush=True)


def run_entry(entry, phase):
    threadpool_limits(5)
    start = time.monotonic()
    scores = pd.read_parquet(OUT / "signals" / f"{entry}_{phase}.parquet")
    scores = scores[eligible(scores) & scores[["pred_long", "pred_short"]].max(axis=1).gt(0)]
    books = joblib.load(ROOT / OLD["books_path"])
    results, daily, sides = [], [], []
    files = []
    for policy, settings in POLICIES.items():
        trades, audit = simulate(scores, settings, books=books)
        stem = f"{entry}_{policy}_{phase}"
        csv(OUT / "trades" / f"{stem}.csv", trades)
        dump(OUT / "trades" / f"{stem}.json", audit)
        files.extend([f"trades/{stem}.csv", f"trades/{stem}.json"])
        results.append(dict(phase=phase, entry=entry, policy=policy, **statistics(trades, audit)))
        for day in ([DATES[3]] if phase == DATES[3] else DATES[4:]):
            daily.append(dict(phase=phase, entry=entry, policy=policy, date=day, **statistics(trades[trades.trade_date.eq(day)], {})))
        for side, sign in (("long", 1), ("short", -1)):
            subset = trades[trades.direction.eq(sign)]
            sides.append(dict(phase=phase, entry=entry, policy=policy, side=side, trades=len(subset),
                net_cny=float(subset.net_cny.sum()), wins=int(subset.net_cny.gt(0).sum())))
    record = dict(entry=entry, phase=phase, seconds=time.monotonic()-start,
        rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
        plan_hash=digest(OUT / "plan.json"), files={f: digest(OUT / f) for f in files})
    dump(OUT / "checkpoints" / f"{entry}_{phase}.json", record)
    return results, daily, sides


def evaluate(phase):
    records, daily, sides = [], [], []
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context("spawn")) as pool:
        for future in as_completed([pool.submit(run_entry, entry, phase) for entry in ENTRIES]):
            a, b, c = future.result()
            records.extend(a); daily.extend(b); sides.extend(c)
    for name, values in (("策略结果", records), ("逐日结果", daily), ("多空结果", sides)):
        csv(OUT / f"{name}_{phase}.csv", pd.DataFrame(values).sort_values(["entry", "policy"]))
    result = pd.DataFrame(records)
    print(phase, result.query("policy=='hold60'")[["entry", "trades", "net_cny", "mtm_drawdown"]].to_string(index=False), flush=True)
    return result


def main():
    prepare()
    early = evaluate(DATES[3])
    candidates = early[early.entry.ne("legacy_rules_direction") & early.policy.eq("hold60") & early.trades.ge(3)
        & early.net_cny.gt(0) & early.unresolved_positions.eq(0)].sort_values(["utility", "entry"], ascending=[False, True])
    selected = candidates.iloc[0] if len(candidates) else None
    choice = dict(entry=selected.entry if selected is not None else None, policy="hold60" if selected is not None else "cash",
        early_pass=selected is not None, early_net=float(selected.net_cny) if selected is not None else None,
        independent_unseen=False, production_policy="cash")
    path = OUT / "frozen_selection.json"
    if path.exists():
        assert read(path) == choice
    else:
        dump(path, choice)
    print("SELECTION", choice, flush=True)
    evaluate("final")
    records = [read(p) for p in sorted((OUT / "checkpoints").glob("*.json"))]
    csv(OUT / "资源与耗时.csv", pd.DataFrame([{k: v for k, v in r.items() if k != "files"} for r in records]))
    dump(OUT / "complete.json", dict(completed=True, strategy_replays=40, newly_trained_models=0, independent_unseen=False))


if __name__ == "__main__":
    main()
