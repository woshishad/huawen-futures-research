"""Freeze entry and exit contrasts before evaluating any longer policy."""

from common20 import *
from execution20 import outcomes, simulate
from dataclasses import asdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from threadpoolctl import threadpool_limits
import multiprocessing
import time
import resource
import os


def freeze():
    for folder in (OUT, DOC, LOG, OUT / "signals", OUT / "outcomes", OUT / "trades", OUT / "checkpoints"):
        folder.mkdir(parents=True, exist_ok=True)
    path = OUT / "plan.json"
    if path.exists():
        plan = read(path)
        for name, h in plan["code"].items():
            assert digest(SOURCE / name) == h, name
        for name, h in plan["inputs"].items():
            assert digest(WORKSPACE / name) == h, name
        return plan
    protected = dict(read(PREVIOUS / "plan.json")["protected"])
    manifest = PREVIOUS / "本轮最终清单.json"
    protected.update(read(manifest))
    protected[str(manifest.relative_to(WORKSPACE))] = digest(manifest)
    for name, h in protected.items():
        assert digest(WORKSPACE / name) == h, name
    inputs = [ROOT / OLD["books_path"]]
    plan = dict(version="v20", prediction_label_seconds=8, retrain_models=False, policies=POLICIES, entries=ENTRIES,
        phases=[DATES[3], "final"], early_date=DATES[3], final_dates=DATES[4:],
        entry_positive="preserve old 8s net>0 gates as diagnostic signals, not a forecast of longer returns",
        entry_rank="historical mid-percentile>99% per direction; greater percentile wins, exact tie long; no test-day ranks; no assertion of positive expected return",
        rank_references="Cat/GRU previous-day OOF scores; C_direct/D_ev their current frozen bundle historical calibration rows; first eligible row per session/second",
        rank_fields={name: "pred" if name == "C_direct" else "event" for name in RANK_MODELS},
        resolution="only future quotes determine policy outcomes; never use outcomes or fill flags to filter entry signals",
        session_policy="same known 20s no-entry guard for all policies; exit deadline min(decision+H, scheduled session close-2s); no cross-session quotes; unresolved positions stop replay",
        selection="after June18, freeze one active pair with >=3 trades and max(net-.25*MTM drawdown); deterministic entry/policy tie break; if net<=0, cash; final table is diagnostic",
        comparison="same H8 accepted entries independently repriced for each H, hypothetical overlapping positions only as diagnostic; real strategies enforce one position",
        stress=["latency500ms", "extra_tick_each_side", "extra_fee40"],
        promotion="not deployable from reused dates; production cash; report selected early candidate separately from final hindsight best",
        execution=asdict(EX), fees=asdict(FEES), independent_unseen=False, production_policy="cash",
        resources=dict(workers=3, threads_per_worker=5, cpu_count=os.cpu_count(), gpu="reuse frozen 8s CatBoost/full60s GRU and fusion predictions"),
        code={p.name: digest(p) for p in SOURCE.glob("*.py")}, protected=protected,
        inputs={str(p.relative_to(WORKSPACE)): digest(p) for p in inputs})
    dump(path, plan)
    return plan


def prepare():
    freeze()
    path = OUT / "prepared.json"
    if path.exists():
        for name, h in read(path)["files"].items():
            assert digest(OUT / name) == h, name
        return
    frame = load_frame()
    references, candidates, files, quality = [], [], [], []
    for phase in (DATES[3], "final"):
        for name in MODELS:
            source = predictions19(name, phase, frame)
            assert source.ts_ns.is_unique and source.ts_ns.is_monotonic_increasing
            assert np.isfinite(source[["pred_long", "pred_short", "event_long", "event_short"]]).all().all()
            for gate in ("positive", "rank99"):
                if gate == "rank99" and name not in RANK_MODELS:
                    continue
                if gate == "positive":
                    signal = source[META+["pred_long", "pred_short"]].copy()
                else:
                    reference = reference_scores(name, phase, frame)
                    if name in ("cat", "gru"):
                        for side in SIDES:
                            reference[f"event_{side}"] = reference.p_fill*reference[f"p_{side}"]
                    signal, info = rank_signals(source, reference, "pred" if name == "C_direct" else "event")
                    references.append(dict(model=name, phase=phase, **info))
                target = f"signals/{name}_{gate}_{phase}.parquet"
                signal.to_parquet(OUT / target, index=False)
                files.append(target)
                mask = eligible(signal) & signal[["pred_long", "pred_short"]].max(axis=1).gt(0)
                candidates.append(signal.loc[mask, META])
                quality.append(dict(entry=f"{name}_{gate}", phase=phase, rows=len(signal), signals=int(mask.sum()),
                    long_candidates=int((mask & signal.pred_long.ge(signal.pred_short)).sum()),
                    short_candidates=int((mask & signal.pred_short.gt(signal.pred_long)).sum())))
    candidate = pd.concat(candidates, ignore_index=True).drop_duplicates("ts_ns").sort_values("ts_ns").reset_index(drop=True)
    candidate.to_parquet(OUT / "候选时点.parquet", index=False)
    dump(OUT / "历史入场门槛.json", references)
    csv(OUT / "信号覆盖.csv", pd.DataFrame(quality))
    files += ["候选时点.parquet", "历史入场门槛.json", "信号覆盖.csv"]
    dump(path, dict(candidate_rows=len(candidate), signal_streams=len(quality), files={name: digest(OUT / name) for name in files},
                   note="candidate selection depends only on frozen historical thresholds and currently available model scores"))
    print("PREPARED", len(candidate), "candidate points", flush=True)


def build_outcomes(policy):
    threadpool_limits(5)
    start = time.monotonic()
    path = OUT / "checkpoints" / f"{policy}.json"
    if path.exists():
        record = read(path)
        assert record["plan_hash"] == digest(OUT / "plan.json")
        assert digest(OUT / record["file"]) == record["hash"]
        return record
    candidate = pd.read_parquet(OUT / "候选时点.parquet")
    books = joblib.load(ROOT / OLD["books_path"])
    result = outcomes(candidate, books, POLICIES[policy])
    target = f"outcomes/{policy}.parquet"
    result.to_parquet(OUT / target, index=False)
    record = dict(policy=policy, seconds=time.monotonic()-start, rows=len(result),
                  rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
                  plan_hash=digest(OUT / "plan.json"), file=target, hash=digest(OUT / target))
    dump(path, record)
    print("OUTCOMES", policy, f"{record['seconds']:.1f}s", flush=True)
    return record


def evaluate(phase):
    records, daily, sides, exits, paired = [], [], [], [], []
    for entry, config in ENTRIES.items():
        scores = pd.read_parquet(OUT / "signals" / f"{entry}_{phase}.parquet")
        baseline_entries = None
        for policy, settings in POLICIES.items():
            labels = pd.read_parquet(OUT / "outcomes" / f"{policy}.parquet")
            trades, audit = simulate(scores, settings, labels=labels)
            stem = f"{entry}_{policy}_{phase}"
            csv(OUT / "trades" / f"{stem}.csv", trades)
            dump(OUT / "trades" / f"{stem}.json", audit)
            record = dict(entry=entry, model=config["model"], gate=config["gate"], policy=policy, phase=phase,
                          **statistics(trades, audit), average_holding=float(trades.holding_seconds.mean()) if len(trades) else None,
                          max_holding=float(trades.holding_seconds.max()) if len(trades) else None,
                          over8=int(trades.decision_to_exit_seconds.gt(8.1).sum()),
                          over10=int(trades.decision_to_exit_seconds.gt(10).sum()),
                          session_clipped=int(trades.session_clipped.sum()),
                          long_gap_trades=int(trades.max_quote_gap.gt(5).sum()))
            records.append(record)
            for day in scores.trade_date.unique():
                group = trades[trades.trade_date.eq(day)]
                daily.append(dict(entry=entry, policy=policy, phase=phase, date=day, **statistics(group, {})))
            for side, sign in (("long", 1), ("short", -1)):
                group = trades[trades.direction.eq(sign)]
                sides.append(dict(entry=entry, policy=policy, phase=phase, side=side, trades=len(group), net_cny=float(group.net_cny.sum()),
                                  wins=int(group.net_cny.gt(0).sum())))
            for reason, group in trades.groupby("exit_reason", sort=True):
                exits.append(dict(entry=entry, policy=policy, phase=phase, reason=reason, trades=len(group),
                                  net_cny=float(group.net_cny.sum()), mean_holding=float(group.holding_seconds.mean())))
            if policy == "hold8":
                baseline_entries = trades
            if len(baseline_entries):
                indexed = labels.set_index("ts_ns")
                for old in baseline_entries.itertuples(index=False):
                    side = "long" if old.direction == 1 else "short"
                    lab = indexed.loc[old.decision_ns]
                    paired.append(dict(entry=entry, policy=policy, phase=phase, date=old.trade_date,
                        decision_ns=old.decision_ns, direction=old.direction, baseline_net=old.net_cny,
                        repriced_net=lab[f"net_cny_{side}"], repriced_exit_ns=int(lab[f"exit_ns_{side}"]) if pd.notna(lab[f"exit_ns_{side}"]) else None,
                        reason=lab[f"reason_{side}"], baseline_reason=old.exit_reason))
    for label, table in (("策略结果", records), ("逐日结果", daily), ("多空结果", sides), ("退出归因", exits), ("同入场配对", paired)):
        csv(OUT / f"{label}_{phase}.csv", pd.DataFrame(table))
    table = pd.DataFrame(records)
    print(table[["entry", "policy", "trades", "net_cny", "average_holding"]].to_string(index=False), flush=True)
    return table


def main():
    prepare()
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context("spawn")) as pool:
        for future in as_completed([pool.submit(build_outcomes, policy) for policy in POLICIES]):
            print("DONE", future.result()["policy"], flush=True)
    early = evaluate(DATES[3])
    active = early[early.trades.ge(3) & early.unresolved_positions.eq(0)].sort_values(["utility", "entry", "policy"], ascending=[False, True, True])
    chosen = active.iloc[0] if len(active) else None
    selection = dict(entry=chosen.entry if chosen is not None else None, policy=chosen.policy if chosen is not None else None,
                     early_net=float(chosen.net_cny) if chosen is not None else None,
                     early_utility=float(chosen.utility) if chosen is not None else None,
                     early_pass=bool(chosen is not None and chosen.net_cny > 0), production_policy="cash", independent_unseen=False)
    path = OUT / "frozen_selection.json"
    if path.exists():
        assert read(path) == selection
    else:
        dump(path, selection)
    print("FROZEN_SELECTION", selection, flush=True)
    evaluate("final")
    csv(OUT / "资源与耗时.csv", pd.DataFrame([read(p) for p in sorted((OUT / "checkpoints").glob("*.json"))]))
    dump(OUT / "complete.json", dict(completed=True, strategy_replays=120, policy_outcomes=6, new_models=0, independent_unseen=False))


if __name__ == "__main__":
    main()
