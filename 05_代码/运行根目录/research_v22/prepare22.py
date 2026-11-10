"""Future excursion targets only; all input factors are frozen causal v21 inputs."""

from common22 import *


def measure(row, arrays, quality):
    times, bid, ask, bv, av = arrays
    t, delay = int(row.ts_ns), int(EX.latency*1e9)
    result = dict(ts_ns=t, resolved=False, filled=False, reason=str(quality.reason),
                  last_label_ns=int(quality.last_label_ns), entry_ns=None, exit_choices=0)
    for side in SIDES:
        result.update({f"mfe_net_{side}": np.nan, f"mae_net_{side}": np.nan,
                       f"profit_before_stop_{side}": -1})
    if not quality.resolved:
        return result
    e = int(np.searchsorted(times, t+delay, side="left" if delay else "right"))
    if e >= len(times) or times[e] > t+delay+int(EX.entry_timeout*1e9):
        return dict(result, reason="entry_timeout")
    if row.spread > EX.max_spread+1e-6 or row.close_ns-t <= 20_000_000_000:
        return dict(result, reason="known_entry_ineligible")
    if ask[e]-bid[e] > EX.max_spread or min(bv[e], av[e]) < 1:
        return dict(result, reason="entry_cancelled")
    result.update(filled=True, entry_ns=int(times[e]))
    # Enumerate hypothetical quote-time close decisions. Every close has latency,
    # and its actual quote must be <= t+8s. No after-horizon price can enter targets.
    end = int(np.searchsorted(times, t+8_000_000_000, side="right"))
    decision_times = times[e:end]
    exits = np.searchsorted(times, decision_times+delay, side="left" if delay else "right")
    exits = exits[(exits < end) & (exits > e)]
    if not len(exits):
        return dict(result, reason="no_delayed_exit_in_horizon")
    fee_ticks = sum(FEES.round_trip(row.trade_date, row.trade_date))/TICK_VALUE
    for side in SIDES:
        sign = 1 if side == "long" else -1
        opening = ask[e]+EX.slip_ticks if sign == 1 else bid[e]-EX.slip_ticks
        closing = bid[exits]-EX.slip_ticks if sign == 1 else ask[exits]+EX.slip_ticks
        net = sign*(closing-opening)-fee_ticks
        good, bad = np.flatnonzero(net >= 2), np.flatnonzero(net <= -10)
        first = bool(len(good) and (not len(bad) or good[0] < bad[0]))
        result.update({f"mfe_net_{side}": float(net.max()), f"mae_net_{side}": float(max(0., -net.min())),
                       f"profit_before_stop_{side}": int(first)})
    return dict(result, resolved=True, reason="resolved", exit_choices=int(len(np.unique(exits))))


def freeze():
    for folder in (SOURCE, OUT, DOC, LOG, OUT / "models", OUT / "predictions", OUT / "checkpoints",
                   OUT / "signals", OUT / "trades", OUT / "stress_trades"):
        folder.mkdir(parents=True, exist_ok=True)
    path = OUT / "plan.json"
    if path.exists():
        plan = read(path)
        for name, h in plan["code"].items():
            assert digest(SOURCE / name) == h, name
        for name, h in plan["inputs"].items():
            assert digest(WORKSPACE / name) == h, name
        return plan
    protected = dict(read(PRIOR21 / "plan.json")["protected"])
    manifest = PRIOR21 / "本轮最终清单.json"
    protected.update(read(manifest))
    protected[str(manifest.relative_to(WORKSPACE))] = digest(manifest)
    for name, h in protected.items():
        assert digest(WORKSPACE / name) == h, name
    inputs = [ROOT / OLD["books_path"], ROOT / "output_v15/factors.npy", ROOT / "output_v15/metadata.parquet",
              PRIOR21 / "方向振幅标签.parquet"]
    plan = dict(version="v22", label_seconds=8, folds=FOLDS, models=TASKS, parameters=PARAMS,
        features=FEATURES+["past_range8", "past_rv8"], entry_streams=ENTRIES, variants=VARIANTS, policies=POLICIES,
        label="conditional on valid observed entry: long ask+slip, short bid-slip; for quote-time exit decisions after entry, use first opposing quote after latency only if fill <= decision_t+8s; MFE signed max net ticks, MAE max(0,-min net ticks); costs already subtracted; extrema are retrospective oracles, not actual exits",
        quality="reuse v21 strict8s quote quality; future fill/label availability restricts only fitting and metrics, never eligibility or signals",
        training="same causal 440 inputs, day-balanced 1s first resolved anchors; no random split; label confirmation and decision+10s precede test boundary",
        gates=dict(direction="source preferred side and v21 P(direction)>.5", predicted_amplitude="same v21 direction+range gate",
             mean_space="direction and predicted signed mean MFE>0", upper_space="direction and predicted 80th percentile MFE>=1 net tick",
             upper_risk="upper_space and predicted 80th percentile MAE<=10 net ticks"),
        quantile_warning="upper quantile is opportunity screening, not positive expected strategy profit; separate quantiles do not specify a joint probability; no calibration claim",
        selection="on June18, only original positive-net sources and new filters, >=3 trades, positive net, no unresolved; rank utility then entry/variant/policy lexical; otherwise cash; freeze before final fit",
        stress=["latency500ms", "extra_tick_each_side", "extra_fee40"],
        resources=dict(workers=3, threads_per_worker=5, cpu_count=20, gpu="reuse frozen full60s GRU"),
        production_policy="cash", independent_unseen=False,
        code={p.name: digest(p) for p in SOURCE.glob("*.py")}, protected=protected,
        inputs={str(p.relative_to(WORKSPACE)): digest(p) for p in inputs})
    dump(path, plan)
    return plan


def prepare():
    freeze()
    if (OUT / "prepared.json").exists():
        for name, h in read(OUT / "prepared.json")["files"].items():
            assert digest(OUT / name) == h
        return
    b, _, ready = context()
    prior = pd.read_parquet(PRIOR21 / "方向振幅标签.parquet").set_index("ts_ns")
    books = joblib.load(ROOT / OLD["books_path"])
    records = []
    for sid, group in b.data.groupby("session_id", sort=False):
        arrays = book_arrays(books[sid])
        quality = prior.loc[group.ts_ns].reset_index()
        for row, q in zip(group[META].itertuples(index=False), quality.itertuples(index=False)):
            records.append(measure(row, arrays, q))
    labels = pd.DataFrame(records).set_index("ts_ns").loc[b.times].reset_index()
    for field in ("entry_ns", "last_label_ns"):
        # Explicit construction avoids nanosecond precision loss through float64.
        mapping = {r["ts_ns"]: r[field] for r in records}
        labels[field] = pd.array([mapping[int(t)] for t in b.times], dtype="Int64")
    labels.to_parquet(OUT / "多空净空间标签.parquet", index=False)
    quality_rows = []
    for day in DATES:
        mask = b.data.trade_date.eq(day).to_numpy() & ready & eligible(b.data).to_numpy()
        valid = mask & labels.resolved.to_numpy(bool)
        for side in SIDES:
            quality_rows.append(dict(date=day, side=side, eligible=int(mask.sum()), resolved=int(valid.sum()),
                positive_space=int((valid & labels[f"mfe_net_{side}"].gt(0)).sum()),
                buffered_space=int((valid & labels[f"mfe_net_{side}"].ge(1)).sum()),
                profit_before_stop=int((valid & labels[f"profit_before_stop_{side}"].eq(1)).sum()),
                mean_mfe=float(labels.loc[valid, f"mfe_net_{side}"].mean()),
                mean_mae=float(labels.loc[valid, f"mae_net_{side}"].mean())))
    csv(OUT / "数据与标签质量.csv", pd.DataFrame(quality_rows))
    dump(OUT / "prepared.json", dict(rows=len(labels), reason_counts=labels.reason.value_counts().to_dict(),
        files={name: digest(OUT / name) for name in ("多空净空间标签.parquet", "数据与标签质量.csv")}))
    print("PREPARED", labels.reason.value_counts().to_dict(), flush=True)


if __name__ == "__main__":
    prepare()
