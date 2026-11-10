"""Compute past inputs and strict-eight-second forward labels separately."""

from common21 import *
from dataclasses import asdict
import os


def quote_targets(times, bid, ask, index):
    t = int(times[index])
    left = int(np.searchsorted(times, t-8_000_000_000, side="left"))
    past = (bid[left:index+1]+ask[left:index+1])/2.
    result = dict(past_range8=float(np.ptp(past)), past_rv8=float(np.sqrt(np.square(np.diff(past)).sum())),
                  resolved=False, range8=np.nan, rv8=np.nan, delta8=np.nan, direction=-1,
                  last_label_ns=t+8_000_000_000, reason="missing_end")
    end = int(np.searchsorted(times, t+8_000_000_000, side="right"))-1
    confirm = int(np.searchsorted(times, t+8_000_000_000, side="left"))
    if confirm >= len(times) or end <= index:
        return result
    result["last_label_ns"] = int(times[confirm])
    if times[confirm] > t+10_000_000_000 or times[end] < t+7_000_000_000:
        return dict(result, reason="stale_end")
    if np.diff(times[index:confirm+1]).max() > 2_000_000_000:
        return dict(result, reason="quote_gap")
    path = (bid[index:end+1]+ask[index:end+1])/2.
    change = float(path[-1]-path[0])
    return dict(result, resolved=True, range8=float(np.ptp(path)), rv8=float(np.sqrt(np.square(np.diff(path)).sum())),
                delta8=change, direction=2 if change >= 1. else 0 if change <= -1. else 1, reason="resolved")


def freeze():
    for folder in (OUT, DOC, LOG, OUT / "models", OUT / "predictions", OUT / "checkpoints", OUT / "signals", OUT / "trades"):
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
    inputs = [ROOT / OLD["books_path"], ROOT / "output_v15/factors.npy", ROOT / "output_v15/metadata.parquet"]
    plan = dict(version="v21", label_seconds=8, folds=FOLDS, models=["direction", "range"], parameters=PARAMS,
        features=FEATURES+["past_range8", "past_rv8"],
        labels="mid used only to measure direction/range/realized variation: direction last observed <=t+8 minus current (>=1 tick up, <=-1 down, else flat); range max-min over [t,t+8]",
        quality="exact current quote, endpoint <=1s stale, confirmation quote at>=8s within2s, no gaps>2s until confirmation; invalid labels excluded only for fitting/evaluation, never used for signal eligibility",
        training="common full60/full120 historical factor domain; first eligible resolved anchor/session/1s; day-balanced weights; all label confirmations before test boundary plus10s purge",
        prediction="CatBoost multiclass and nonnegative-clipped range regression; original 8s return/profit scores and full60s GRU unchanged; no probability calibration claimed",
        direction_gate="P(up)>0.5 long or P(down)>0.5 short; no direction overrides of the source signal",
        amplitude_gate="predicted eight-second peak-to-trough range >= current spread + two-sided extra slippage + round-trip fee in ticks +1 tick buffer",
        variants=VARIANTS, entries=ENTRIES, policies=POLICIES,
        comparison="base vs direction; direction vs direction+past range; direction vs direction+predicted range; no gate threshold search; range is not attainable directional profit",
        selection="use June18 >=3 trades and positive net, maximize net-.25*MTM drawdown then entry/variant/policy lexical; otherwise cash; freeze before final fit",
        stress=["latency500ms", "extra_tick_each_side", "extra_fee40"],
        fees=asdict(FEES), execution=asdict(EX), production_policy="cash", independent_unseen=False,
        resources=dict(workers=3, threads_per_worker=5, cpu_count=os.cpu_count(), gpu="reuse frozen full60s GRU; new small trees on CPU"),
        code={p.name: digest(p) for p in SOURCE.glob("*.py")}, protected=protected,
        inputs={str(p.relative_to(WORKSPACE)): digest(p) for p in inputs})
    dump(path, plan)
    return plan


def prepare():
    freeze()
    path = OUT / "prepared.json"
    if path.exists():
        for name, h in read(path)["files"].items():
            assert digest(OUT / name) == h
        return
    builder, _, ready = context()
    books = joblib.load(ROOT / OLD["books_path"])
    records = []
    for sid, group in builder.data.groupby("session_id", sort=False):
        times, bid, ask, _, _ = book_arrays(books[sid])
        indices = pd.Index(times).get_indexer(group.ts_ns)
        assert (indices >= 0).all()
        # Avoid repeatedly allocating full-session mid arrays for each anchor.
        for row, ix in zip(group.itertuples(index=False), indices):
            values = quote_targets(times, bid, ask, int(ix))
            records.append(dict(ts_ns=int(row.ts_ns), **values))
    labels = pd.DataFrame(records).set_index("ts_ns").loc[builder.data.ts_ns].reset_index()
    labels["last_label_ns"] = pd.array(labels.last_label_ns, dtype="Int64")
    labels.to_parquet(OUT / "方向振幅标签.parquet", index=False)
    quality = []
    for day in DATES:
        mask = builder.data.trade_date.eq(day).to_numpy() & ready & eligible(builder.data).to_numpy()
        valid = mask & labels.resolved.to_numpy(bool)
        costs = cost_ticks(builder.data.loc[valid])
        quality.append(dict(date=day, eligible=int(mask.sum()), resolved=int(valid.sum()),
            invalid=int((mask & ~labels.resolved.to_numpy()).sum()), up=int((valid & labels.direction.eq(2)).sum()),
            down=int((valid & labels.direction.eq(0)).sum()), flat=int((valid & labels.direction.eq(1)).sum()),
            mean_range=float(labels.range8[valid].mean()), large_range=int((labels.range8[valid].to_numpy() >= costs+1).sum())))
    csv(OUT / "数据与标签质量.csv", pd.DataFrame(quality))
    dump(path, dict(rows=len(labels), finite_past_inputs=bool(np.isfinite(labels[["past_range8", "past_rv8"]]).all().all()),
         label_invalid_reasons=labels.reason.value_counts().to_dict(),
         files={name: digest(OUT / name) for name in ("方向振幅标签.parquet", "数据与标签质量.csv")}))
    print("PREPARED", len(labels), labels.reason.value_counts().to_dict(), flush=True)


if __name__ == "__main__":
    prepare()
