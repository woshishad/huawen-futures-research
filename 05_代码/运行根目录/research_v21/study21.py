"""Check if amplitude gating captures direction, profit, or simply fewer trades."""

from common21 import *
from run21 import forecasts
from audit20 import independent_replay
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing


def stress_one(entry):
    books = joblib.load(ROOT / OLD["books_path"])
    rows = []
    for variant in VARIANTS:
        scores = pd.read_parquet(OUT / "signals" / f"{entry}_{variant}_final.parquet")
        scores = scores[eligible(scores) & scores[["pred_long", "pred_short"]].max(axis=1).gt(0)]
        for policy, settings in POLICIES.items():
            for scenario, ex, fee in (("latency500ms", replace(EX, latency=.5), 0.),
                                       ("extra_tick_each_side", replace(EX, slip_ticks=EX.slip_ticks+1), 0.),
                                       ("extra_fee40", EX, 40.)):
                trades, audit = simulate(scores, settings, books=books, ex=ex, extra_fee=fee)
                stem = f"{entry}_{variant}_{policy}_{scenario}"
                csv(OUT / "stress_trades" / f"{stem}.csv", trades)
                dump(OUT / "stress_trades" / f"{stem}.json", audit)
                if variant == "predicted_amplitude":
                    actual, other = independent_replay(scores, books, settings, ex, fee)
                    assert other == audit and len(actual) == len(trades)
                    if len(actual):
                        pd.testing.assert_frame_equal(actual, trades[actual.columns], check_dtype=False, atol=1e-7, rtol=1e-12)
                rows.append(dict(entry=entry, variant=variant, policy=policy, scenario=scenario, **statistics(trades, audit)))
    return rows


def main():
    (OUT / "stress_trades").mkdir(exist_ok=True)
    scores = forecasts("final")
    lab = pd.read_parquet(OUT / "方向振幅标签.parquet").set_index("ts_ns").loc[scores.ts_ns].reset_index()
    valid = eligible(scores).to_numpy() & lab.resolved.to_numpy(bool)
    cost = cost_ticks(scores)+1.
    diagnostics, calibration = [], []
    for side, col, target in (("long", "p_up", 2), ("short", "p_down", 0)):
        p = scores[col].to_numpy()
        for low, high in ((0., .3), (.3, .5), (.5, .7), (.7, 1.000001)):
            mask = valid & (p >= low) & (p < high)
            if mask.any():
                calibration.append(dict(side=side, low=low, high=high, samples=int(mask.sum()),
                    predicted=float(p[mask].mean()), actual=float(lab.direction[mask].eq(target).mean())))
        for variant in VARIANTS:
            for day in DATES[4:]:
                mask = valid & scores.trade_date.eq(day).to_numpy()
                if variant != "base":
                    mask &= p > .5
                if variant in ("past_amplitude", "predicted_amplitude"):
                    field = "past_range8" if variant == "past_amplitude" else "predicted_range8"
                    mask &= scores[field].to_numpy() >= cost
                diagnostics.append(dict(side=side, variant=variant, date=day, samples=int(mask.sum()),
                    actual_direction_accuracy=float(lab.direction[mask].eq(target).mean()) if mask.any() else None,
                    actual_large_amplitude=float((lab.range8[mask].to_numpy() >= cost[mask]).mean()) if mask.any() else None,
                    predicted_range=float(scores.predicted_range8[mask].mean()) if mask.any() else None,
                    actual_range=float(lab.range8[mask].mean()) if mask.any() else None))
    csv(OUT / "方向置信度.csv", pd.DataFrame(calibration))
    csv(OUT / "方向与振幅条件诊断.csv", pd.DataFrame(diagnostics))
    retention = []
    for entry in ENTRIES:
        original = pd.read_parquet(OUT / "signals" / f"{entry}_base_final.parquet")
        f = scores.set_index("ts_ns").loc[original.ts_ns].reset_index()
        cand = eligible(original).to_numpy() & original[["pred_long", "pred_short"]].max(axis=1).gt(0).to_numpy()
        op = pd.read_parquet(PREVIOUS / "outcomes/hold60.parquet").set_index("ts_ns")
        for side, sign in (("long", 1), ("short", -1)):
            selected = cand & (original.pred_long.ge(original.pred_short).to_numpy() if side == "long" else original.pred_short.gt(original.pred_long).to_numpy())
            for variant in VARIANTS:
                filtered = pd.read_parquet(OUT / "signals" / f"{entry}_{variant}_final.parquet")
                retained = selected & filtered[f"pred_{side}"].gt(0).to_numpy()
                for keep, mask in ((True, retained), (False, selected & ~retained)):
                    y = op.loc[original.loc[mask, "ts_ns"], f"net_cny_{side}"]
                    retention.append(dict(entry=entry, side=side, variant=variant, retained=keep, candidates=int(mask.sum()),
                        actual_mean_net60=float(y.mean()) if len(y) else None, profit_rate60=float(y.gt(0).mean()) if len(y) else None,
                        unresolved=int(y.isna().sum()), predicted_range=float(f.loc[mask, "predicted_range8"].mean()) if mask.any() else None))
    csv(OUT / "保留与拒绝候选.csv", pd.DataFrame(retention))
    paths = []
    for variant in VARIANTS:
        f = scores.set_index("ts_ns")
        original = pd.read_csv(PREVIOUS / "trades/cat_positive_hold60_final.csv")
        for t in original.itertuples(index=False):
            s = f.loc[t.decision_ns]
            filtered = pd.read_parquet(OUT / "signals" / f"cat_positive_{variant}_final.parquet").set_index("ts_ns").loc[t.decision_ns]
            paths.append(dict(variant=variant, decision_ns=t.decision_ns, prior_net=t.net_cny,
                p_down=float(s.p_down), p_up=float(s.p_up), predicted_range=float(s.predicted_range8), past_range=float(s.past_range8),
                required_range=float(s.spread+2*EX.slip_ticks+sum(FEES.round_trip(t.trade_date,t.trade_date))/TICK_VALUE+1),
                kept=bool(filtered.pred_short > 0)))
    csv(OUT / "原盈利交易过滤检查.csv", pd.DataFrame(paths))
    rows = []
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context("spawn")) as pool:
        for future in as_completed([pool.submit(stress_one, entry) for entry in ENTRIES]):
            rows.extend(future.result())
    csv(OUT / "执行压力测试.csv", pd.DataFrame(rows).sort_values(["entry", "variant", "policy", "scenario"]))
    dump(OUT / "压力核验.json", dict(passed=True, scenario_replays=len(rows), independent_replays=24))
    print(pd.DataFrame(paths).to_string(index=False), flush=True)
    print("STRESS", len(rows), flush=True)


if __name__ == "__main__":
    main()
