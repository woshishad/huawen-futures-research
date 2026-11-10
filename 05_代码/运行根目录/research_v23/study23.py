"""Re-execute costs and distinguish exit changes from changed entry opportunities."""

from common23 import *
from audit20 import independent_replay, independent_one
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor, as_completed
from threadpoolctl import threadpool_limits
import multiprocessing


def stress_entry(entry):
    threadpool_limits(5)
    scores = pd.read_parquet(OUT / "signals" / f"{entry}_final.parquet")
    scores = scores[eligible(scores) & scores[["pred_long", "pred_short"]].max(axis=1).gt(0)]
    books = joblib.load(ROOT / OLD["books_path"])
    rows, checked = [], 0
    for policy, settings in POLICIES.items():
        for scenario, ex, fee in (("latency500ms", replace(EX, latency=.5), 0.),
                ("extra_tick_each_side", replace(EX, slip_ticks=EX.slip_ticks+1), 0.),
                ("extra_fee40", EX, 40.)):
            trades, audit = simulate(scores, settings, books=books, ex=ex, extra_fee=fee)
            stem = f"{entry}_{policy}_{scenario}"
            csv(OUT / "stress_trades" / f"{stem}.csv", trades)
            dump(OUT / "stress_trades" / f"{stem}.json", audit)
            if policy == "hold60":
                actual, other = independent_replay(scores, books, settings, ex, fee)
                assert other == audit and len(actual) == len(trades)
                if len(actual):
                    pd.testing.assert_frame_equal(actual, trades[actual.columns], check_dtype=False, atol=1e-7, rtol=1e-12)
                checked += 1
            rows.append(dict(entry=entry, policy=policy, scenario=scenario, **statistics(trades, audit)))
    return rows, checked


def diagnostics():
    results = pd.read_csv(OUT / "策略结果_final.csv").set_index(["entry", "policy"])
    books = joblib.load(ROOT / OLD["books_path"])
    fixed, holding, pairs, splits = [], [], [], []
    checks = 0
    for entry in ENTRIES:
        scores = pd.read_parquet(OUT / "signals" / f"{entry}_final.parquet").set_index("ts_ns", drop=False)
        base = pd.read_csv(OUT / "trades" / f"{entry}_hold60_final.csv")
        for policy, settings in POLICIES.items():
            actual = pd.read_csv(OUT / "trades" / f"{entry}_{policy}_final.csv")
            for scenario, extra in (("extra_tick_each_side", 2*TICK_VALUE), ("extra_fee40", 40.)):
                fixed.append(dict(entry=entry, policy=policy, scenario=scenario, trades=len(actual),
                    baseline_net=float(actual.net_cny.sum()), extra_cost_per_trade=extra,
                    frozen_fill_net=float(actual.net_cny.sum()-extra*len(actual))))
            holding.append(dict(entry=entry, policy=policy, trades=len(actual), held_gt8=int(actual.holding_seconds.gt(8).sum()),
                mean_seconds=float(actual.holding_seconds.mean()) if len(actual) else None,
                max_seconds=float(actual.holding_seconds.max()) if len(actual) else None,
                long_trades=int(actual.direction.eq(1).sum()), short_trades=int(actual.direction.eq(-1).sum()),
                stop=int(actual.exit_reason.eq("止损").sum()), take=int(actual.exit_reason.eq("止盈").sum()),
                trailing=int(actual.exit_reason.eq("移动止盈").sum()), timeout=int(actual.exit_reason.eq("到期").sum()),
                session_close=int(actual.exit_reason.eq("时段结束").sum())))
            values = []
            for old in base.itertuples(index=False):
                row = scores.loc[old.decision_ns]
                side = "long" if old.direction == 1 else "short"
                q = resolve(row, book_arrays(books[old.session_id]), side, settings)
                independent = independent_one(row, books[old.session_id], side, settings)
                assert q["filled"] and q["exit_ns"] is not None
                assert q["entry_ns"] == old.entry_ns and independent["exit_ns"] == q["exit_ns"]
                np.testing.assert_allclose(independent["net_cny"], q["net_cny"])
                checks += 1
                values.append(q["net_cny"])
                pairs.append(dict(entry=entry, policy=policy, decision_ns=old.decision_ns, side=side,
                    baseline_net=old.net_cny, repriced_net=q["net_cny"], baseline_exit_ns=old.exit_ns,
                    repriced_exit_ns=q["exit_ns"], baseline_reason=old.exit_reason, repriced_reason=q["reason"]))
            original_net, repriced, actual_net = float(base.net_cny.sum()), float(sum(values)), float(actual.net_cny.sum())
            splits.append(dict(entry=entry, policy=policy, baseline_trades=len(base), actual_trades=len(actual),
                baseline_net=original_net, fixed_entries_net=repriced, actual_net=actual_net,
                exit_change=repriced-original_net, changed_opportunity_and_risk=actual_net-repriced))
    for name, records in (("固定成交成本冲击", fixed), ("实际持仓与退出", holding), ("同入场退出配对", pairs), ("退出与入场变化分解", splits)):
        csv(OUT / f"{name}.csv", pd.DataFrame(records))
    dump(OUT / "配对核验.json", dict(passed=True, independent_side_replays=checks, baseline="hold60",
        meaning="fixed accepted entries repriced separately, may overlap; attribution only, not executable portfolio"))


def main():
    diagnostics()
    rows, checked = [], 0
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context("spawn")) as pool:
        for future in as_completed([pool.submit(stress_entry, entry) for entry in ENTRIES]):
            values, count = future.result()
            rows.extend(values); checked += count
    csv(OUT / "执行压力测试.csv", pd.DataFrame(rows).sort_values(["entry", "policy", "scenario"]))
    dump(OUT / "压力核验.json", dict(passed=True, scenario_replays=len(rows), independent_replays=checked))
    print("STRESS", len(rows), "INDEPENDENT", checked, flush=True)


if __name__ == "__main__":
    main()
