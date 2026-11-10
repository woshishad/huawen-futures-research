"""Separate exit repricing from changed opportunity consumption and risk blocks."""

from common20 import *
from execution20 import simulate
from audit20 import independent_replay
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from threadpoolctl import threadpool_limits


def stress_entry(entry):
    threadpool_limits(5)
    scores = pd.read_parquet(OUT / "signals" / f"{entry}_final.parquet")
    scores = scores[eligible(scores) & scores[["pred_long", "pred_short"]].max(axis=1).gt(0)].copy()
    books = joblib.load(ROOT / OLD["books_path"])
    records, checked = [], 0
    selected = read(OUT / "frozen_selection.json")
    for policy, settings in POLICIES.items():
        for case, ex, fee in (("latency500ms", replace(EX, latency=.5), 0.),
                               ("extra_tick_each_side", replace(EX, slip_ticks=EX.slip_ticks+1), 0.),
                               ("extra_fee40", EX, 40.)):
            trades, audit = simulate(scores, settings, books=books, ex=ex, extra_fee=fee)
            stem = f"{entry}_{policy}_{case}"
            csv(OUT / "stress_trades" / f"{stem}.csv", trades)
            dump(OUT / "stress_trades" / f"{stem}.json", audit)
            if entry == "cat_positive" or (entry == selected["entry"] and policy == selected["policy"]):
                actual, independent = independent_replay(scores, books, settings, ex, fee)
                assert independent == audit and len(actual) == len(trades)
                if len(actual):
                    pd.testing.assert_frame_equal(actual, trades[actual.columns], check_dtype=False, atol=1e-7, rtol=1e-12)
                checked += 1
            records.append(dict(entry=entry, policy=policy, scenario=case, **statistics(trades, audit)))
    return records, checked


def main():
    (OUT / "stress_trades").mkdir(exist_ok=True)
    result = pd.read_csv(OUT / "策略结果_final.csv").set_index(["entry", "policy"])
    paired = pd.read_csv(OUT / "同入场配对_final.csv")
    summary = []
    for (entry, policy), group in paired.groupby(["entry", "policy"], sort=True):
        old, actual = result.loc[(entry, "hold8")], result.loc[(entry, policy)]
        baseline = float(group.baseline_net.sum())
        counterfactual = float(group.repriced_net.sum())
        summary.append(dict(entry=entry, policy=policy, baseline_trades=int(old.trades), actual_trades=int(actual.trades),
            baseline_net=baseline, fixed_entries_net=counterfactual, actual_net=float(actual.net_cny),
            exit_change_cny=counterfactual-baseline, remaining_entry_risk_change_cny=float(actual.net_cny)-counterfactual,
            losing_to_winning=int((group.baseline_net.le(0) & group.repriced_net.gt(0)).sum()),
            winning_to_losing=int((group.baseline_net.gt(0) & group.repriced_net.le(0)).sum()),
            improved_entries=int((group.repriced_net > group.baseline_net+1e-7).sum()),
            worsened_entries=int((group.repriced_net < group.baseline_net-1e-7).sum()),
            changed_exit_reason=int(group.reason.ne(group.baseline_reason).sum())))
    csv(OUT / "同入场与完整策略分解.csv", pd.DataFrame(summary))
    candidate = pd.read_parquet(OUT / "候选时点.parquet")
    label_stats = []
    for policy in POLICIES:
        labels = pd.read_parquet(OUT / "outcomes" / f"{policy}.parquet")
        np.testing.assert_array_equal(labels.ts_ns, candidate.ts_ns)
        for day in candidate.trade_date.unique():
            for side in SIDES:
                valid = candidate.trade_date.eq(day) & labels[f"net_cny_{side}"].notna()
                y = labels.loc[valid, f"net_cny_{side}"]
                label_stats.append(dict(policy=policy, date=day, side=side, candidates=int(valid.sum()),
                    filled=int(labels.loc[valid, f"filled_{side}"].sum()), profitable=int(y.gt(0).sum()),
                    profit_rate=float(y.gt(0).mean()), mean_net=float(y.mean())))
    csv(OUT / "候选域持仓结果.csv", pd.DataFrame(label_stats))
    fixed_cost = []
    for entry in ENTRIES:
        for policy in POLICIES:
            trades = pd.read_csv(OUT / "trades" / f"{entry}_{policy}_final.csv")
            for case, extra in (("extra_tick_each_side", 2*TICK_VALUE), ("extra_fee40", 40.)):
                fixed_cost.append(dict(entry=entry, policy=policy, scenario=case, trades=len(trades),
                    baseline_net=float(trades.net_cny.sum()), frozen_fill_net=float(trades.net_cny.sum()-extra*len(trades)),
                    meaning="same accepted trades and fill times; accounting sensitivity only, not a new execution replay"))
    csv(OUT / "固定成交时刻成本冲击.csv", pd.DataFrame(fixed_cost))
    rows, audits = [], 0
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context("spawn")) as pool:
        for future in as_completed([pool.submit(stress_entry, entry) for entry in ENTRIES]):
            records, count = future.result()
            rows.extend(records)
            audits += count
    csv(OUT / "执行压力测试.csv", pd.DataFrame(rows).sort_values(["entry", "policy", "scenario"]))
    dump(OUT / "压力核验.json", dict(passed=True, scenarios=len(rows), independent_strategy_replays=audits))
    print(pd.DataFrame(summary).to_string(index=False), flush=True)
    print("STRESS", len(rows), "INDEPENDENT", audits, flush=True)


if __name__ == "__main__":
    main()
