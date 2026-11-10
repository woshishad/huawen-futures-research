"""Dynamic cost shocks, fixed fill costs, and trade-level excursion diagnostics."""

from common22 import *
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
                if variant == "upper_risk":
                    actual, other = independent_replay(scores, books, settings, ex, fee)
                    assert audit == other and len(actual) == len(trades)
                    if len(actual):
                        pd.testing.assert_frame_equal(actual, trades[actual.columns], check_dtype=False, atol=1e-7, rtol=1e-12)
                rows.append(dict(entry=entry, variant=variant, policy=policy, scenario=scenario, **statistics(trades, audit)))
    return rows


def diagnostics():
    result = pd.read_csv(OUT / "策略结果_final.csv")
    fixed = []
    for row in result.itertuples(index=False):
        for scenario, cost in (("extra_tick_each_side", 2*TICK_VALUE), ("extra_fee40", 40.)):
            fixed.append(dict(entry=row.entry, variant=row.variant, policy=row.policy, scenario=scenario,
                trades=row.trades, baseline_net=row.net_cny, extra_cost_per_trade=cost, frozen_fill_net=row.net_cny-row.trades*cost))
    csv(OUT / "固定成交时刻成本冲击.csv", pd.DataFrame(fixed))
    f = forecasts("final").set_index("ts_ns")
    labels = pd.read_parquet(OUT / "多空净空间标签.parquet").set_index("ts_ns")
    rows = []
    for row in result.itertuples(index=False):
        trades = pd.read_csv(OUT / "trades" / f"{row.entry}_{row.variant}_{row.policy}_final.csv")
        for t in trades.itertuples(index=False):
            side = "long" if t.direction == 1 else "short"
            forecast, lab = f.loc[t.decision_ns], labels.loc[t.decision_ns]
            rows.append(dict(entry=row.entry, variant=row.variant, policy=row.policy, side=side, date=t.trade_date,
                session_id=t.session_id, decision_ns=t.decision_ns, entry_ns=t.entry_ns, exit_ns=t.exit_ns,
                decision_local=pd.Timestamp(t.decision_ns, tz="UTC").tz_convert("Asia/Shanghai").isoformat(),
                net_cny=t.net_cny, holding_seconds=t.holding_seconds, path_min=t.path_min,
                predicted_mfe_mean=forecast[f"mfe_mean_{side}"], predicted_mfe_q80=forecast[f"mfe_q80_{side}"],
                predicted_mae_q80=forecast[f"mae_q80_{side}"], actual_mfe=lab[f"mfe_net_{side}"],
                actual_mae=lab[f"mae_net_{side}"], label_resolved=bool(lab.resolved)))
    trades = pd.DataFrame(rows).sort_values(["session_id", "side", "entry_ns", "exit_ns"])
    cluster, mapping = 0, {}
    for _, group in trades.groupby(["session_id", "side"], sort=False):
        end = -1
        for t in group.itertuples():
            if t.entry_ns > end:
                cluster += 1
            end = max(end, t.exit_ns)
            mapping[t.Index] = cluster
    trades["overlap_episode"] = pd.Series(mapping)
    csv(OUT / "逐笔空间预测与重叠.csv", trades)
    ablation = []
    for entry in ENTRIES:
        for policy in POLICIES:
            base = pd.read_csv(OUT / "trades" / f"{entry}_upper_space_{policy}_final.csv")
            risk_scores = pd.read_parquet(OUT / "signals" / f"{entry}_upper_risk_final.parquet").set_index("ts_ns")
            for t in base.itertuples(index=False):
                side = "long" if t.direction == 1 else "short"
                kept = bool(risk_scores.loc[t.decision_ns, f"pred_{side}"] > 0)
                ablation.append(dict(entry=entry, policy=policy, decision_ns=t.decision_ns, side=side,
                    same_entry_kept=kept, upper_space_net=t.net_cny,
                    predicted_mae_q80=f.loc[t.decision_ns, f"mae_q80_{side}"]))
    csv(OUT / "风险过滤原成交保留.csv", pd.DataFrame(ablation, columns=["entry", "policy", "decision_ns", "side",
        "same_entry_kept", "upper_space_net", "predicted_mae_q80"]))
    print(result.query("policy=='hold60'")[["entry", "variant", "trades", "net_cny"]].to_string(index=False), flush=True)


def main():
    diagnostics()
    rows = []
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context("spawn")) as pool:
        for future in as_completed([pool.submit(stress_one, entry) for entry in ENTRIES]):
            rows.extend(future.result())
    csv(OUT / "执行压力测试.csv", pd.DataFrame(rows).sort_values(["entry", "variant", "policy", "scenario"]))
    dump(OUT / "压力核验.json", dict(passed=True, scenario_replays=len(rows), independent_replays=24))
    print("STRESS", len(rows), flush=True)


if __name__ == "__main__":
    main()
