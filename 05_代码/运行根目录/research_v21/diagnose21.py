"""Postfit diagnostics only: fixed fill costs and overlapping trade episodes.

Added after the training plan freeze. No model, signal or exit is retuned.
Future labels below explain saved trades; they are never trading inputs.
"""

from common21 import *
from run21 import forecasts


def main():
    final = pd.read_csv(OUT / "策略结果_final.csv")
    rows = []
    for row in final.itertuples(index=False):
        for scenario, extra in (("extra_tick_each_side", 2*TICK_VALUE), ("extra_fee40", 40.)):
            rows.append(dict(entry=row.entry, variant=row.variant, policy=row.policy, scenario=scenario,
                trades=int(row.trades), baseline_net=row.net_cny, extra_cost_per_trade=extra,
                frozen_fill_net=row.net_cny-row.trades*extra))
    csv(OUT / "固定成交时刻成本冲击.csv", pd.DataFrame(rows))
    f = forecasts("final").set_index("ts_ns")
    labels = pd.read_parquet(OUT / "方向振幅标签.parquet").set_index("ts_ns")
    rows = []
    selected = [("stack_rules_positive", "direction"), ("stack_rules_positive", "predicted_amplitude"),
                ("gru_rank99", "predicted_amplitude"), ("cat_positive", "predicted_amplitude")]
    for entry, variant in selected:
        trades = pd.read_csv(OUT / "trades" / f"{entry}_{variant}_hold60_final.csv")
        for t in trades.itertuples(index=False):
            forecast, label = f.loc[t.decision_ns], labels.loc[t.decision_ns]
            required = forecast.spread+2*EX.slip_ticks+sum(FEES.round_trip(t.trade_date, t.trade_date))/TICK_VALUE+1
            rows.append(dict(entry=entry, variant=variant, session_id=t.session_id, trade_date=t.trade_date,
                decision_ns=t.decision_ns, entry_ns=t.entry_ns, exit_ns=t.exit_ns, direction=t.direction,
                decision_local=pd.Timestamp(t.decision_ns, tz="UTC").tz_convert("Asia/Shanghai").isoformat(),
                entry_price=t.entry_price, exit_price=t.exit_price, net_cny=t.net_cny,
                holding_seconds=t.holding_seconds, path_min=t.path_min,
                p_up=forecast.p_up, p_down=forecast.p_down, predicted_range8=forecast.predicted_range8,
                past_range8=forecast.past_range8, required_range8=required,
                label_resolved=bool(label.resolved), label_reason=label.reason,
                actual_range8=label.range8, actual_delta8=label.delta8,
                actual_large=bool(label.range8 >= required) if label.resolved else None))
    trades = pd.DataFrame(rows).sort_values(["session_id", "direction", "entry_ns", "exit_ns", "entry", "variant"])
    # Connected components of overlapping holding intervals, by session and side.
    # Episode count is descriptive; distinct intervals need not be independent.
    cluster = 0
    episodes = {}
    for _, group in trades.groupby(["session_id", "direction"], sort=False):
        end = -1
        for row in group.itertuples():
            if row.entry_ns > end:
                cluster += 1
            end = max(end, row.exit_ns)
            episodes[row.Index] = cluster
    trades["overlap_episode"] = pd.Series(episodes)
    csv(OUT / "盈利交易预测与重叠片段.csv", trades)
    counts = trades.groupby("overlap_episode").agg(
        date=("trade_date", "first"), records=("entry", "size"),
        first_entry_ns=("entry_ns", "min"), last_exit_ns=("exit_ns", "max"),
        unique_entry_times=("entry_ns", "nunique"), unique_exit_times=("exit_ns", "nunique"))
    csv(OUT / "盈利片段计数.csv", counts.reset_index())
    assert len(trades) == 8 and len(counts) == 3
    filtered = trades[trades.variant.eq("predicted_amplitude")]
    assert filtered.overlap_episode.nunique() == 2 and filtered.trade_date.nunique() == 1
    print(trades[["entry", "variant", "decision_local", "net_cny", "p_down", "predicted_range8",
                  "actual_range8", "actual_delta8", "label_resolved", "overlap_episode"]].to_string(index=False))
    print("FIXED_FILL_COST_ROWS", len(final)*2, flush=True)


if __name__ == "__main__":
    main()
