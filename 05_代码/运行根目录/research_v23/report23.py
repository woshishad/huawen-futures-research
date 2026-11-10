"""Explain actual holding periods, directional hits and longer-policy economics."""

from common23 import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def records(frame):
    return frame.astype(object).where(pd.notna(frame), None).to_dict("records")


def main():
    final = pd.read_csv(OUT / "策略结果_final.csv")
    holding = pd.read_csv(OUT / "实际持仓与退出.csv")
    f = forecasts21("final").set_index("ts_ns")
    labels = pd.read_parquet(PRIOR21 / "方向振幅标签.parquet").set_index("ts_ns")
    rows, summary = [], []
    for entry in ENTRIES:
        trades = pd.read_csv(OUT / "trades" / f"{entry}_hold60_final.csv")
        for t in trades.itertuples(index=False):
            lab, p = labels.loc[t.decision_ns], f.loc[t.decision_ns]
            hit = bool(lab.direction == (2 if t.direction == 1 else 0)) if lab.resolved else None
            rows.append(dict(entry=entry, decision_ns=t.decision_ns, date=t.trade_date, direction=t.direction,
                decision_local=pd.Timestamp(t.decision_ns, tz="UTC").tz_convert("Asia/Shanghai").isoformat(),
                holding_seconds=t.holding_seconds, net_cny=t.net_cny, gross_cny=t.gross_cny, fee_cny=t.fee_cny,
                forecast_probability=float(p.p_up if t.direction == 1 else p.p_down), label_resolved=bool(lab.resolved),
                actual_delta8=lab.delta8, direction_hit8=hit, max_quote_gap=t.max_quote_gap,
                exit_reason=t.exit_reason, path_min=t.path_min))
    detail = pd.DataFrame(rows)
    csv(OUT / "主策略逐笔方向与持仓.csv", detail)
    for entry in ENTRIES:
        t = detail[detail.entry.eq(entry)]
        valid = t[t.label_resolved]
        correct = valid[valid.direction_hit8.eq(True)]
        summary.append(dict(entry=entry, trades=len(t), resolved_direction_labels=len(valid), correct_direction8=len(correct),
            correct_but_loss60=int(correct.net_cny.le(0).sum()), correct_direction_net60=float(correct.net_cny.sum()),
            held_gt8=int(t.holding_seconds.gt(8).sum()), mean_hold=float(t.holding_seconds.mean()),
            max_quote_gap=float(t.max_quote_gap.max()), gross_cny=float(t.gross_cny.sum()), fee_cny=float(t.fee_cny.sum()),
            net_cny=float(t.net_cny.sum())))
    economics = pd.DataFrame(summary)
    csv(OUT / "主策略经济诊断.csv", economics)
    names = ["Old rule control", "Direction only", "Direction + relative vol", "CatBoost rank + direction", "GRU rank + direction"]
    policies = list(POLICIES)
    fig, ax = plt.subplots(figsize=(12.2, 6), constrained_layout=True)
    x = np.arange(len(ENTRIES))
    for offset, policy, label, color in zip((-.3, -.1, .1, .3), policies,
            ("30s cap", "60s cap (primary)", "120s cap", "60s trailing"),
            ("#7e91a3", "#3e6eb1", "#268b83", "#be7756")):
        values = final[final.policy.eq(policy)].set_index("entry").loc[ENTRIES]
        ax.bar(x+offset, values.net_cny, width=.19, label=label, color=color)
    ax.set_xticks(x, names, rotation=16, ha="right", fontsize=9)
    ax.axhline(0, color="#333333", lw=.9)
    ax.set_ylabel("Executed net P&L (CNY, one contract)")
    ax.set_title("v23 | eight-second forecasts, independent longer exits | Jun 22-24")
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(axis="y", alpha=.2)
    fig.savefig(OUT / "独立持仓窗口对照.png", dpi=160)
    plt.close(fig)
    h = holding[holding.policy.eq("hold60")].set_index("entry").loc[ENTRIES]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True)
    y = np.arange(len(ENTRIES))
    axes[0].barh(y, h.trades-h.held_gt8, color="#7e91a3", label="Held <=8s")
    axes[0].barh(y, h.held_gt8, left=h.trades-h.held_gt8, color="#268b83", label="Held >8s")
    axes[0].set_yticks(y, names, fontsize=9)
    axes[0].set_xlabel("Actual trades")
    axes[0].set_title("60s policy: actual holding can exceed 8 seconds")
    axes[0].legend(fontsize=9)
    e = economics.set_index("entry").loc[ENTRIES]
    axes[1].barh(y-.18, e.gross_cny, height=.34, color="#3e6eb1", label="Before fees (spread/slip included)")
    axes[1].barh(y+.18, e.net_cny, height=.34, color="#be7756", label="After fees")
    axes[1].set_yticks(y, [""]*len(y))
    axes[1].axvline(0, color="#333333", lw=.8)
    axes[1].set_xlabel("P&L (CNY)")
    axes[1].set_title("New entries lose even before fees")
    axes[1].legend(fontsize=8)
    fig.savefig(OUT / "实际持仓与成本归因.png", dpi=160)
    plt.close(fig)
    new = final[final.entry.ne("legacy_rules_direction")]
    primary = final[final.policy.eq("hold60")]
    dump(OUT / "summary.json", dict(version="v23", prediction_label_seconds=8,
        primary_exit_cap_seconds=60, new_entry_short_cost_recovery_required=False, eight_second_forced_exit=False,
        newly_trained_models=0, strategy_replays=40, stress_replays=60, signal_streams=10,
        new_final_combinations=len(new), new_profitable_combinations=int(new.net_cny.gt(0).sum()),
        frozen_selection=read(OUT / "frozen_selection.json"), production_policy="cash", independent_unseen=False,
        primary_results=records(primary), final_results=records(final), economics=records(economics),
        audit=read(OUT / "audit.json"), stress_audit=read(OUT / "压力核验.json"),
        outcome="New branches permit late cost recovery and longer holding but all lose in this retrospective comparison; no profitable improvement demonstrated."))
    print(economics.to_string(index=False), flush=True)
    print("REPORT", dict(new_combinations=len(new), new_positive=int(new.net_cny.gt(0).sum()), charts=2), flush=True)


if __name__ == "__main__":
    main()
