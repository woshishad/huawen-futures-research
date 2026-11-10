"""Summarize failed entry filters and the horizon mismatch without selecting a winner."""

from common22 import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def records(frame):
    return frame.astype(object).where(pd.notna(frame), None).to_dict("records")


def main():
    final = pd.read_csv(OUT / "策略结果_final.csv")
    metrics = pd.read_csv(OUT / "预测指标_final.csv")
    bottlenecks = pd.read_csv(OUT / "开仓门槛瓶颈.csv")
    cross = pd.read_csv(OUT / "八秒空间与六十秒结果交叉.csv")
    selected = read(OUT / "frozen_selection.json")
    quality = pd.read_csv(OUT / "数据与标签质量.csv")
    relations = []
    for side in SIDES:
        table = cross.query("scope=='final' and side==@side")
        wins = table[table.profit_policy60]
        missing = wins[~wins.positive_mfe8]
        relations.append(dict(side=side, resolved_points=int(table.points.sum()),
            profit60_points=int(wins.points.sum()), profit60_without_space8=int(missing.points.sum()),
            share_without_space8=float(missing.points.sum()/wins.points.sum()),
            mean_hypothetical_net60=float((table.points*table.mean_net60).sum()/table.points.sum())))
    relation = pd.DataFrame(relations)
    csv(OUT / "短长窗口关系摘要.csv", relation)

    group = bottlenecks.query("scope=='final' and domain=='direction_only'").set_index("side").loc[list(SIDES)]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.4), constrained_layout=True)
    for ax, field, threshold, title in ((axes[0], "max_mean", 0., "Mean net favorable space"),
            (axes[1], "max_q80", 1., "80th-percentile net favorable space")):
        bars = ax.bar(["Long", "Short"], group[field], color=["#3e6eb1", "#268b83"], width=.48)
        for bar, value in zip(bars, group[field]):
            ax.text(bar.get_x()+bar.get_width()/2, value-.1, f"{value:.3f}", ha="center", va="top")
        ax.axhline(threshold, color="#b1475d", ls="--", label=f"Entry gate: {threshold:g} net ticks")
        ax.axhline(0, color="#333333", lw=.7)
        ax.set_ylim(-4.1, 1.5)
        ax.set_title(title)
        ax.set_ylabel("Maximum prediction after direction confirmation (ticks)")
        ax.legend(loc="lower right", fontsize=9)
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("v22 | Jun 22-24 | no new entry passes the favorable-space gate")
    fig.savefig(OUT / "空间预测与开仓门槛.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10.5, 5.5), constrained_layout=True)
    lost, retained = [], []
    for row in relation.itertuples(index=False):
        lost.append(row.profit60_without_space8)
        retained.append(row.profit60_points-row.profit60_without_space8)
    pos = np.arange(2)
    ax.bar(pos, lost, width=.52, color="#bd7758", label="No positive net space within 8s")
    ax.bar(pos, retained, bottom=lost, width=.52, color="#268b83", label="Positive net space within 8s")
    for i, row in enumerate(relation.itertuples(index=False)):
        ax.text(i, row.profit60_points+90,
                f"{row.profit60_without_space8:,}/{row.profit60_points:,}\n{row.share_without_space8:.1%} lack positive 8s space", ha="center")
    ax.set_xticks(pos, ["Long", "Short"])
    ax.set_ylim(0, 8300)
    ax.set_ylabel("Counterfactual entry points profitable under 60s policy")
    ax.set_title("A short forecast horizon does not require recovering all costs within 8 seconds")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(axis="y", alpha=.2)
    fig.text(.5, -.015, "Jun 22-24 | overlapping points, not independent trades | bid/ask, latency, fees and slippage included",
             ha="center", fontsize=9)
    fig.savefig(OUT / "短标签与长持仓错位.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    new = final[final.variant.isin(["mean_space", "upper_space", "upper_risk"])]
    assert new.trades.eq(0).all()
    dump(OUT / "summary.json", dict(version="v22", label_seconds=8, exit_caps_seconds=[8, 60],
        model_bundles=18, feature_count=440, strategy_replays=80, stress_replays=120,
        final_common_eligible_points=68113, final_resolved_metric_points=49301,
        new_filter_combinations=len(new), new_filter_total_trade_records=int(new.trades.sum()),
        actual_positive_space_counts={s: int(quality[quality.date.isin(DATES[4:]) & quality.side.eq(s)].positive_space.sum()) for s in SIDES},
        frozen_selection=selected, production_policy="cash", independent_unseen=False,
        results=records(final), prediction_metrics=records(metrics), horizon_diagnostics=relations,
        audit=read(OUT / "audit.json"), diagnostic_audit=read(OUT / "期限诊断核验.json"),
        outcome="All new hard net-space filters abstain; no demonstrated strategy improvement. Most profitable longer-policy points lacked positive net space within 8s; retain short directional forecasts without requiring short-horizon cost recovery."))
    print(relation.to_string(index=False), flush=True)
    print("REPORT", dict(new_filter_combinations=len(new), new_trades=int(new.trades.sum()), figures=2), flush=True)


if __name__ == "__main__":
    main()
