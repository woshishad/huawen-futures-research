"""Data-backed figures and summary; no postfit policy selection."""

from common21 import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def records(frame):
    return frame.astype(object).where(pd.notna(frame), None).to_dict("records")


def main():
    final = pd.read_csv(OUT / "策略结果_final.csv")
    metrics = pd.read_csv(OUT / "预测指标_final.csv")
    early = pd.read_csv(OUT / f"预测指标_{DATES[3]}.csv")
    quality = pd.read_csv(OUT / "数据与标签质量.csv")
    stress = pd.read_csv(OUT / "执行压力测试.csv")
    episodes = pd.read_csv(OUT / "盈利交易预测与重叠片段.csv")
    colors = ["#8191a1", "#3e6eb1", "#cd9233", "#268b83"]
    labels = ["Base", "+ Direction", "+ Past range", "+ Predicted range"]
    entries = ["cat_positive", "stack_rules_positive", "gru_rank99", "D_ev_rank99"]
    names = ["Original CatBoost", "Rule fusion", "GRU rank 99%", "EV model rank 99%"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), sharey=True, constrained_layout=True)
    x = np.arange(4)
    for ax, policy in zip(axes, ("hold8", "hold60")):
        for offset, variant, label, color in zip((-.3, -.1, .1, .3), VARIANTS, labels, colors):
            group = final[final.policy.eq(policy) & final.variant.eq(variant)].set_index("entry").loc[entries]
            ax.bar(x+offset, group.net_cny, width=.19, color=color, label=label)
        ax.axhline(0, lw=1, color="#222222")
        ax.set_xticks(x, names, rotation=18, ha="right", fontsize=9)
        ax.set_title("8-second exit cap" if policy == "hold8" else "60-second exit cap")
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Executed net P&L (CNY, one contract)")
    axes[0].legend(loc="lower left", fontsize=9)
    fig.suptitle("v21 | Jun 22-24 retrospective comparison | all labels remain 8 seconds")
    fig.savefig(OUT / "方向振幅与退出对照.png", dpi=160)
    plt.close(fig)

    days = metrics[metrics.scope.ne("final")].copy()
    both = pd.concat([early, days], ignore_index=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), constrained_layout=True)
    pos = np.arange(len(both))
    for offset, col, label, color in ((-.24, "range_mae", "Forecast range", colors[3]),
            (0., "past_range_mae", "Past 8s range", colors[2]),
            (.24, "constant_range_mae", "Training mean", colors[0])):
        axes[0].bar(pos+offset, both[col], .23, label=label, color=color)
    axes[0].set_ylabel("8s range MAE (ticks; lower is better)")
    axes[0].set_title("Average forecast error improves")
    axes[0].legend(fontsize=9)
    precision = both.gate_precision*100
    axes[1].bar(pos, precision, width=.55, color=[colors[0]]+[colors[3]]*3)
    for i, row in enumerate(both.itertuples(index=False)):
        found = int(round(row.amplitude_gate*row.gate_precision))
        axes[1].text(i, row.gate_precision*100+2, f"{found}/{row.amplitude_gate}\n{row.gate_precision:.1%}", ha="center", fontsize=10)
    axes[1].set_ylim(0, 110)
    axes[1].set_ylabel("True large-range share among gated points (%)")
    axes[1].set_title("Large-range gate loses reliability")
    for ax in axes:
        ax.set_xticks(pos, [str(day)[5:] for day in both.scope])
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("v21 | resolved labels only | June 18 and June 22-24 use different forward-fit models")
    fig.savefig(OUT / "平均误差与尾部失效.png", dpi=160)
    plt.close(fig)

    filtered = episodes[episodes.variant.eq("predicted_amplitude")]
    row = metrics[metrics.scope.eq("final")].iloc[0]
    dump(OUT / "summary.json", dict(version="v21", label_seconds=8, exit_caps_seconds=[8, 60],
        feature_count=440, newly_trained_model_bundles=6, strategy_replays=len(final)*2, stress_replays=len(stress),
        final_common_eligible_points=int(quality[quality.date.isin(DATES[4:])].eligible.sum()),
        final_resolved_metric_points=int(row.samples),
        final_large_range_points=int(round(row.samples*row.large_rate)),
        final_amplitude_gate_points=int(row.amplitude_gate), final_amplitude_true_positives=int(round(row.amplitude_gate*row.gate_precision)),
        selected_profitable_trade_records=len(episodes), selected_overlap_episodes=int(episodes.overlap_episode.nunique()),
        predicted_amplitude_profitable_episodes=int(filtered.overlap_episode.nunique()),
        predicted_amplitude_profitable_dates=sorted(filtered.trade_date.unique().tolist()),
        frozen_selection=read(OUT / "frozen_selection.json"), production_policy="cash", independent_unseen=False,
        results=records(final), prediction_metrics=records(metrics), audit=read(OUT / "audit.json"),
        outcome="Direction gating improves this retrospective sample; added amplitude has no proven incremental or robust trading edge."))
    print("REPORT", dict(charts=2, final_strategy_combinations=len(final), resolved_metric_points=int(row.samples)), flush=True)


if __name__ == "__main__":
    main()
