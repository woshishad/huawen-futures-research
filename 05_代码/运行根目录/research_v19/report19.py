"""Create data-backed summary and compact comparison figures."""

from common19 import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    metrics = pd.read_csv(OUT / "预测指标_final.csv").set_index("model").loc[COMPARISONS]
    strategy = pd.read_csv(OUT / "策略结果_final.csv").set_index("model").loc[COMPARISONS]
    daily = pd.read_csv(OUT / "逐日结果_final.csv")
    stress = pd.read_csv(OUT / "执行压力测试.csv")
    sensitivity = pd.read_csv(OUT / "单片段敏感性.csv")
    resource = pd.read_csv(OUT / "资源与耗时.csv")
    colors = ["#667a86"]*4+["#268b83", "#3f9e72", "#476eae", "#b16736", "#a64863"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5), constrained_layout=True)
    for ax, series, title in ((axes[0], metrics.event_ap, "Profit-event average precision"),
                              (axes[1], metrics.payoff_lift, "Money-weighted AP / baseline"),
                              (axes[2], strategy.net_cny, "Executed net P&L (CNY)")):
        ax.barh(COMPARISONS, series, color=colors)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=11)
        ax.grid(axis="x", alpha=.2)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", labelsize=9)
    axes[1].axvline(1., color="#333333", lw=1, ls="--")
    fig.suptitle("v19 | Jun 22-24 | retrospective temporal validation | 0 trades is not an edge", fontsize=12)
    fig.savefig(OUT / "方案对照.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for model, color in zip(("cat", "stack_rules", "C_direct", "C_ev", "D_ev"), ("#667a86", "#a64863", "#476eae", "#b16736", "#268b83")):
        part = daily[daily.model.eq(model)]
        axes[0].plot(part.phase.str[-5:], part.event_ap, marker="o", label=model, color=color)
        axes[1].plot(part.phase.str[-5:], part.payoff_lift, marker="o", label=model, color=color)
    axes[0].set_title("Daily profit-event AP")
    axes[1].set_title("Daily money-weighted ranking lift")
    axes[1].axhline(1, color="#333333", ls="--", lw=1)
    for ax in axes:
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle("Same evaluation points; dates have all been used in research", fontsize=12)
    fig.savefig(OUT / "逐日稳定性.png", dpi=160)
    plt.close(fig)
    promotion = {}
    for model in COMPARISONS[4:]:
        days = daily[daily.model.eq(model)]
        costs = stress[stress.model.eq(model)]
        promotion[model] = dict(trades=int(strategy.loc[model, "trades"]),
            profitable_days=int(days.net_cny.gt(0).sum()),
            numerical_gate=bool(strategy.loc[model, "trades"] > 0 and strategy.loc[model, "net_cny"] > 0 and
                                days.net_cny.gt(0).sum() >= 2 and costs.net_cny.ge(0).all()),
            approved=False)
    dump(OUT / "summary.json", dict(version="v19", model_bundles=len(resource), trained_heads=36,
        intercept_calibrations=12, comparisons=len(COMPARISONS), samples=int(metrics.samples.iloc[0]),
        production_policy="cash", independent_unseen=False,
        outcome="Input reduction removes optimistic trades but no profitable strategy; rule context does not consistently improve prediction.",
        metrics=metrics.reset_index().astype(object).where(pd.notna(metrics.reset_index()), None).to_dict("records"),
        strategy=strategy.reset_index().astype(object).where(pd.notna(strategy.reset_index()), None).to_dict("records"),
        promotion=promotion, max_worker_rss_gib=float(resource.rss_gib.max()),
        minimum_fit_seconds=float(resource.seconds.min()), maximum_fit_seconds=float(resource.seconds.max()),
        direct_payoff_lift=float(metrics.loc["C_direct", "payoff_lift"]),
        direct_lift_after_one_episode=float(sensitivity[(sensitivity.model == "C_direct") & (sensitivity.metric == "pred")].payoff_lift_after.iloc[0])))
    print("REPORT DATA", len(resource), "bundles", int(metrics.samples.iloc[0]), "evaluation points", flush=True)


if __name__ == "__main__":
    main()
