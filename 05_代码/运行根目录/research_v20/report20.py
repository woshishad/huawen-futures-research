"""Plot longer-holding outcomes and the single changed CatBoost trade."""

from common20 import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    final = pd.read_csv(OUT / "策略结果_final.csv")
    daily = pd.read_csv(OUT / "逐日结果_final.csv")
    stress = pd.read_csv(OUT / "执行压力测试.csv")
    audit = read(OUT / "audit.json")
    selected = read(OUT / "frozen_selection.json")
    policies = list(POLICIES)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    groups = [("cat_positive", "stack_base_positive", "stack_rules_positive"),
              ("cat_rank99", "gru_rank99", "C_direct_rank99", "D_ev_rank99")]
    colors = ["#268b83", "#476eae", "#a64863", "#b16736"]
    for ax, entries, title in zip(axes, groups, ("Original positive-net entries", "Historical 99th-percentile entries")):
        for entry, color in zip(entries, colors):
            group = final[final.entry.eq(entry)].set_index("policy").loc[policies]
            ax.plot(policies, group.net_cny, marker="o", color=color, label=entry)
        ax.axhline(0., color="#333333", ls="--", lw=1)
        ax.set_title(title)
        ax.set_ylabel("Executed net P&L (CNY)")
        ax.tick_params(axis="x", labelrotation=25)
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle("v20: unchanged 8s models, longer exits | Jun 22-24 retrospective results", fontsize=12)
    fig.savefig(OUT / "持仓期限对照.png", dpi=160)
    plt.close(fig)
    old = pd.read_csv(OUT / "trades/cat_positive_hold8_final.csv").iloc[0]
    new = pd.read_csv(OUT / "trades/cat_positive_hold60_final.csv").iloc[0]
    book = joblib.load(ROOT / OLD["books_path"])[old.session_id]
    q = book[(book.ts_ns >= old.decision_ns) & (book.ts_ns <= old.decision_ns+65_000_000_000)].copy()
    seconds = (q.ts_ns.to_numpy()-int(old.decision_ns))/1e9
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, constrained_layout=True)
    axes[0].plot(seconds, q.bid_price1, label="Best bid", color="#476eae", lw=1.2)
    axes[0].plot(seconds, q.ask_price1, label="Best ask", color="#b16736", lw=1.2)
    axes[0].scatter([(old.entry_ns-old.decision_ns)/1e9], [old.entry_price], label="Short entry with slippage", color="#333333", marker="v", zorder=5)
    for trade, label, color in ((old, "8s policy exit: -680 CNY", "#a64863"), (new, "60s cap, take-profit exit: +120 CNY", "#268b83")):
        x = (trade.exit_ns-old.decision_ns)/1e9
        axes[0].scatter([x], [trade.exit_price], color=color, marker="x", s=65, zorder=5, label=label)
        for ax in axes:
            ax.axvline(x, color=color, ls="--", lw=1)
    tick_entry = round(old.entry_price/TICK)
    liquidation = (tick_entry-(np.rint(q.ask_price1.to_numpy()/TICK)+EX.slip_ticks))*TICK_VALUE-old.fee_cny
    held = (q.ts_ns.to_numpy() >= int(old.entry_ns)) & (q.ts_ns.to_numpy() <= int(new.exit_ns))
    after_exit = q.ts_ns.to_numpy() >= int(new.exit_ns)
    axes[1].plot(seconds[held], liquidation[held], color="#476eae", label="Executable net P&L before 60s-policy exit")
    axes[1].plot(seconds[after_exit], liquidation[after_exit], color="#667a86", ls="--", label="Hypothetical continued holding after exit")
    axes[1].scatter([(old.exit_ns-old.decision_ns)/1e9, (new.exit_ns-old.decision_ns)/1e9],
                    [old.net_cny, new.net_cny], color=["#a64863", "#268b83"], marker="x", zorder=5)
    axes[1].axhline(0, color="#333333", lw=1)
    axes[1].axhline(200, color="#268b83", ls=":", label="Take-profit trigger +2 net ticks")
    axes[1].axhline(-1000, color="#a64863", ls=":", label="Stop trigger -10 net ticks")
    axes[0].set_ylabel("Price (CNY/barrel)")
    axes[1].set_ylabel("Net liquidation P&L (CNY)")
    axes[1].set_xlabel("Seconds since decision")
    for ax in axes:
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle("2026-06-24 | one short trade, same entry | bid/ask + fees + slippage", fontsize=12)
    fig.savefig(OUT / "单笔退出路径.png", dpi=160)
    plt.close(fig)
    if selected["entry"] is not None:
        row = final[(final.entry == selected["entry"]) & (final.policy == selected["policy"])].iloc[0]
        selection_result = dict(entry=selected["entry"], policy=selected["policy"], early_pass=selected["early_pass"],
                                final_trades=int(row.trades), final_net=float(row.net_cny), final_mtm_drawdown=float(row.mtm_drawdown))
    else:
        selection_result = None
    profitable = final[final.net_cny.gt(0)]
    positive_days = daily.groupby(["entry", "policy"]).net_cny.apply(lambda values: int(values.gt(0).sum()))
    dump(OUT / "summary.json", dict(version="v20", model_label_seconds=8, newly_trained_models=0,
        policies=len(POLICIES), entry_streams=len(ENTRIES), strategy_replays=120, stress_replays=len(stress),
        candidate_rows=read(OUT / "prepared.json")["candidate_rows"], positive_combinations=len(profitable),
        positive_combinations_all_one_entry=bool(profitable.entry.eq("cat_positive").all()),
        max_profitable_dates=int(positive_days.max()), selection_result=selection_result,
        production_policy="cash", independent_unseen=False,
        result=final.astype(object).where(pd.notna(final), None).to_dict("records"),
        audit=audit, outcome="Longer holding changes some outcomes, including one short trade from -680 to +120; no stable active edge."))
    print("REPORT", dict(combinations=len(final), profitable=len(profitable), selection=selection_result), flush=True)


if __name__ == "__main__":
    main()
