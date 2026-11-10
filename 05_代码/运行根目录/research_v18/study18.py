"""Post-fit paired diagnostics; never alter the frozen policy or model choice."""

from common18 import *
from model18 import weights
from run18 import predictions
from audit18 import replay
from dataclasses import replace


def main():
    frame = load_frame()
    pairs, signals, economic = [], [], []
    final = pd.read_csv(OUT / "预测指标_final.csv")
    daily = pd.read_csv(OUT / "逐日预测_final.csv")
    strategy = pd.read_csv(OUT / "策略结果_final.csv")
    for policy in POLICIES:
        labels = labels_for(policy)
        for phase in ["final", *DATES[4:]]:
            table = final if phase == "final" else daily[daily.phase.eq(phase)]
            base = table[(table.model == "stack_base") & (table.policy == policy)].iloc[0]
            rule = table[(table.model == "stack_rules") & (table.policy == policy)].iloc[0]
            pairs.append(dict(policy=policy, phase=phase, base_event_ap=base.event_ap, rules_event_ap=rule.event_ap,
                              event_ap_relative=rule.event_ap/base.event_ap-1, base_payoff_lift=base.payoff_lift,
                              rules_payoff_lift=rule.payoff_lift, base_rmse=base.net_rmse, rules_rmse=rule.net_rmse))
        for name in MODELS:
            bundle = joblib.load(OUT / "models" / f"{name}_{policy}_final.joblib")
            score = predictions(name, policy, "final", frame)
            aligned = labels.set_index("ts_ns").loc[score.ts_ns].reset_index(drop=True)
            valid = eligible(score) & np.isfinite(aligned[["net_long", "net_short"]]).all(axis=1)
            train = labels.iloc[bundle["training_rows"]]
            w = weights(frame.iloc[bundle["training_rows"]])
            actual = pd.read_csv(OUT / "trades" / f"{name}_{policy}_final.csv")
            for side, sign in (("long", 1), ("short", -1)):
                y = train[f"net_{side}"].to_numpy()
                positive = y > 0
                gain = np.average(y[positive], weights=w[positive])
                loss = np.average(-y[~positive], weights=w[~positive])
                breakeven = loss/(gain+loss)
                pick = valid & score[f"pred_{side}"].gt(0)
                truth = aligned.loc[pick, f"net_{side}"]
                signals.append(dict(model=name, policy=policy, side=side, positive_decisions=int(pick.sum()),
                                    realized_profit_points=int((truth > 0).sum()),
                                    mean_prediction=float(score.loc[pick, f"pred_{side}"].mean()),
                                    mean_actual=float(truth.mean()), max_probability=float(score[f"event_{side}"].max()),
                                    train_mean_gain=float(gain), train_mean_loss=float(loss), train_breakeven=float(breakeven)))
                for row in actual[actual.direction.eq(sign)].itertuples():
                    s = score.loc[score.ts_ns.eq(row.decision_ns)].iloc[0]
                    p = float(s[f"event_{side}"])
                    economic.append(dict(model=name, policy=policy, decision_ns=str(row.decision_ns), date=row.trade_date,
                                         side=side, predicted_net=float(s[f"pred_{side}"]), profit_probability=p,
                                         historical_breakeven=float(breakeven), historical_amount_implied_net=float(p*gain-(1-p)*loss),
                                         actual_net_cny=row.net_cny))
    csv(OUT / "规则增量配对.csv", pd.DataFrame(pairs))
    csv(OUT / "正净信号诊断.csv", pd.DataFrame(signals))
    csv(OUT / "成交经济一致性诊断.csv", pd.DataFrame(economic))
    books = joblib.load(ROOT / OLD["books_path"])
    stress = []
    for policy in POLICIES:
        for name in ("cat", "stack_base", "stack_rules"):
            score = predictions(name, policy, "final", frame)
            for case, ex, fee in (("默认", EX, 0.), ("每边2跳", replace(EX, slip_ticks=2.), 0.),
                                  ("延迟500ms", replace(EX, latency=.5), 0.), ("额外往返40元", EX, 40.)):
                trades, audit = replay(score, books, POLICIES[policy], ex, fee)
                stress.append(dict(model=name, policy=policy, scenario=case, trades=len(trades),
                                   net_cny=float(trades.net_cny.sum()) if len(trades) else 0., **audit))
    csv(OUT / "执行压力测试.csv", pd.DataFrame(stress))
    print(pd.DataFrame(pairs).to_string(index=False), flush=True)
    print(pd.DataFrame(signals).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
