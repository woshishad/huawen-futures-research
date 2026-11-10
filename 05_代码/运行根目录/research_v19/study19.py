"""Post-fit diagnostics, including uncalibrated probabilities and execution stress."""

from common19 import *
from run19 import predictions
from model19 import infer
from audit18 import replay
from audit12 import average_precision
from dataclasses import replace
from sklearn.metrics import brier_score_loss


def main():
    frame, labels = load_frame(), load_labels()
    calibration, tails, economics, support, sensitivity, stress = [], [], [], [], [], []
    ranges, coefficients = [], []
    for phase in (DATES[3], "final"):
        for name, config in CONFIGS.items():
            bundle = joblib.load(OUT / "models" / f"{name}_{phase}.joblib")
            days = DATES[3:4] if phase == DATES[3] else DATES[4:]
            current = frame[frame.trade_date.isin(days) & eligible(frame)]
            x = design(current, config)
            for j, feature in enumerate(x.columns):
                lo, hi = bundle["low"][j], bundle["high"][j]
                values = x[feature].to_numpy()
                ranges.append(dict(model=name, phase=phase, feature=feature, samples=len(values),
                    training_min=float(lo), training_max=float(hi), test_min=float(values.min()), test_max=float(values.max()),
                    below=int((values < lo).sum()), above=int((values > hi).sum())))
                for side in SIDES:
                    head = bundle["heads"][f"event_{side}"]
                    coefficient = head["beta"][j+1] if isinstance(head, dict) and "beta" in head else head.coef_[0, j] if not isinstance(head, dict) else 0.
                    coefficients.append(dict(model=name, phase=phase, side=side, feature=feature,
                        event_coefficient=float(coefficient), direct_net_coefficient=float(bundle["heads"][f"net_{side}"].coef_[j])))
    for phase in (DATES[3], "final"):
        for name in ("C_stable", "D_rules"):
            bundle = joblib.load(OUT / "models" / f"{name}_{phase}.joblib")
            historical = infer(bundle, frame.iloc[bundle["calibration_rows"]])
            scores = pd.read_parquet(OUT / "predictions" / f"{name}_{phase}.parquet")
            lab = labels.set_index("ts_ns").loc[scores.ts_ns].reset_index(drop=True)
            valid = eligible(scores).to_numpy() & np.isfinite(lab[["net_long", "net_short"]]).all(axis=1).to_numpy()
            filled = valid & lab.filled.to_numpy(bool)
            for side in SIDES:
                y = lab[f"net_{side}"].to_numpy(float)
                for stage, key in (("before", "p_uncal"), ("after", "p_profit")):
                    p = scores[f"{key}_{side}"].to_numpy()
                    calibration.append(dict(model=name, phase=phase, side=side, stage=stage,
                        offset=bundle["calibration"][side]["offset"], fit_positives=bundle["counts"][side]["profitable_rows"],
                        fit_episodes=bundle["counts"][side]["profitable_episodes"],
                        calibration_positives=bundle["calibration"][side]["positives"],
                        test_mean=float(p[filled].mean()), test_actual=float((y[filled] > 0).mean()),
                        test_brier=float(brier_score_loss(y[filled] > 0, p[filled])),
                        test_max=float(p[filled].max())))
                threshold = float(historical[f"event_{side}"].quantile(.99))
                p = scores[f"event_{side}"].to_numpy()
                tail = valid & (p >= threshold)
                for day in scores.trade_date.unique():
                    mask = tail & scores.trade_date.eq(day).to_numpy()
                    tails.append(dict(model=name, phase=phase, date=day, side=side, historical_threshold=threshold,
                        samples=int(mask.sum()), episodes=episode_count(scores, mask),
                        predicted=float(p[mask].mean()) if mask.any() else None,
                        actual=float((y[mask] > 0).mean()) if mask.any() else None,
                        mean_net=float(y[mask].mean()) if mask.any() else None))
                for day in scores.trade_date.unique():
                    mask = valid & scores.trade_date.eq(day).to_numpy()
                    economics.append(dict(model=name, phase=phase, date=day, side=side,
                        max_probability=float(scores.loc[mask, f"p_profit_{side}"].max()),
                        min_breakeven=float(scores.loc[mask, f"breakeven_{side}"].min()),
                        max_net=float(scores.loc[mask, f"pred_{side}"].max()),
                        mean_gain=float(scores.loc[mask, f"gain_{side}"].mean()),
                        mean_loss=float(scores.loc[mask, f"loss_{side}"].mean())))
                for outside in (False, True):
                    mask = valid & scores[f"score_outside_{side}"].eq(outside).to_numpy()
                    support.append(dict(model=name, phase=phase, side=side, score_outside=outside,
                        samples=int(mask.sum()), episodes=episode_count(scores, mask),
                        predicted=float(p[mask].mean()) if mask.any() else None,
                        actual=float((y[mask] > 0).mean()) if mask.any() else None,
                        actual_net=float(y[mask].mean()) if mask.any() else None))
    books = joblib.load(ROOT / OLD["books_path"])
    for name in COMPARISONS:
        scores = predictions(name, "final", frame)
        lab = labels.set_index("ts_ns").loc[scores.ts_ns].reset_index(drop=True)
        valid = eligible(scores).to_numpy() & np.isfinite(lab[["net_long", "net_short"]]).all(axis=1).to_numpy()
        y = lab[["net_long", "net_short"]].to_numpy()
        for prefix in ("event", "pred"):
            p = scores[[f"{prefix}_{s}" for s in SIDES]].to_numpy()
            ranked_profit = np.where(valid[:, None] & (y > 0), p, -np.inf)
            row, side_index = np.unravel_index(np.argmax(ranked_profit), ranked_profit.shape)
            anchor = int(scores.ts_ns.iloc[row])
            keep = valid & (scores.ts_ns.sub(anchor).abs().to_numpy() > 8_000_000_000)
            a = abs(y[keep])
            sensitivity.append(dict(model=name, metric=prefix, removed_ns=anchor, side=SIDES[side_index],
                 removed_points=int((valid & ~keep).sum()),
                 event_ap_after=average_precision(y[keep] > 0, p[keep]),
                 payoff_lift_after=average_precision(y[keep] > 0, p[keep], a)/(a[y[keep] > 0].sum()/a.sum())))
        for scenario, ex, extra in (("baseline", EX, 0.), ("latency500ms", replace(EX, latency=.5), 0.),
                                    ("extra_tick_each_side", replace(EX, slip_ticks=EX.slip_ticks+1), 0.),
                                    ("extra_fee40", EX, 40.)):
            trades, audit = replay(scores, books, POLICY, ex, extra)
            stress.append(dict(model=name, scenario=scenario, trades=len(trades),
                net_cny=float(trades.net_cny.sum()) if len(trades) else 0., **audit))
    for name, records in (("校准前后诊断", calibration), ("历史阈值尾部", tails), ("盈利门槛诊断", economics),
                          ("训练支持范围", support), ("单片段敏感性", sensitivity), ("执行压力测试", stress),
                          ("输入逐列支持范围", ranges), ("融合系数", coefficients)):
        csv(OUT / f"{name}.csv", pd.DataFrame(records))
    daily = pd.read_csv(OUT / "逐日结果_final.csv")
    paired = []
    for first, second, comparison in (("stack_base", "A_adjusted", "A_input_reduction"), ("A_adjusted", "B_raw", "B_raw_scores"),
                                      ("C_direct", "C_ev", "C_expected_value"), ("C_ev", "D_ev", "D_rule_context")):
        for day in DATES[4:]:
            a = daily[(daily.model == first) & (daily.phase == day)].iloc[0]
            b = daily[(daily.model == second) & (daily.phase == day)].iloc[0]
            paired.append(dict(comparison=comparison, date=day, first=first, second=second,
                 event_ap_first=a.event_ap, event_ap_second=b.event_ap,
                 payoff_lift_first=a.payoff_lift, payoff_lift_second=b.payoff_lift,
                 net_rmse_first=a.net_rmse, net_rmse_second=b.net_rmse,
                 net_cny_first=a.net_cny, net_cny_second=b.net_cny))
    csv(OUT / "逐日配对.csv", pd.DataFrame(paired))
    print(pd.DataFrame(economics).query("phase=='final'").to_string(index=False), flush=True)
    print(pd.DataFrame(paired).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
