"""Run paired temporal experiments; freeze the choice before final fitting."""

from common18 import *
from prepare18 import prepare
from model18 import train
from concurrent.futures import ProcessPoolExecutor, as_completed
from sklearn.metrics import average_precision_score, brier_score_loss
import multiprocessing


def fit_phase(phase):
    with ProcessPoolExecutor(max_workers=3, max_tasks_per_child=1, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(train, name, policy, phase) for policy in POLICIES for name in MODELS]
        for future in as_completed(futures):
            print("COMPLETE", future.result()["id"], flush=True)


def predictions(name, policy, phase, frame):
    if name in MODELS:
        return pd.read_parquet(OUT / "predictions" / f"{name}_{policy}_{phase}.parquet")
    days = DATES[3:4] if phase == DATES[3] else DATES[4:]
    return base_scores(frame[frame.trade_date.isin(days)], name)


def measure(name, policy, phase, scores, labels, opportunity):
    lab = labels.set_index("ts_ns").loc[scores.ts_ns].reset_index(drop=True)
    valid = eligible(scores).to_numpy() & np.isfinite(lab[["net_long", "net_short"]]).all(axis=1).to_numpy()
    y = lab.loc[valid, ["net_long", "net_short"]].to_numpy()
    predicted = scores.loc[valid, ["pred_long", "pred_short"]].to_numpy()
    truth = (y > 0).ravel()
    event = scores.loc[valid, ["event_long", "event_short"]].to_numpy().ravel()
    amount = abs(y).ravel()
    result = dict(model=name, policy=policy, phase=phase, samples=len(y), filled=int(lab.loc[valid, "filled"].sum()),
                  profit_rate=float(truth.mean()), event_ap=float(average_precision_score(truth, event)),
                  net_ap=float(average_precision_score(truth, predicted.ravel())),
                  payoff_ap=float(average_precision_score(truth, predicted.ravel(), sample_weight=amount)),
                  payoff_base=float(amount[truth].sum()/amount.sum()),
                  max_net=float(predicted.max()), positive_predictions=int((predicted.max(axis=1) > 0).sum()))
    for label, p in (("event", event.reshape(y.shape)), ("net", predicted)):
        side = p.argmax(axis=1)
        top = np.argsort(-p.max(axis=1), kind="stable")[:max(1, int(np.ceil(len(y)*.01)))]
        chosen = y[np.arange(len(y)), side][top]
        result[f"{label}_top_profit_rate"] = float((chosen > 0).mean())
        result[f"{label}_top_mean"] = float(chosen.mean())
    result["net_rmse"] = float(np.sqrt(np.mean((predicted-y)**2))) if not name.endswith("_gate") else None
    result["payoff_lift"] = result["payoff_ap"] / result["payoff_base"]
    result["profit_brier"] = float(brier_score_loss((y > 0).ravel(), scores.loc[valid, ["event_long", "event_short"]].to_numpy().ravel()))
    if "opportunity_long" in scores:
        op = opportunity.set_index("ts_ns").loc[scores.ts_ns].reset_index(drop=True)
        known = eligible(scores).to_numpy() & op.label_resolved.to_numpy(bool)
        truth = op.loc[known, ["opportunity_long", "opportunity_short"]].to_numpy(bool).ravel()
        score = scores.loc[known, ["opportunity_long", "opportunity_short"]].to_numpy().ravel()
        result["opportunity_ap"] = float(average_precision_score(truth, score))
        result["opportunity_base"] = float(truth.mean())
        result["opportunity_brier"] = float(brier_score_loss(truth, score))
    return result


def evaluate_phase(phase):
    frame = load_frame()
    opportunity = pd.read_parquet(OUT / "机会标签.parquet")
    names = read(OUT / "plan.json")["comparisons"]
    metrics, strategies, daily, sides = [], [], [], []
    for policy in POLICIES:
        labels = labels_for(policy)
        for name in names:
            scores = predictions(name, policy, phase, frame)
            metrics.append(measure(name, policy, phase, scores, labels, opportunity))
            if phase == "final":
                for day, group in scores.groupby("trade_date", sort=True):
                    daily.append(measure(name, policy, day, group, labels, opportunity))
            trades, audit = simulate(scores, labels, 0.)
            stem = f"{name}_{policy}_{phase}"
            csv(OUT / "trades" / f"{stem}.csv", trades)
            dump(OUT / "trades" / f"{stem}.json", audit)
            strategies.append(dict(model=name, policy=policy, phase=phase, threshold=0., approved=False, **statistics(trades, audit)))
            aligned = labels.set_index("ts_ns").loc[scores.ts_ns].reset_index(drop=True)
            valid = eligible(scores) & np.isfinite(aligned[["net_long", "net_short"]]).all(axis=1)
            for side, sign in (("long", 1), ("short", -1)):
                y = aligned.loc[valid, f"net_{side}"].to_numpy()
                p = scores.loc[valid, f"event_{side}"].to_numpy()
                net = scores.loc[valid, f"pred_{side}"].to_numpy()
                t = trades[trades.direction.eq(sign)]
                sides.append(dict(model=name, policy=policy, phase=phase, side=side, samples=len(y), profit_points=int((y>0).sum()),
                                  event_ap=float(average_precision_score(y>0, p)), positive_predictions=int((net>0).sum()),
                                  max_prediction=float(net.max()), trades=len(t), net_cny=float(t.net_cny.sum())))
    for label, records in (("预测指标", metrics), ("策略结果", strategies), ("逐日预测", daily), ("多空诊断", sides)):
        csv(OUT / f"{label}_{phase}.csv", pd.DataFrame(records))
    print(pd.DataFrame(metrics)[["model", "policy", "event_ap", "payoff_lift", "positive_predictions"]].to_string(index=False), flush=True)
    print(pd.DataFrame(strategies)[["model", "policy", "trades", "net_cny"]].to_string(index=False), flush=True)
    return pd.DataFrame(metrics), pd.DataFrame(strategies)


def main():
    prepare()
    fit_phase(DATES[3])
    early, strategies = evaluate_phase(DATES[3])
    chosen = early[early.model.isin(MODELS)].sort_values(["payoff_lift", "model", "policy"], ascending=[False, True, True]).iloc[0]
    selection = dict(model=chosen.model, policy=chosen.policy, early_payoff_lift=float(chosen.payoff_lift),
                     threshold=0., selection_day=DATES[3], independent_unseen=False, production_policy="cash")
    path = OUT / "frozen_selection.json"
    if path.exists():
        assert read(path) == selection
    else:
        dump(path, selection)
    print("FROZEN", selection, flush=True)
    fit_phase("final")
    evaluate_phase("final")
    records = [read(p) for p in sorted((OUT / "checkpoints").glob("*.json"))]
    csv(OUT / "资源与耗时.csv", pd.DataFrame([{k:v for k,v in r.items() if k not in ("counts", "files")} for r in records]))
    dump(OUT / "complete.json", dict(completed=True, model_bundles=len(records), actual_heads=len(records)*6,
         selection_hash=digest(path), independent_unseen=False))


if __name__ == "__main__":
    main()
