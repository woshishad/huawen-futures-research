"""Read-only economic/coverage diagnostics after frozen experiment; no tuning."""

from common16 import *
from sc_data_research import read_raw, prepare_stream
from sklearn.metrics import average_precision_score
from dataclasses import replace
from audit12 import replay_strategy, replay_one, compare_trades


def quality():
    raw = read_raw()
    stream = prepare_stream(raw)
    active = stream[stream.session_name != "非连续竞价"]
    diffs = active.groupby("session_id")[["trade_volume", "trade_balance"]].diff()
    gaps = active.groupby("session_id").ts_ns.diff()/1e9
    q = dict(raw_rows=len(raw), raw_fields=len(raw.columns)-1,
             dates=sorted(raw.trade_date.unique()), duplicate_receive=int(stream.duplicate_receive.sum()),
             noncontinuous=int((stream.session_name == "非连续竞价").sum()),
             invalid_top=int((~active.top_valid).sum()), valid_top=int(active.top_valid.sum()),
             valid_feature=int(active.feature_valid.sum()), clock_missing=int(stream.market_clock_missing.sum()),
             counter_backsteps=int((diffs < 0).sum().sum()), gaps_over_5s=int((gaps > 5).sum()),
             median_gap_seconds=float(gaps.median()))
    dump(OUT / "数据质量复核.json", q)
    return q


def cluster_ids(data, labels, rows, side):
    z = data.iloc[rows][["ts_ns", "session_id"]].copy()
    z["net"] = labels[f"net_{side}"].iloc[rows].to_numpy()
    z = z[z.net > 0]
    z["cluster"] = ((z.session_id != z.session_id.shift()) | (z.ts_ns.diff() > 8_000_000_000)).cumsum()
    return z


def sampling(b, labels, ready):
    records = []
    for days, valid, suffix in FOLDS:
        boundary = int(b.data.loc[b.data.trade_date.isin(valid), "ts_ns"].min())
        all_rows = training_rows(b.data, labels, ready, days, boundary, stride_seconds=.000000001)
        clusters = {side: cluster_ids(b.data, labels, all_rows, side) for side in SIDES}
        for stride in (8, 1):
            rows, _, _ = fold_rows(b, labels, ready, suffix, stride)
            c = constants(b.data, labels, rows)
            for side in SIDES:
                z = clusters[side]
                captured = z[z.ts_ns.isin(b.times[rows])]
                records.append(dict(phase=suffix, stride_seconds=stride, side=side,
                                    training_rows=len(rows), filled=int(labels.filled.iloc[rows].sum()),
                                    profitable_samples=c[side]["positive"], all_profitable_points=len(z),
                                    all_profit_clusters=int(z.cluster.nunique()),
                                    captured_profit_clusters=int(captured.cluster.nunique()),
                                    avg_net_gain=c[side]["gain"], avg_net_loss=c[side]["loss"],
                                    breakeven=c[side]["loss"]/(c[side]["gain"]+c[side]["loss"])))
    csv(OUT / "采样覆盖与盈利片段.csv", pd.DataFrame(records))


def label_summary(b, labels, fixed, ready):
    records, coverage = [], []
    for day in DATES:
        day_mask = b.data.trade_date.eq(day).to_numpy()
        scope = day_mask & ready & eligible(b.data).to_numpy()
        coverage.append(dict(date=day, source_decisions=int(day_mask.sum()), common_history=int((day_mask & ready).sum()),
                             current_eligible=int(scope.sum()), history_coverage=float((day_mask & ready).sum()/day_mask.sum())))
        rows = np.flatnonzero(scope)
        for policy, table in (("take2_stop10", labels), ("fixed8", fixed)):
            table = table.set_index("ts_ns").loc[b.times[rows]].reset_index()
            for side in SIDES:
                y = table[f"net_{side}"]
                good = table.filled & np.isfinite(y)
                profit, loss = y[good & (y > 0)], y[good & (y <= 0)]
                records.append(dict(date=day, policy=policy, side=side, decision_points=len(rows),
                                    filled=int(table.filled.sum()), cancelled=int((~table.filled).sum()),
                                    unknown_exit=int((table.filled & ~np.isfinite(y)).sum()), profits=len(profit),
                                    mean_net=float(y.mean()), mean_gain=float(profit.mean()), mean_loss=float(-loss.mean()),
                                    max_net=float(y.max()), median_net=float(y.median()),
                                    holding_over8=int(((table[f"exit_{side}"]-table.entry_ns) > 8_000_000_000).sum())))
    csv(OUT / "共同域与覆盖率.csv", pd.DataFrame(coverage))
    csv(OUT / "固定八秒与路径标签.csv", pd.DataFrame(records))


def calibration_and_sensitivity(labels, selection):
    buckets, sensitivity, blocks = [], [], []
    from run16 import metric, past_tail
    for name in selection["models"]:
        s = pd.read_parquet(OUT / "adjusted" / f"{name}_final.parquet")
        v, lab = valid_scores(s, labels)
        for side in SIDES:
            for lo, hi in ((0., .01), (.01, .05), (.05, .2), (.2, 1.000001)):
                mask = lab.filled & v[f"p_{side}"].ge(lo) & v[f"p_{side}"].lt(hi)
                if not mask.any():
                    continue
                y = lab.loc[mask, f"net_{side}"]
                buckets.append(dict(model=name, side=side, low=lo, high=hi, samples=int(mask.sum()),
                                    avg_predicted_probability=float(v.loc[mask, f"p_{side}"].mean()),
                                    profit_rate=float((y > 0).mean()), mean_net=float(y.mean()),
                                    predicted_gain=float(v.loc[mask, f"gain_{side}"].mean()),
                                    predicted_loss=float(v.loc[mask, f"loss_{side}"].mean())))
        y = lab[["net_long", "net_short"]].to_numpy()
        p = v[["pred_long", "pred_short"]].to_numpy()
        profitable = y > 0
        ranked = np.where(profitable, p, -np.inf)
        high_row = np.unravel_index(ranked.argmax(), ranked.shape)[0]
        high_ts = int(v.ts_ns.iloc[high_row])
        masks = [("全部", np.ones(len(v), bool)), ("去掉最高排名盈利片段8秒", abs(v.ts_ns.to_numpy()-high_ts) > 8_000_000_000)]
        masks += [(f"去掉{day}", ~v.trade_date.eq(day).to_numpy()) for day in DATES[4:]]
        for case, keep in masks:
            result = metric(name, "final", v.loc[keep], labels)
            sensitivity.append(dict(model=name, case=case, samples=int(keep.sum()), payoff_lift=result["payoff_lift"],
                                     event_ap=result["event_ap"], removed_center_ns=str(high_ts) if "片段" in case else ""))
        frozen_threshold = past_tail(name, "final", s, labels)["tail_threshold"]
        side = p.argmax(axis=1)
        v["tail_pick"] = p.max(axis=1) > frozen_threshold
        v["chosen_net"] = y[np.arange(len(y)), side]
        v["block"] = v.ts_ns // 300_000_000_000
        for (day, session, block), g in v.groupby(["trade_date", "session_id", "block"], sort=True):
            picked = g.loc[g.tail_pick, "chosen_net"]
            tail = dict(tail_threshold=frozen_threshold, tail_samples=len(picked),
                        tail_mean=float(picked.mean()) if len(picked) else None,
                        tail_profit_rate=float((picked > 0).mean()) if len(picked) else None)
            if tail["tail_samples"]:
                blocks.append(dict(model=name, date=day, session=session, block=int(block), **tail))
    csv(OUT / "多空概率校准分组.csv", pd.DataFrame(buckets))
    csv(OUT / "敏感性诊断.csv", pd.DataFrame(sensitivity))
    csv(OUT / "历史高分五分钟块.csv", pd.DataFrame(blocks))


def stress(books, labels, selection):
    records = []
    for choice in selection["choices"]:
        name = choice["model"]
        s = pd.read_parquet(OUT / "adjusted" / f"{name}_final.parquet")
        for case, ex, fee in (("默认", EX, 0.), ("每边2跳", replace(EX, slip_ticks=2.), 0.),
                              ("延迟500ms", replace(EX, latency=.5), 0.), ("往返额外40元", EX, 40.)):
            t, audit = replay_strategy(s, books, choice["threshold"], ex, fee)
            if len(t):
                t["gross_cny"] = t.net_cny+t.fee_cny
                t["session_id"] = s.set_index("ts_ns").loc[t.decision_ns, "session_id"].to_numpy()
                # Summary function accepts the original trade schema; use the regular path for baseline.
            net = float(t.net_cny.sum()) if len(t) else 0.
            records.append(dict(model=name, scenario=case, trades=len(t), net_cny=net,
                                fee_cny=float(t.fee_cny.sum()) if len(t) else 0.,
                                win_rate=float((t.net_cny > 0).mean()) if len(t) else None, **audit))
            if len(t):
                csv(OUT / "trades" / f"stress_{name}_{case}.csv", t)
    csv(OUT / "执行成本压力.csv", pd.DataFrame(records))


def main():
    assert read(OUT / "training_complete.json")["completed"]
    b, labels, ready = context()
    selection = read(OUT / "frozen_selection.json")
    print("QUALITY", quality(), flush=True)
    sampling(b, labels, ready)
    books = joblib.load(ROOT / OLD["books_path"])
    fixed_path = OUT / "labels_fixed8_common.parquet"
    rows = np.flatnonzero(ready)
    if fixed_path.exists():
        fixed = pd.read_parquet(fixed_path)
    else:
        fixed = outcomes(b.data.iloc[rows], books, POLICIES["fixed8"])
        fixed.to_parquet(fixed_path, index=False)
    label_summary(b, labels, fixed, ready)
    print("FIXED8 REFERENCE", len(fixed), flush=True)
    calibration_and_sensitivity(labels, selection)
    stress(books, labels, selection)
    resources, epochs = [], []
    for path in sorted((OUT / "checkpoints").glob("*.json")):
        r = read(path)
        resources.append({k:v for k,v in r.items() if k not in ("files", "counts")})
        if path.stem.startswith("gru"):
            bundle = joblib.load(OUT / "models" / f"{path.stem}.joblib")
            for phase, entries in (("early_stop", bundle["early_history"]), ("refit", bundle["history"])):
                epochs += [dict(model=path.stem, phase=phase, **entry) for entry in entries]
    csv(OUT / "资源与耗时.csv", pd.DataFrame(resources))
    csv(LOG / "神经网络逐轮训练.csv", pd.DataFrame(epochs))
    dump(OUT / "diagnostics_complete.json", dict(completed=True, fixed8_rows=len(fixed), model_folds=len(resources)))
    print("DIAGNOSTICS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
