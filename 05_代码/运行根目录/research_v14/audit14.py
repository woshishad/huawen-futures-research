"""独立核对完整序列、时间边界、评分与原始盘口撮合，不重新训练树。"""

from common14 import *
from sequence14 import indexed_stream, MatrixBuilder, training_rows, RAW, PRICE, LEVEL, CHANNELS, CAPACITY
from model14 import predict, calibrator, apply_calibration
from sc_data_research import read_raw, prepare_stream
from audit12 import average_precision, replay_strategy, compare_trades, check_labels
from common11 import OLD
from dataclasses import replace
import gc


def check_windows(stream, data, builder):
    """直接布尔筛选实际时间区间，逐字段核验所有存在的快照。"""
    checks = 0
    complete = builder.indices[120][3] & builder.indices[60][3]
    for day in DATES:
        candidates = np.flatnonzero(data.trade_date.eq(day).to_numpy() & complete)
        rows = np.unique(candidates[np.linspace(0, len(candidates) - 1, 9).astype(int)])
        for seconds in (60, 120):
            matrix = builder.matrix(rows, seconds)
            for i, row in enumerate(rows):
                t = int(data.ts_ns.iloc[row])
                now = stream[stream.ts_ns.eq(t)].iloc[0]
                history = stream[(stream.block_id == now.block_id) &
                                 stream.ts_ns.between(t - seconds * 10**9, t)].iloc[::-1]
                z = matrix[i, :CAPACITY[seconds] * len(CHANNELS)].reshape(CAPACITY[seconds], -1)
                n = len(history)
                assert z[:, -1].sum() == n and (z[n:] == 0).all()
                mid = (now.bid_price1 + now.ask_price1) / 2
                for j, name in enumerate(RAW):
                    expected = history[name].to_numpy(float)
                    if name in PRICE:
                        expected = (expected - mid) / TICK
                    elif name in LEVEL:
                        anchor = now.open_interest if name == "pre_open_interest" else now[name]
                        expected = (expected - anchor) / (1000 if name == "trade_balance" else 1)
                    np.testing.assert_array_equal(z[:n, j], expected.astype(np.float32))
                    checks += n
                np.testing.assert_array_equal(z[:n, len(RAW)], ((t - history.ts_ns.to_numpy()) / 1e9).astype(np.float32))
        # 每日中途截断后，所选时点的输入必须与全量序列完全相同。
        row = int(rows[len(rows) // 2])
        cutoff = int(data.ts_ns.iloc[row])
        prefix = MatrixBuilder(stream[stream.ts_ns <= cutoff].reset_index(drop=True), data.iloc[[row]].reset_index(drop=True))
        for seconds in (0, 60, 120):
            np.testing.assert_array_equal(prefix.matrix([0], seconds), builder.matrix([row], seconds))
    return checks


def main():
    """训练完成后串行审计，避免宽矩阵和训练进程竞争内存。"""
    assert read(OUT / "complete.json")["completed"]
    plan = read(OUT / "plan.json")
    for name, expected in {**plan["inputs"], **plan["code"], **plan["raw_inputs"]}.items():
        assert digest(ROOT / name) == expected, name
    data, labels = load_data(), load_labels()
    stream = pd.read_parquet(OUT / "stream.parquet")
    rebuilt = indexed_stream(prepare_stream(read_raw()))
    pd.testing.assert_frame_equal(stream, rebuilt)
    del rebuilt
    builder = MatrixBuilder(stream, data)
    ready = builder.indices[60][3] & builder.indices[120][3]
    fields_checked = check_windows(stream, data, builder)
    print(f"完整窗口逐字段核验 {fields_checked} 项，七日前缀均一致", flush=True)
    np.testing.assert_array_equal(data.ts_ns, labels.ts_ns)
    checked, prediction_rows_checked = 0, 0
    boundaries = []
    for checkpoint in sorted((OUT / "checkpoints").glob("*.json")):
        c = read(checkpoint)
        assert c["plan_hash"] == digest(OUT / "plan.json")
        for name, expected in c["files"].items():
            assert digest(OUT / name) == expected, name
        stem = c["id"]
        b = joblib.load(OUT / "models" / f"{stem}.joblib")
        suffix = stem.rsplit("_", 1)[-1]
        days, valid, _ = next(f for f in FOLDS if f[2] == suffix)
        first = int(data.loc[data.trade_date.isin(valid), "ts_ns"].min())
        rows = training_rows(data, labels, ready, days, first)
        np.testing.assert_array_equal(rows, b["training_rows"])
        assert b["dates"] == days and b["next_ns"] == first
        assert max(b["last_decision_ns"] + 10**10, b["last_exit_ns"]) < first
        raw = pd.read_parquet(OUT / "predictions" / f"{stem}.parquet")
        expected_rows = np.flatnonzero(data.trade_date.isin(valid).to_numpy() & ready)
        np.testing.assert_array_equal(raw.ts_ns, data.ts_ns.iloc[expected_rows])
        sample = np.unique(np.linspace(0, len(expected_rows) - 1, 32).astype(int))
        actual = predict(b, builder, expected_rows[sample])
        pd.testing.assert_frame_equal(actual, raw.iloc[sample].reset_index(drop=True), atol=1e-10, rtol=1e-10)
        prediction_rows_checked += len(sample)
        previous = [key for _, _, key in FOLDS if key != "final" and (suffix == "final" or key < suffix)]
        history = [pd.read_parquet(OUT / "predictions" / f"{b['config']['id']}_{key}.parquet") for key in previous]
        cal = calibrator(pd.concat(history, ignore_index=True), labels) if history else None
        stored = joblib.load(OUT / "calibration" / f"{stem}.joblib")
        if cal is None:
            assert stored is None
        else:
            assert max(cal["last_ns"], cal["last_exit_ns"]) < int(raw.ts_ns.min())
            for key, model in cal["models"].items():
                if model is None:
                    assert stored["models"][key] is None
                else:
                    np.testing.assert_allclose(model.coef_, stored["models"][key].coef_, atol=1e-12)
                    np.testing.assert_allclose(model.intercept_, stored["models"][key].intercept_, atol=1e-12)
        adjusted = pd.read_parquet(OUT / "adjusted" / f"{stem}.parquet")
        pd.testing.assert_frame_equal(apply_calibration(raw, cal), adjusted, atol=1e-10, rtol=1e-10)
        lab = labels.iloc[rows]
        days_count = data.iloc[rows].trade_date.value_counts()
        w = data.iloc[rows].trade_date.map((len(rows) / len(days_count)) / days_count).to_numpy(float)
        for side in SIDES:
            y = lab[f"net_{side}"].to_numpy(float)
            for label, keep, sign in (("gain", lab.filled.to_numpy(bool) & (y > 0), 1),
                                      ("loss", lab.filled.to_numpy(bool) & (y <= 0), -1)):
                expected = float(np.average(sign * y[keep], weights=w[keep])) if keep.any() else 0.
                np.testing.assert_allclose(b["components"][f"{label}_{side}"]["constant"], expected)
        assert b["feature_names"] == builder.feature_names(b["config"]["seconds"])
        boundaries.append(dict(model=stem, rows=len(rows), last_decision_ns=b["last_decision_ns"],
                               last_exit_ns=b["last_exit_ns"], first_prediction_ns=first))
        checked += 1
        print(f"模型边界、预测抽检和全量校准 {checked}/27 {stem}", flush=True)
        del b, raw, adjusted, actual
        gc.collect()
    assert checked == 27
    csv(OUT / "训练边界核验.csv", pd.DataFrame(boundaries))
    selection = read(OUT / "frozen_selection.json")
    early = pd.read_csv(OUT / "早期预测指标.csv")
    ranked = early.groupby(["seconds", "model"]).payoff_lift.agg(["mean", "std"]).reset_index()
    ranked["score"] = ranked["mean"] - .25 * ranked["std"]
    chosen = ranked.sort_values(["score", "model"], ascending=[False, True], kind="stable").groupby("seconds").head(1).model.tolist()
    assert chosen == selection["selected"]
    measures = pd.concat([early, pd.read_csv(OUT / "最终预测指标.csv")], ignore_index=True)
    metric_count = 0
    scores_by_key = {}
    final_times = data.loc[data.trade_date.isin(DATES[4:]).to_numpy() & ready, "ts_ns"]
    for r in measures.itertuples(index=False):
        suffix = "final" if r.phase in DATES[4:] else r.phase
        key = (r.model, suffix)
        if key not in scores_by_key:
            scores_by_key[key] = (reference("final").set_index("ts_ns").loc[final_times].reset_index()
                                 if r.model == "v11_cat_reference" else pd.read_parquet(OUT / "adjusted" / f"{r.model}_{suffix}.parquet"))
        s = scores_by_key[key]
        if r.phase in DATES[4:]:
            s = s[s.trade_date == r.phase]
        lab = labels.set_index("ts_ns").loc[s.ts_ns]
        keep = eligible(s).to_numpy() & np.isfinite(lab[["net_long", "net_short"]]).all(axis=1).to_numpy()
        y = lab[["net_long", "net_short"]].to_numpy(float)[keep]
        net = s[["pred_long", "pred_short"]].to_numpy(float)[keep]
        event = s[["event_long", "event_short"]].to_numpy(float)[keep]
        for expected, actual in ((r.event_ap, average_precision(y > 0, event)),
                                 (r.payoff_ap, average_precision(y > 0, net, abs(y))),
                                 (r.payoff_base, np.maximum(y, 0).sum() / abs(y).sum())):
            np.testing.assert_allclose(expected, actual, rtol=1e-8, atol=1e-12)
        metric_count += 1
    books = joblib.load(ROOT / OLD["books_path"])
    label_count = check_labels(data, labels, books)
    results = pd.concat([pd.read_csv(OUT / "早期策略回测.csv"), pd.read_csv(OUT / "最终策略回测.csv")])
    actual_trades = 0
    for r in results.itertuples(index=False):
        scores = scores_by_key[(r.model, r.phase)]
        actual, audit = replay_strategy(scores, books, r.threshold)
        saved = pd.read_csv(OUT / "trades" / f"{r.model}_{r.phase}.csv")
        compare_trades(actual, saved)
        assert audit == read(OUT / "trades" / f"{r.model}_{r.phase}.json")
        assert r.trades == len(actual)
        np.testing.assert_allclose(r.net_cny, actual.net_cny.sum() if len(actual) else 0, atol=1e-7)
        actual_trades += len(actual)
    pressure = []
    for r in results[results.phase == "final"].itertuples(index=False):
        for name, ex, fee in (("延迟500ms", replace(EX, latency=.5), 0),
                              ("每边2跳滑点", replace(EX, slip_ticks=2), 0),
                              ("额外往返40元", EX, 40)):
            trades, audit = replay_strategy(scores_by_key[(r.model, "final")], books, r.threshold, ex, fee)
            pressure.append(dict(model=r.model, scenario=name, trades=len(trades),
                                 net_cny=float(trades.net_cny.sum()) if len(trades) else 0.,
                                 unresolved_positions=audit["unresolved_positions"]))
    csv(OUT / "执行压力回测.csv", pd.DataFrame(pressure))
    # 先前交付只读核验，防止新实验无意覆盖旧训练和报告。
    old_manifest = read(ROOT / "output_v13/本轮最终清单.json")
    for name, expected in old_manifest.items():
        assert digest(ROOT / name) == expected, name
    result = dict(status="通过", model_folds=checked, prediction_rows_sample_checked=prediction_rows_checked,
                  complete_window_field_checks=fields_checked, prefix_days=7, calibrated_flows_checked=27,
                  metrics_checked=metric_count, strategy_folds_checked=len(results), actual_trades_checked=actual_trades,
                  label_side_checks=label_count, old_v13_files_checked=len(old_manifest),
                  independent_unseen=False, tree_training_performed=False)
    dump(OUT / "audit.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
