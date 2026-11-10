"""核对每个历史位置的全因子值、训练边界、模型输出与独立盘口撮合。"""

from common15 import *
from sequence15 import load_builder, metadata, training_rows
from model15 import predict, calibrator, apply_calibration
from sequence14 import indexed_stream
from sc_data_research import read_raw, prepare_stream
from audit12 import average_precision, replay_strategy, compare_trades, check_labels
from common11 import OLD
import gc


def check_factor_windows(builder, stream):
    """独立按原始行情时间布尔筛选，匹配各时点的438列冻结因子。"""
    d, checks, snapshots = builder.data, 0, 0
    source = pd.read_parquet(ROOT / "output_v13/data.parquet", columns=["ts_ns"] + FEATURES).set_index("ts_ns")
    for start in range(0, len(d), 2048):
        expected = source.iloc[start:start + 2048].to_numpy(np.float32)
        np.testing.assert_array_equal(builder.values[start:start + len(expected)], expected)
    for day in DATES:
        rows = np.flatnonzero(d.trade_date.eq(day).to_numpy() & builder.indices[120][3])
        rows = np.unique(rows[np.linspace(0, len(rows) - 1, 7).astype(int)])
        for sec in (60, 120):
            actual = builder.matrix(rows, sec).reshape(len(rows), CAPACITY[sec], len(CHANNELS))
            for j, row in enumerate(rows):
                t = int(d.ts_ns.iloc[row])
                history = stream[stream.ts_ns.between(t - sec * 10**9, t)].iloc[::-1]
                assert history.block_id.nunique() == 1
                assert source.index.get_indexer(history.ts_ns).min() >= 0
                expected = source.loc[history.ts_ns].to_numpy(np.float32)
                n = len(expected)
                np.testing.assert_array_equal(actual[j, :n, :438], expected)
                np.testing.assert_array_equal(actual[j, :n, -3], ((t - history.ts_ns.to_numpy()) / 1e9).astype(np.float32))
                np.testing.assert_array_equal(actual[j, :n, -2], history.gap_seconds.to_numpy(np.float32))
                assert actual[j, :, -1].sum() == n and (actual[j, n:] == 0).all()
                checks += n * 438
                snapshots += n
    return checks, snapshots


def scores_for(name, suffix, times=None):
    """旧版输出仅按本轮相同时点取子集，不重训、不改写。"""
    if name == "v11_cat_reference":
        return reference("final").set_index("ts_ns").loc[times].reset_index()
    if name == "v14_extra_current_reference":
        return pd.read_parquet(ROOT / "output_v14/adjusted/extra_0s_final.parquet").set_index("ts_ns").loc[times].reset_index()
    return pd.read_parquet(OUT / "adjusted" / f"{name}_{suffix}.parquet")


def main():
    """训练完成才核验，不与大矩阵训练抢占内存。"""
    assert read(OUT / "complete.json")["completed"]
    plan = read(OUT / "plan.json")
    for name, expected in {**plan["inputs"], **plan["code"]}.items():
        assert digest(ROOT / name) == expected, name
    assert digest(ROOT / "research_v14/model14.py") == plan["reused_classifier_hash"]
    b, labels = load_builder(), load_labels()
    d = b.data
    np.testing.assert_array_equal(d.ts_ns, labels.ts_ns)
    stream = indexed_stream(prepare_stream(read_raw()))
    source_meta = pd.read_parquet(ROOT / "output_v13/data.parquet", columns=META)
    pd.testing.assert_frame_equal(metadata(source_meta, stream), d)
    values_checked, snapshots = check_factor_windows(b, stream)
    del stream, source_meta
    gc.collect()
    print(f"完整438因子窗口核对 {values_checked} 项，历史快照 {snapshots} 条", flush=True)
    ready = b.indices[60][3] & b.indices[120][3]
    model_count, sample_count = 0, 0
    for path in sorted((OUT / "checkpoints").glob("*.json")):
        checkpoint = read(path)
        assert checkpoint["plan_hash"] == digest(OUT / "plan.json")
        for name, expected in checkpoint["files"].items():
            assert digest(OUT / name) == expected, name
        stem = checkpoint["id"]
        bundle = joblib.load(OUT / "models" / f"{stem}.joblib")
        suffix = stem.rsplit("_", 1)[-1]
        days, valid, _ = next(f for f in FOLDS if f[2] == suffix)
        first = int(d.loc[d.trade_date.isin(valid), "ts_ns"].min())
        train_rows = training_rows(d, labels, ready, days, first)
        np.testing.assert_array_equal(train_rows, bundle["training_rows"])
        assert max(bundle["last_decision_ns"] + 10**10, bundle["last_exit_ns"]) < first == bundle["next_ns"]
        assert bundle["features"] == FEATURES and bundle["factors_per_step"] == 438
        width = b.width(bundle["config"]["seconds"])
        assert bundle["dimensions"] == width
        for model in bundle["components"].values():
            if not isinstance(model, dict):
                # CatBoost经序列化后通用n_features_in_可能为0，原生名称列表仍保留完整输入模式。
                actual_width = len(model.feature_names_) if bundle["config"]["kind"] == "cat" else model.n_features_in_
                assert actual_width == width
        rows = np.flatnonzero(d.trade_date.isin(valid).to_numpy() & ready)
        stored = pd.read_parquet(OUT / "predictions" / f"{stem}.parquet")
        np.testing.assert_array_equal(stored.ts_ns, d.ts_ns.iloc[rows])
        sample = np.unique(np.linspace(0, len(rows) - 1, 24).astype(int))
        pd.testing.assert_frame_equal(predict(bundle, b, rows[sample]), stored.iloc[sample].reset_index(drop=True), atol=1e-10, rtol=1e-10)
        previous = [day for day in DATES[2:4] if suffix == "final" or day < suffix]
        history = [pd.read_parquet(OUT / "predictions" / f"{bundle['config']['id']}_{day}.parquet") for day in previous]
        cal = calibrator(pd.concat(history, ignore_index=True), labels) if history else None
        adjusted = pd.read_parquet(OUT / "adjusted" / f"{stem}.parquet")
        pd.testing.assert_frame_equal(apply_calibration(stored, cal), adjusted, atol=1e-10, rtol=1e-10)
        cached = np.load(OUT / "matrices" / f"{bundle['config']['seconds']}s_{suffix}.npy", mmap_mode="r")
        sample_train = np.unique(np.linspace(0, len(train_rows) - 1, 9).astype(int))
        np.testing.assert_array_equal(cached[sample_train], b.matrix(train_rows[sample_train], bundle["config"]["seconds"]))
        model_count += 1
        sample_count += len(sample)
        print(f"模型输入维度、边界和预测抽检 {model_count}/27 {stem}", flush=True)
        del bundle, stored, adjusted, cached
        gc.collect()
    assert model_count == 27
    early = pd.read_csv(OUT / "早期预测指标.csv")
    ranked = early.groupby(["seconds", "model"]).payoff_lift.agg(["mean", "std"]).reset_index()
    ranked["score"] = ranked["mean"] - .25 * ranked["std"]
    selected = ranked.sort_values(["score", "model"], ascending=[False, True], kind="stable").groupby("seconds").head(1).model.tolist()
    frozen = read(OUT / "frozen_selection.json")
    assert selected == frozen["selected"]
    final_times = d.loc[d.trade_date.isin(DATES[4:]).to_numpy() & ready, "ts_ns"]
    scores, metric_count = {}, 0
    for r in pd.concat([early, pd.read_csv(OUT / "最终预测指标.csv")]).itertuples(index=False):
        suffix = "final" if r.phase in DATES[4:] else r.phase
        key = (r.model, suffix)
        if key not in scores:
            scores[key] = scores_for(r.model, suffix, final_times)
        s = scores[key]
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
            np.testing.assert_allclose(expected, actual, atol=1e-12, rtol=1e-8)
        metric_count += 1
    books = joblib.load(ROOT / OLD["books_path"])
    label_checks = check_labels(d, labels, books)
    results = pd.concat([pd.read_csv(OUT / "早期策略回测.csv"), pd.read_csv(OUT / "最终策略回测.csv")])
    trade_count = 0
    for r in results.itertuples(index=False):
        actual, audit = replay_strategy(scores[(r.model, r.phase)], books, r.threshold)
        saved = pd.read_csv(OUT / "trades" / f"{r.model}_{r.phase}.csv")
        compare_trades(actual, saved)
        assert audit == read(OUT / "trades" / f"{r.model}_{r.phase}.json")
        assert r.trades == len(actual)
        np.testing.assert_allclose(r.net_cny, float(actual.net_cny.sum()) if len(actual) else 0., atol=1e-7)
        trade_count += len(actual)
    old = read(ROOT / "output_v14/本轮最终清单.json")
    for name, expected in old.items():
        assert digest(ROOT / name) == expected, name
    result = dict(status="通过", full_factor_values_checked=values_checked, history_snapshots_checked=snapshots,
                  source_factor_values_checked=len(d) * 438, model_folds=model_count, prediction_rows_sample_checked=sample_count,
                  metrics_checked=metric_count, strategy_folds_checked=len(results), actual_trades_checked=trade_count,
                  label_side_checks=label_checks, old_files_checked=len(old), independent_unseen=False, tree_training_performed=False)
    dump(OUT / "audit.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
