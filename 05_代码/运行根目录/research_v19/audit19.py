"""Verify source lineage, temporal isolation, arithmetic and quote-side executions."""

from common19 import *
from model19 import infer, magnitude_table
from run19 import freeze, predictions
from audit18 import replay, replay_one
from audit12 import compare_trades, average_precision


def main():
    plan = freeze()
    frame, labels = load_frame(), load_labels()
    np.testing.assert_array_equal(frame.ts_ns, labels.ts_ns)
    assert frame.ts_ns.is_unique and frame.ts_ns.is_monotonic_increasing
    assert np.isfinite(frame.select_dtypes(include="number").to_numpy()).all()
    books = joblib.load(ROOT / OLD["books_path"])
    source_checks = 0
    for base in ("cat_s8", "gru_60s"):
        for phase in (*DATES[2:4], "final"):
            raw = pd.read_parquet(BASE / "predictions" / f"{base}_{phase}.parquet")
            record = read(BASE / "checkpoints" / f"{base}_{phase}.json")
            assert max(record["last_decision_ns"], record["last_exit_ns"]) < int(raw.ts_ns.min())
            assert raw.ts_ns.is_unique
            short = "cat" if base == "cat_s8" else "gru"
            part = frame.set_index("ts_ns").loc[raw.ts_ns]
            for field in ("p_fill", "p_long", "p_short"):
                np.testing.assert_array_equal(part[f"raw_{short}_{field}"], raw[field])
            source_checks += 1
    bundles, prediction_rows = 0, 0
    split_records = []
    for path in sorted((OUT / "checkpoints").glob("*.json")):
        record = read(path)
        assert record["plan_hash"] == digest(OUT / "plan.json")
        for name, h in record["files"].items():
            assert digest(OUT / name) == h
        bundle = joblib.load(OUT / "models" / f"{record['id']}.joblib")
        fit, cal = bundle["training_rows"], bundle["calibration_rows"]
        x = design(frame.iloc[fit], CONFIGS[bundle["name"]]).to_numpy()
        np.testing.assert_allclose(bundle["scaler"].mean_, x.mean(axis=0))
        np.testing.assert_array_equal(bundle["low"], x.min(axis=0))
        np.testing.assert_array_equal(bundle["high"], x.max(axis=0))
        all_rows = bundle["all_historical_rows"]
        allowed = DATES[2:3] if bundle["phase"] == DATES[3] else DATES[2:4]
        assert frame.trade_date.iloc[all_rows].isin(allowed).all()
        assert (frame.ts_ns.iloc[all_rows]+10_000_000_000 < bundle["next_ns"]).all()
        resolved = labels[["exit_long", "exit_short", "occupied_ns"]].max(axis=1).fillna(0)
        assert (resolved.iloc[all_rows] < bundle["next_ns"]).all()
        if len(cal):
            boundary = bundle["inner_boundary_ns"]
            assert (frame.ts_ns.iloc[fit]+10_000_000_000 < boundary).all()
            assert (resolved.iloc[fit] < boundary).all()
            assert (frame.ts_ns.iloc[cal] >= boundary).all()
            assert not np.intersect1d(fit, cal).size
            assert bundle["magnitudes"] == magnitude_table(frame, labels, fit)
            for side in SIDES:
                model = bundle["heads"][f"event_{side}"]
                assert all(model["beta"][i+1] >= -1e-12 for i in model.get("nonnegative", []))
                assert abs(bundle["calibration"][side]["offset"]) <= 1.5
        saved = pd.read_parquet(OUT / "predictions" / f"{record['id']}.parquet")
        test = frame.set_index("ts_ns").loc[saved.ts_ns].reset_index()
        actual = infer(bundle, test)
        pd.testing.assert_frame_equal(actual, saved, atol=1e-10, rtol=1e-10)
        if len(cal):
            for side in SIDES:
                p, g, l = [saved[f"{key}_{side}"].to_numpy() for key in ("p_profit", "gain", "loss")]
                np.testing.assert_allclose(saved[f"pred_{side}"], saved.p_fill*(p*(g+l)-l), atol=1e-12)
                np.testing.assert_array_equal(saved[f"pred_{side}"] > 0, p > l/(g+l))
        split_records.append(dict(model=bundle["name"], phase=bundle["phase"], fit_rows=len(fit), calibration_rows=len(cal),
             fit_end=int(frame.ts_ns.iloc[fit].max()), fit_last_resolution=int(resolved.iloc[fit].max()),
             calibration_start=int(frame.ts_ns.iloc[cal].min()) if len(cal) else None,
             calibration_last_resolution=int(resolved.iloc[cal].max()) if len(cal) else None, test_start=int(saved.ts_ns.min())))
        bundles += 1
        prediction_rows += len(saved)
    csv(OUT / "时间隔离审计.csv", pd.DataFrame(split_records))
    points = set(labels.loc[(labels.net_long > 0) | (labels.net_short > 0), "ts_ns"])
    for _, g in frame.groupby("session_id", sort=False):
        points.update(g.ts_ns.iloc[np.unique(np.linspace(0, len(g)-1, 10).astype(int))])
    indexed, quote_checks = labels.set_index("ts_ns"), 0
    for row in frame[frame.ts_ns.isin(points)].itertuples(index=False):
        saved = indexed.loc[row.ts_ns]
        for side in SIDES:
            actual = replay_one(row, books[row.session_id], side, POLICY)
            assert actual["filled"] == saved.filled and actual["entry_state"] == saved.entry_state
            assert actual["occupied_ns"] == saved.occupied_ns
            if actual["filled"]:
                assert actual["entry_ns"] == saved.entry_ns
                assert actual["trigger_ns"] == saved[f"trigger_{side}"] and actual["reason"] == saved[f"reason_{side}"]
                if actual["exit_ns"] is None:
                    assert pd.isna(saved[f"exit_{side}"])
                else:
                    assert actual["exit_ns"] == saved[f"exit_{side}"]
                    for key, column in (("net_cny", "net"), ("entry_price", "open"), ("exit_price", "close"),
                                        ("path_min", "min"), ("path_max", "max"), ("path_drawdown", "drawdown")):
                        np.testing.assert_allclose(actual[key], saved[f"{column}_{side}"]*(TICK_VALUE if column == "net" else 1), atol=1e-7)
                    for key in ("entry_price", "exit_price"):
                        np.testing.assert_allclose(actual[key]/TICK, round(actual[key]/TICK), atol=1e-8)
            quote_checks += 1
    strategies, trades_count, metrics_count = 0, 0, 0
    for phase in (DATES[3], "final"):
        table = pd.read_csv(OUT / f"预测指标_{phase}.csv").set_index("model")
        for name in COMPARISONS:
            scores = predictions(name, phase, frame)
            actual, audit = replay(scores, books, POLICY)
            expected = pd.read_csv(OUT / "trades" / f"{name}_{phase}.csv")
            compare_trades(actual, expected)
            assert audit == read(OUT / "trades" / f"{name}_{phase}.json")
            lab = indexed.loc[scores.ts_ns].reset_index(drop=True)
            valid = eligible(scores).to_numpy() & np.isfinite(lab[["net_long", "net_short"]]).all(axis=1).to_numpy()
            y = lab.loc[valid, ["net_long", "net_short"]].to_numpy()
            for key, prefix, amount in (("event_ap", "event", None), ("payoff_ap", "pred", abs(y))):
                value = average_precision(y > 0, scores.loc[valid, [f"{prefix}_{s}" for s in SIDES]], amount)
                np.testing.assert_allclose(value, table.loc[name, key], atol=1e-12)
                metrics_count += 1
            if name in ("cat", "gru", "stack_base", "stack_rules"):
                historical = pd.read_csv(PREVIOUS / "trades" / f"{name}_take2_{phase}.csv")
                pd.testing.assert_frame_equal(expected, historical)
            strategies += 1
            trades_count += len(actual)
    for name, h in plan["protected"].items():
        assert digest(WORKSPACE / name) == h, name
    dump(OUT / "数据质量复核.json", dict(rows=len(frame), unique_timestamps=True, chronological=True,
         finite_inputs=True, aligned_labels=True, same_source_hashes=True,
         resolved_eligible_by_day={day: int((eligible(frame) & frame.trade_date.eq(day) & np.isfinite(labels[["net_long", "net_short"]]).all(axis=1)).sum()) for day in DATES[2:]},
         note="No new raw feed ingested. Original feed quality flags retained in v12; frozen feature lineage inherited from v16/v18."))
    result = dict(passed=True, source_folds=source_checks, model_bundles=bundles, prediction_rows_replayed=prediction_rows,
                  quote_side_checks=quote_checks, strategy_replays=strategies, trades_replayed=trades_count,
                  ranking_metrics=metrics_count, protected_files=len(plan["protected"]), independent_unseen=False)
    dump(OUT / "audit.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
