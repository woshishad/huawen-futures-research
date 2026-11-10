"""Verify strict target horizon, causal fit lineage and executable strategy replay."""

from common21 import *
from prepare21 import freeze
from model21 import infer
from run21 import forecasts
from audit20 import independent_replay


def independently_measure(times, bid, ask, t):
    past = (times >= t-8_000_000_000) & (times <= t)
    pm = (bid[past]+ask[past])/2.
    result = dict(past_range8=float(pm.max()-pm.min()), past_rv8=float(np.sqrt(sum(float(b-a)**2 for a, b in zip(pm[:-1], pm[1:])))))
    before_end = np.flatnonzero((times >= t) & (times <= t+8_000_000_000))
    confirm = np.flatnonzero(times >= t+8_000_000_000)
    if not len(confirm) or len(before_end) <= 1:
        return dict(result, resolved=False)
    end = int(confirm[0])
    if times[end] > t+10_000_000_000 or times[before_end[-1]] < t+7_000_000_000:
        return dict(result, resolved=False)
    observed_times = times[(times >= t) & (times <= times[end])]
    if any(b-a > 2_000_000_000 for a, b in zip(observed_times[:-1], observed_times[1:])):
        return dict(result, resolved=False)
    mid = (bid[before_end]+ask[before_end])/2.
    delta = float(mid[-1]-mid[0])
    return dict(result, resolved=True, range8=float(max(mid)-min(mid)), rv8=float(np.sqrt(sum(float(b-a)**2 for a, b in zip(mid[:-1], mid[1:])))),
                delta8=delta, direction=2 if delta >= 1 else 0 if delta <= -1 else 1, last_label_ns=int(times[end]))


def main():
    plan = freeze()
    b, _, ready = context()
    lab = pd.read_parquet(OUT / "方向振幅标签.parquet")
    np.testing.assert_array_equal(lab.ts_ns, b.times)
    assert lab.ts_ns.is_unique and lab.ts_ns.is_monotonic_increasing
    books = joblib.load(ROOT / OLD["books_path"])
    target_checks = 0
    for sid, group in b.data.groupby("session_id", sort=False):
        times, bid, ask, _, _ = book_arrays(books[sid])
        sample = set(group.index[np.unique(np.linspace(0, len(group)-1, min(41, len(group))).astype(int))])
        sample.update(group.index[lab.loc[group.index, "range8"].ge(8)].tolist()[:15])
        sample.update(group.index[~lab.loc[group.index, "resolved"]].tolist()[:10])
        for row in sorted(sample):
            actual = independently_measure(times, bid, ask, int(b.times[row]))
            for key, value in actual.items():
                np.testing.assert_allclose(lab[key].iloc[row], value, atol=1e-10)
            i = int(np.flatnonzero(times == b.times[row])[0])
            prefix = independently_measure(times[:i+1], bid[:i+1], ask[:i+1], int(b.times[row]))
            for key in ("past_range8", "past_rv8"):
                np.testing.assert_allclose(prefix[key], actual[key])
            target_checks += 1
    models, predicted_rows = 0, 0
    for phase in FOLDS:
        days, test_days = FOLDS[phase]
        for task in ("direction", "range"):
            record = read(OUT / "checkpoints" / f"{task}_{phase}.json")
            assert record["plan_hash"] == digest(OUT / "plan.json")
            for name, h in record["files"].items():
                assert digest(OUT / name) == h
            bundle = joblib.load(OUT / "models" / f"{task}_{phase}.joblib")
            rows = bundle["training_rows"]
            assert b.data.trade_date.iloc[rows].isin(days).all() and ready[rows].all()
            assert eligible(b.data.iloc[rows]).all() and lab.resolved.iloc[rows].all()
            assert (lab.last_label_ns.iloc[rows] < bundle["next_ns"]).all()
            assert (b.times[rows]+10_000_000_000 < bundle["next_ns"]).all()
            assert not any(key in bundle["features"] for key in ("range8", "direction", "delta8", "resolved", "last_label_ns"))
            saved = pd.read_parquet(OUT / "predictions" / f"{task}_{phase}.parquet")
            test = pd.Index(b.times).get_indexer(saved.ts_ns)
            assert b.data.trade_date.iloc[test].isin(test_days).all()
            x = feature_matrix(b, lab, test)
            p = infer(bundle, x)
            expected = saved.predicted_range8.to_numpy() if task == "range" else saved[["p_down", "p_flat", "p_up"]].to_numpy()
            np.testing.assert_allclose(expected, p, atol=1e-10)
            np.testing.assert_array_equal(x[:, -2:], lab.iloc[test][["past_range8", "past_rv8"]].to_numpy(np.float32))
            models += 1
            predicted_rows += len(test)
    strategies, trades_count, gate_checks = 0, 0, 0
    for phase in (DATES[3], "final"):
        f = forecasts(phase).set_index("ts_ns")
        for entry in ENTRIES:
            source = pd.read_parquet(PREVIOUS / "signals" / f"{entry}_{phase}.parquet")
            aligned = f.loc[source.ts_ns]
            base_long = source.pred_long.to_numpy() >= source.pred_short.to_numpy()
            required = cost_ticks(source)+1.
            for variant in VARIANTS:
                saved = pd.read_parquet(OUT / "signals" / f"{entry}_{variant}_{phase}.parquet")
                for side, col, chosen in (("long", "p_up", base_long), ("short", "p_down", ~base_long)):
                    values = source[f"pred_{side}"].to_numpy()
                    allow = np.ones(len(values), bool) if variant == "base" else (aligned[col].to_numpy() > .5) & chosen
                    if variant in ("past_amplitude", "predicted_amplitude"):
                        field = "past_range8" if variant == "past_amplitude" else "predicted_range8"
                        allow &= aligned[field].to_numpy() >= required
                    np.testing.assert_array_equal(saved[f"pred_{side}"], np.where(allow, values, -1.))
                    gate_checks += len(values)
                # Future label validity is not read in any gate.
                for policy, settings in POLICIES.items():
                    expected = pd.read_csv(OUT / "trades" / f"{entry}_{variant}_{policy}_{phase}.csv")
                    actual, audit = independent_replay(saved, books, settings)
                    assert len(actual) == len(expected)
                    if len(actual):
                        pd.testing.assert_frame_equal(actual, expected[actual.columns], check_dtype=False, atol=1e-7, rtol=1e-12)
                    assert audit == read(OUT / "trades" / f"{entry}_{variant}_{policy}_{phase}.json")
                    if variant == "base":
                        previous = pd.read_csv(PREVIOUS / "trades" / f"{entry}_{policy}_{phase}.csv")
                        pd.testing.assert_frame_equal(previous, expected)
                    trades_count += len(actual)
                    strategies += 1
        print("REPLAY", phase, strategies, trades_count, flush=True)
    for name, h in plan["protected"].items():
        assert digest(WORKSPACE / name) == h, name
    result = dict(passed=True, target_points=target_checks, model_bundles=models, prediction_rows_replayed=predicted_rows,
                  signal_side_values_checked=gate_checks, strategy_replays=strategies, trades_replayed=trades_count,
                  protected_files=len(plan["protected"]), independent_unseen=False)
    dump(OUT / "audit.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
