"""Independent quote-target, model-lineage and full-policy replay checks."""

from common22 import *
from prepare22 import freeze
from model22 import predict
from audit20 import independent_replay
from audit21 import independently_measure


def independent_target(row, quotes, old):
    t, delay = int(row.ts_ns), int(EX.latency*1e9)
    times = quotes.ts_ns.to_numpy(np.int64)
    bid = np.rint(quotes.bid_price1.to_numpy()/TICK).astype(np.int64)
    ask = np.rint(quotes.ask_price1.to_numpy()/TICK).astype(np.int64)
    result = dict(resolved=False, filled=False)
    measured = independently_measure(times, bid, ask, t)
    assert measured["resolved"] == old.resolved
    if not measured["resolved"]:
        return result
    choices = np.flatnonzero(times >= t+delay)
    if not len(choices) or times[choices[0]] > t+delay+int(EX.entry_timeout*1e9):
        return result
    e = int(choices[0])
    if row.spread > EX.max_spread+1e-6 or row.close_ns-t <= 20_000_000_000:
        return result
    if ask[e]-bid[e] > EX.max_spread or min(quotes.bid_volume1.iloc[e], quotes.ask_volume1.iloc[e]) < 1:
        return result
    result.update(filled=True, entry_ns=int(times[e]))
    exit_indices = []
    for k in range(e, len(times)):
        if times[k] > t+8_000_000_000:
            break
        later = np.flatnonzero(times >= int(times[k])+delay)
        if len(later) and times[later[0]] <= t+8_000_000_000 and later[0] > e:
            exit_indices.append(int(later[0]))
    if not exit_indices:
        return result
    for side in SIDES:
        sign = 1 if side == "long" else -1
        opening = int(ask[e]+EX.slip_ticks if sign == 1 else bid[e]-EX.slip_ticks)
        net_values = []
        for x in exit_indices:
            closing = int(bid[x]-EX.slip_ticks if sign == 1 else ask[x]+EX.slip_ticks)
            net_values.append(sign*(closing-opening)-sum(FEES.round_trip(row.trade_date, row.trade_date))/TICK_VALUE)
        event = 0
        for value in net_values:
            if value <= -10:
                break
            if value >= 2:
                event = 1
                break
        result.update({f"mfe_net_{side}": max(net_values), f"mae_net_{side}": max(0., -min(net_values)),
                       f"profit_before_stop_{side}": event})
    return dict(result, resolved=True, exit_choices=len(set(exit_indices)))


def main():
    plan = freeze()
    b, _, ready = context()
    lab = pd.read_parquet(OUT / "多空净空间标签.parquet")
    old = pd.read_parquet(PRIOR21 / "方向振幅标签.parquet")
    books = joblib.load(ROOT / OLD["books_path"])
    np.testing.assert_array_equal(b.times, lab.ts_ns)
    np.testing.assert_array_equal(b.times, old.ts_ns)
    assert lab.ts_ns.is_unique and lab.ts_ns.is_monotonic_increasing
    target_checks = 0
    for sid, group in b.data.groupby("session_id", sort=False):
        sample = set(group.index[np.unique(np.linspace(0, len(group)-1, min(31, len(group))).astype(int))])
        for side in SIDES:
            sample.update(group.index[lab.loc[group.index, f"mfe_net_{side}"].gt(0)].tolist()[:12])
        sample.update(group.index[lab.loc[group.index, "reason"].eq("entry_cancelled")].tolist()[:8])
        for index in sorted(sample):
            result = independent_target(b.data.iloc[index], books[sid], old.iloc[index])
            for name, value in result.items():
                if name == "entry_ns":
                    assert int(lab[name].iloc[index]) == value
                else:
                    np.testing.assert_allclose(lab[name].iloc[index], value, atol=1e-10)
            target_checks += 1
    print("TARGETS", target_checks, flush=True)
    model_count, prediction_count = 0, 0
    for phase, (days, test_days) in FOLDS.items():
        for task in TASKS:
            record = read(OUT / "checkpoints" / f"{task}_{phase}.json")
            assert record["plan_hash"] == digest(OUT / "plan.json")
            for name, h in record["files"].items():
                assert digest(OUT / name) == h
            bundle = joblib.load(OUT / "models" / f"{task}_{phase}.joblib")
            rows = bundle["training_rows"]
            assert ready[rows].all() and lab.resolved.iloc[rows].all() and eligible(b.data.iloc[rows]).all()
            assert b.data.trade_date.iloc[rows].isin(days).all()
            assert (lab.last_label_ns.iloc[rows] < bundle["next_ns"]).all()
            assert (b.times[rows]+10_000_000_000 < bundle["next_ns"]).all()
            assert bundle["features"] == FEATURES+["past_range8", "past_rv8"]
            saved = pd.read_parquet(OUT / "predictions" / f"{task}_{phase}.parquet")
            test = pd.Index(b.times).get_indexer(saved.ts_ns)
            assert b.data.trade_date.iloc[test].isin(test_days).all()
            x = feature_matrix(b, old, test)
            np.testing.assert_allclose(predict(bundle, x), saved[task], atol=1e-10)
            model_count += 1
            prediction_count += len(test)
        print("MODELS", phase, model_count, flush=True)
    strategies, records, gates = 0, 0, 0
    for phase in (DATES[3], "final"):
        f = forecasts(phase).set_index("ts_ns")
        for entry in ENTRIES:
            original = pd.read_parquet(PRIOR20 / "signals" / f"{entry}_{phase}.parquet")
            aligned = f.loc[original.ts_ns]
            preferred = original.pred_long.ge(original.pred_short).to_numpy()
            for variant in VARIANTS:
                saved = pd.read_parquet(OUT / "signals" / f"{entry}_{variant}_{phase}.parquet")
                for side, p, chosen in (("long", "p_up", preferred), ("short", "p_down", ~preferred)):
                    allow = chosen & aligned[p].gt(.5).to_numpy()
                    if variant == "predicted_amplitude":
                        allow &= aligned.predicted_range8.to_numpy() >= cost_ticks(original)+1
                    if variant == "mean_space":
                        allow &= aligned[f"mfe_mean_{side}"].gt(0).to_numpy()
                    if variant in ("upper_space", "upper_risk"):
                        allow &= aligned[f"mfe_q80_{side}"].ge(1).to_numpy()
                    if variant == "upper_risk":
                        allow &= aligned[f"mae_q80_{side}"].le(10).to_numpy()
                    expected = np.where(allow, original[f"pred_{side}"], -1.)
                    np.testing.assert_array_equal(saved[f"pred_{side}"], expected)
                    gates += len(saved)
                for policy, settings in POLICIES.items():
                    expected = pd.read_csv(OUT / "trades" / f"{entry}_{variant}_{policy}_{phase}.csv")
                    actual, audit = independent_replay(saved, books, settings)
                    assert len(actual) == len(expected)
                    if len(actual):
                        pd.testing.assert_frame_equal(actual, expected[actual.columns], check_dtype=False, atol=1e-7, rtol=1e-12)
                    assert audit == read(OUT / "trades" / f"{entry}_{variant}_{policy}_{phase}.json")
                    if variant in ("direction", "predicted_amplitude"):
                        pd.testing.assert_frame_equal(expected, pd.read_csv(PRIOR21 / "trades" / f"{entry}_{variant}_{policy}_{phase}.csv"))
                    strategies += 1
                    records += len(actual)
        print("REPLAYS", phase, strategies, records, flush=True)
    for name, h in plan["protected"].items():
        assert digest(WORKSPACE / name) == h, name
    result = dict(passed=True, target_points=target_checks, model_bundles=model_count,
        prediction_rows_replayed=prediction_count, signal_side_values_checked=gates,
        strategy_replays=strategies, trades_replayed=records, protected_files=len(plan["protected"]), independent_unseen=False)
    dump(OUT / "audit.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
