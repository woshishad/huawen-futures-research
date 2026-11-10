"""Independent sequence, model, metric and bid/ask execution verification."""

from common16 import *
from neural16 import sequence_index, fit_scaler, infer as neural_infer
from tree16 import infer as tree_infer
from audit12 import average_precision, replay_strategy, replay_one, compare_trades, check_labels
from run16 import rank_metrics, extension_decision
import torch


def verify_windows(b, ready):
    checks = 0
    for day in DATES:
        all_rows = np.flatnonzero(b.data.trade_date.eq(day).to_numpy() & ready)
        rows = all_rows[np.linspace(0, len(all_rows)-1, 7).astype(int)]
        for seconds in (0, 60):
            indexes, extra, lengths = sequence_index(b, rows, seconds)
            for j, row in enumerate(rows):
                t = int(b.times[row])
                expected = np.flatnonzero((b.times <= t) & (b.times >= t-seconds*10**9) &
                                         b.data.factor_block.eq(b.data.factor_block.iloc[row]).to_numpy())
                n = lengths[j]
                np.testing.assert_array_equal(indexes[j, :n], expected)
                np.testing.assert_array_equal(b.values[indexes[j, :n]], b.values[expected])
                assert (extra[j, n:] == 0).all()
                np.testing.assert_allclose(extra[j, :n, 0], (t-b.times[expected])/120e9, atol=1e-7)
                checks += n*438
    return int(checks)


def verify_model(stem, b, labels, ready):
    bundle = joblib.load(OUT / "models" / f"{stem}.joblib")
    suffix = "final" if stem.endswith("final") else stem[-10:]
    rows, test, next_ns = fold_rows(b, labels, ready, suffix, bundle["stride"])
    np.testing.assert_array_equal(bundle["training_rows"], rows)
    boundary = boundaries(b, labels, rows, next_ns)
    for k, v in boundary.items():
        assert bundle[k] == v
    assert bundle["features"] == FEATURES
    truth = constants(b.data, labels, rows)
    assert bundle["constants"] == truth
    sample = test[np.unique(np.linspace(0, len(test)-1, 41).astype(int))]
    saved = pd.read_parquet(OUT / "predictions" / f"{stem}.parquet").set_index("ts_ns")
    if bundle["kind"] == "cat":
        actual = tree_infer(bundle, b, sample)
    else:
        assert set(bundle["probability_training_rows"]).issubset(set(rows))
        np.testing.assert_array_equal(bundle["probability_training_rows"], rows[labels.filled.iloc[rows].to_numpy(bool)])
        pre = fit_scaler(b, bundle["probability_training_rows"])
        for k in ("mean", "std", "fit_rows"):
            np.testing.assert_array_equal(pre[k], bundle["scaler"][k])
        cutoff = int(b.times[bundle["inner_validation_rows"][0]])
        inner = bundle["inner_rows"]
        assert b.times[inner].max()+10_000_000_000 < cutoff
        assert labels.iloc[inner][["exit_long", "exit_short"]].max(axis=1).max() < cutoff
        base = pd.read_parquet(OUT / "predictions" / f"cat_s{bundle['stride']}_{suffix}.parquet")
        actual = neural_infer(bundle, b, sample, base)
    expected = saved.loc[actual.ts_ns].reset_index()
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False, atol=2e-5, rtol=2e-5)
    return len(sample)


def verify_fixed8(fixed, data, books):
    count = 0
    meta = data.set_index("ts_ns")
    for sid, quotes in books.items():
        rows = fixed[fixed.ts_ns.isin(data.loc[data.session_id == sid, "ts_ns"])]
        if rows.empty:
            continue
        sample = rows.iloc[np.unique(np.linspace(0, len(rows)-1, 9).astype(int))]
        times = quotes.ts_ns.to_numpy(np.int64)
        bids = np.rint(quotes.bid_price1.to_numpy()/TICK)
        asks = np.rint(quotes.ask_price1.to_numpy()/TICK)
        for r in sample.itertuples(index=False):
            m = meta.loc[r.ts_ns]
            delay = int(EX.latency*1e9)
            entries = np.flatnonzero(times >= int(r.ts_ns)+delay)
            timely = len(entries) and times[entries[0]] <= r.ts_ns+delay+int(EX.entry_timeout*1e9)
            e = entries[0] if timely else None
            fill = bool(timely and m.spread <= EX.max_spread+1e-6 and m.close_ns-r.ts_ns > 20e9 and
                        asks[e]-bids[e] <= EX.max_spread and min(quotes.bid_volume1.iloc[e], quotes.ask_volume1.iloc[e]) >= 1)
            assert r.filled == fill
            if fill:
                exits = np.flatnonzero(times >= int(r.ts_ns)+8_000_000_000+delay)
                for sign, side in ((1, "long"), (-1, "short")):
                    if not len(exits):
                        assert pd.isna(getattr(r, f"exit_{side}"))
                        continue
                    x = exits[0]
                    opening = asks[e]+EX.slip_ticks if sign == 1 else bids[e]-EX.slip_ticks
                    closing = bids[x]-EX.slip_ticks if sign == 1 else asks[x]+EX.slip_ticks
                    net = sign*(closing-opening)-sum(FEES.round_trip(m.trade_date, m.trade_date))/TICK_VALUE
                    np.testing.assert_allclose(getattr(r, f"net_{side}"), net, atol=1e-10)
                    assert int(getattr(r, f"exit_{side}")) == times[x]
            count += 1
    return count


def main():
    plan = read(OUT / "plan.json")
    for name, expected in {**plan["inputs"], **plan["code"], **plan["protected"]}.items():
        assert digest(ROOT / name) == expected, name
    b, labels, ready = context()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    windows = verify_windows(b, ready)
    prediction_points = 0
    paths = sorted((OUT / "checkpoints").glob("*.json"))
    for path in paths:
        assert cached(path.stem)
        prediction_points += verify_model(path.stem, b, labels, ready)
        print("MODEL AUDIT", path.stem, flush=True)
    metric_checks = 0
    for r in pd.read_csv(OUT / "预测指标.csv").itertuples(index=False):
        suffix = "final" if r.phase in DATES[4:] else r.phase
        raw = pd.read_parquet(OUT / "predictions" / f"{r.model}_{suffix}.parquet")
        saved = pd.read_parquet(OUT / "adjusted" / f"{r.model}_{suffix}.parquet")
        earlier = [day for day in DATES[2:4] if suffix == "final" or day < suffix]
        history = [pd.read_parquet(OUT / "predictions" / f"{r.model}_{day}.parquet") for day in earlier]
        cal = calibrator(pd.concat(history, ignore_index=True), labels) if history else None
        pd.testing.assert_frame_equal(apply_calibration(raw, cal), saved, atol=1e-10, rtol=1e-10)
        if r.phase in DATES[4:]:
            saved = saved[saved.trade_date == r.phase]
        s, lab = valid_scores(saved, labels)
        y = lab[["net_long", "net_short"]].to_numpy()
        p = s[["pred_long", "pred_short"]].to_numpy()
        e = s[["event_long", "event_short"]].to_numpy()
        np.testing.assert_allclose(r.event_ap, average_precision(y > 0, e), atol=1e-12)
        np.testing.assert_allclose(r.payoff_ap, average_precision(y > 0, p, abs(y)), atol=1e-12)
        metric_checks += 1
    early = pd.read_csv(OUT / "早期预测指标.csv")
    selection = read(OUT / "frozen_selection.json")
    assert rank_metrics(early).iloc[0].model == selection["candidate"]
    stride = read(OUT / "sampling_selection.json")["stride"]
    reproduced = extension_decision(early, stride)
    assert reproduced["allowed"] == selection["extension"]["allowed"]
    for actual, expected in zip(reproduced["checks"], selection["extension"]["checks"], strict=True):
        for key in ("day", "payoff_ok", "historical_tail_ok"):
            assert actual[key] == expected[key]
        for key in ("seq_lift", "tree_lift", "current_lift"):
            np.testing.assert_allclose(actual[key], expected[key], atol=1e-12, rtol=1e-12)
    books = joblib.load(ROOT / OLD["books_path"])
    label_checks = check_labels(b.data, labels, books)
    fixed_checks = verify_fixed8(pd.read_parquet(OUT / "labels_fixed8_common.parquet"), b.data, books)
    trades_checked, strategies = 0, 0
    for r in pd.read_csv(OUT / "策略结果.csv").itertuples(index=False):
        s = pd.read_parquet(OUT / "adjusted" / f"{r.model}_{r.phase}.parquet")
        actual, audit = replay_strategy(s, books, r.threshold)
        saved = pd.read_csv(OUT / "trades" / f"{r.model}_{r.phase}.csv")
        compare_trades(actual, saved)
        assert audit == read(OUT / "trades" / f"{r.model}_{r.phase}.json")
        np.testing.assert_allclose(r.net_cny, float(actual.net_cny.sum()) if len(actual) else 0., atol=1e-7)
        trades_checked += len(actual)
        strategies += 1
    # Force both directions on fixed, predeclared sparse timestamps to exercise nonempty execution.
    eligible_rows = b.data[eligible(b.data) & ready]
    forced_rows = eligible_rows.groupby("session_id", sort=True).head(1)[META].copy()
    forced = 0
    for sign in (1, -1):
        s = forced_rows.assign(pred_long=float(sign), pred_short=float(-sign))
        actual, audit = replay_strategy(s, books, 0.)
        expected, prod_audit = simulate(s, labels, 0.)
        compare_trades(actual, expected)
        assert audit == prod_audit
        forced += len(actual)
    # Check old frozen artifacts once, following their recorded relative paths.
    old_files = {}
    for name in plan["protected"]:
        old_files.update(read(ROOT / name))
    for name, expected in old_files.items():
        assert digest(ROOT / name) == expected, name
    dump(OUT / "audit.json", dict(status="通过", history_factor_values=windows, model_folds=len(paths),
          prediction_points=prediction_points, metric_groups=metric_checks, label_sides=label_checks,
          fixed8_labels=fixed_checks, strategy_groups=strategies, actual_trades=trades_checked,
          forced_test_trades=forced, protected_old_files=len(old_files), independent_unseen=False))
    print("AUDIT COMPLETE", read(OUT / "audit.json"), flush=True)


if __name__ == "__main__":
    main()
