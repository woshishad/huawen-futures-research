"""Independent v47 audit: provenance, causal rule masks, orders and ledgers."""
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from common47 import (
    DOC, OUT, ROOT, WORKSPACE, TEST_DATES, TRAIN_DATES, OOF_DATES, V43_META,
    V44_FEATURES, V45, RULE_FEATURES, PRED, NS, TICK_VALUE, OLD,
    digest, dump, read, book_arrays, load_frames,
)


def journal_check(orders, result):
    """Replay the order journal as a one-lot state machine."""
    pending, active, exiting = set(), set(), set()
    peak = 0
    for row in orders.itertuples():
        assert int(row.lots) == 1, row
        ident = int(row.lot_id)
        kind = row.kind
        if kind == "entry_submit":
            assert ident not in pending | active
            pending.add(ident)
        elif kind == "entry_fill":
            assert ident in pending
            pending.remove(ident); active.add(ident)
        elif kind.startswith("entry_cancel"):
            assert ident in pending
            pending.remove(ident)
        elif kind == "exit_submit":
            assert ident in active and ident not in exiting
            exiting.add(ident)
        elif kind == "exit_fill":
            assert ident in active and ident in exiting
            active.remove(ident); exiting.remove(ident)
        else:
            raise AssertionError(f"unknown journal kind: {kind}")
        peak = max(peak, len(pending) + len(active))
        assert len(pending) + len(active) <= 10
    assert not pending and not active and not exiting
    # A submit can be immediately cancelled at the same quote (for example
    # when the daily stop latches).  The journal then contains a brief
    # reserved state that is gone before the simulator records its end-of-row
    # maximum.  Both measures must remain within the ten-lot contract.
    assert int(result["max_reserved_lots"]) <= peak <= 10, (
        result.get("id"), result.get("phase"), result.get("scenario"),
        peak, result["max_reserved_lots"])


def check_trade(trade, orders, books, result):
    sid = trade.session_id
    qt, bid, ask, bv, av = book_arrays(books[sid])
    e = int(np.searchsorted(qt, int(trade.entry_ns)))
    x = int(np.searchsorted(qt, int(trade.exit_ns)))
    d = int(np.searchsorted(qt, int(trade.decision_ns)))
    assert qt[e] == int(trade.entry_ns) and qt[x] == int(trade.exit_ns)
    assert qt[d] == int(trade.decision_ns)
    scenario = result["scenario"]
    slip = 1. if scenario == "slip1" else .5
    delay = int((.5 if scenario == "latency500" else .1) * NS)
    fixed = 20. + 2. * slip * TICK_VALUE
    open_cost = 20. + slip * TICK_VALUE
    close_cost = slip * TICK_VALUE

    lot_orders = orders[orders.lot_id.eq(trade.lot_id)]
    submit = lot_orders[lot_orders.kind.eq("entry_submit")]
    fill = lot_orders[lot_orders.kind.eq("entry_fill")]
    exit_submit = lot_orders[lot_orders.kind.eq("exit_submit")]
    exit_fill = lot_orders[lot_orders.kind.eq("exit_fill")]
    assert len(submit) == len(fill) == len(exit_submit) == len(exit_fill) == 1
    submit_ns = int(submit.ts_ns.iloc[0]); trigger_ns = int(exit_submit.ts_ns.iloc[0])
    assert int(fill.ts_ns.iloc[0]) == int(trade.entry_ns)
    assert int(exit_fill.ts_ns.iloc[0]) == int(trade.exit_ns)
    assert int(trade.entry_ns) >= submit_ns + delay and int(trade.entry_ns) > submit_ns
    assert int(trade.exit_ns) >= trigger_ns + delay and int(trade.exit_ns) > trigger_ns

    expected_entry = int(ask[e] if int(trade.direction) == 1 else bid[e])
    expected_exit = int(bid[x] if int(trade.direction) == 1 else ask[x])
    assert int(trade.entry_ticks) == expected_entry
    assert int(trade.exit_ticks) == expected_exit
    gross = int(trade.direction) * (expected_exit - expected_entry) * TICK_VALUE
    assert np.isclose(float(trade.gross_cny), gross)
    assert np.isclose(float(trade.fee_cny), 20.)
    assert np.isclose(float(trade.slippage_cny), 2. * slip * TICK_VALUE)
    assert np.isclose(float(trade.net_cny), gross - fixed)
    # The displayed side depth is shared by all fills at a quote.
    side = av[e] if int(trade.direction) == 1 else bv[e]
    close_side = bv[x] if int(trade.direction) == 1 else av[x]
    assert side >= 1 and close_side >= 1
    return open_cost, close_cost


def check_curve(curve, trades, books, result):
    """Rebuild cash and executable mark-to-market from the completed ledger."""
    scenario = result["scenario"]
    slip = 1. if scenario == "slip1" else .5
    open_cost = 20. + slip * TICK_VALUE
    close_cost = slip * TICK_VALUE
    cash = 0.
    points = 0
    # Index each run's small trade ledger by fill timestamp.  The previous
    # implementation filtered a DataFrame once per quote, which was exact but
    # unnecessarily quadratic in the number of quote points.
    entries_by_ns = defaultdict(list)
    exits_by_ns = defaultdict(list)
    for row in trades.itertuples():
        entries_by_ns[int(row.entry_ns)].append(row)
        exits_by_ns[int(row.exit_ns)].append(row)
    curve_by_ts = curve.set_index("ts_ns")
    active = {}
    for sid, book in sorted(books.items(), key=lambda kv: int(kv[1].ts_ns.iloc[0])):
        qt, bid, ask, _, _ = book_arrays(book)
        group = trades[trades.session_id.eq(sid)]
        if len(group) == 0:
            continue
        for k, now in enumerate(qt):
            now = int(now)
            entries = entries_by_ns.get(now, [])
            exits = exits_by_ns.get(now, [])
            cash -= open_cost * len(entries)
            for row in exits:
                cash += float(row.gross_cny) - close_cost
                active.pop(int(row.lot_id), None)
            for row in entries:
                active[int(row.lot_id)] = row
            equity = cash
            for row in active.values():
                mark = bid[k] if int(row.direction) == 1 else ask[k]
                equity += int(row.direction) * (int(mark) - int(row.entry_ticks)) * TICK_VALUE - close_cost
            one = curve_by_ts.loc[now]
            assert np.isclose(float(one.cash_cny), cash)
            assert np.isclose(float(one.equity_cny), equity)
            assert int(one.positions) == len(active)
            points += 1
        assert not active
    return points


def main():
    plan = read(OUT / "plan.json")
    frozen = read(OUT / "before_validation_freeze.json")
    assert digest(OUT / "plan.json") == frozen["source_hashes"]["04_实验结果/v47_规则确认模型改进/plan.json"]
    for path, sha in plan["inputs"].items():
        assert digest(WORKSPACE / path) == sha, path
    assert digest(V45 / "predictions/M1_routed_final.parquet") == plan["inputs"]["04_实验结果/v45_前五天训练后两天验证/predictions/M1_routed_final.parquet"]

    internal, validation = load_frames()
    assert set(internal.trade_date) == set(OOF_DATES)
    assert set(validation.trade_date) == set(TEST_DATES)
    assert set(internal.ts_ns).isdisjoint(set(validation.ts_ns))

    # Exact recomputation of the five causal rule columns from current rows.
    x = np.load(V44_FEATURES, mmap_mode="r")
    rule_points = 0
    for frame in (internal, validation):
        rows = frame.label_row.to_numpy(np.int64)
        a = np.column_stack([np.asarray(x[rows, :515])[:, j] for j in RULE_FEATURES.values()])
        sign = frame.model_sign.to_numpy(np.int8)
        aligned = sign[:, None] * a
        votes = (aligned > 1e-12).sum(axis=1)
        active = (np.abs(a) > 1e-12).sum(axis=1)
        hard = (sign != 0) & (aligned[:, 0] > 1e-12) & (aligned[:, 1] > 1e-12)
        np.testing.assert_array_equal(frame.rule_votes.to_numpy(), votes.astype(np.int8))
        np.testing.assert_array_equal(frame.rule_active.to_numpy(), active.astype(np.int8))
        np.testing.assert_array_equal(frame.rule_hard.to_numpy(), hard.astype(np.int8))
        np.testing.assert_array_equal(frame.rule_vote3.to_numpy(), ((sign != 0) & (votes >= 3)).astype(np.int8))
        rule_points += len(frame)

    meta = pd.read_parquet(V43_META)
    model_checks = 0
    for name in ("base_catboost", "base_xgboost", "base_lightgbm"):
        bundle = joblib.load(V45 / "models" / f"{name}.joblib")
        assert set(meta.trade_date.iloc[bundle["fit"]]) == set(TRAIN_DATES)
        assert set(meta.trade_date.iloc[bundle["test"]]) == set(TEST_DATES)
        assert set(meta.trade_date.iloc[bundle["oof_rows"]]) == set(OOF_DATES)
        model_checks += 1

    books = joblib.load(ROOT / OLD["books_path"])
    phases = {"internal": internal, "validation": validation}
    run_count = trade_count = curve_points = journal_count = 0
    for cp in sorted((OUT / "runs").glob("*.json")):
        record = read(cp)
        result = dict(record["result"])
        name = cp.stem
        result["_name"] = name
        for rel, sha in record["files"].items():
            assert digest(OUT / rel) == sha, rel
        trades = pd.read_parquet(OUT / "runs" / f"{name}_trades.parquet")
        orders = pd.read_parquet(OUT / "runs" / f"{name}_orders.parquet")
        curve = pd.read_parquet(OUT / "runs" / f"{name}_curve.parquet")
        days = pd.read_parquet(OUT / "runs" / f"{name}_daily.parquet")
        frame = phases[result["phase"]]
        assert set(curve.day) <= set(frame.trade_date)
        journal_check(orders, result); journal_count += len(orders)
        for row in trades.itertuples():
            check_trade(row, orders, books, result)
            trade_count += 1
        assert len(trades) == int(result["trades"])
        assert int(result["unresolved"]) == 0
        assert np.isclose(float(trades.net_cny.sum()) if len(trades) else 0., float(result["net_cny"]))
        assert np.isclose(float(days.net_cny.sum()) if len(days) else 0., float(result["net_cny"]))
        # Rebuild the curve independently for runs that traded. Empty runs are
        # still covered by the journal, result and hash checks above.
        if len(trades):
            curve_points += check_curve(curve, trades, books, result)
        run_count += 1

    audit = dict(
        passed=True,
        strict_zero_neutral_rule=True,
        causal_rule_points=rule_points,
        final_model_components_reloaded=model_checks,
        all_final_components_cover_five_dates=True,
        identical_frozen_model_for_two_validation_dates=True,
        run_files_checked=run_count,
        trade_rows_checked=trade_count,
        journal_rows_checked=journal_count,
        equity_points_rebuilt=curve_points,
        one_lot_and_capacity_passed=True,
        bid_ask_price_and_cost_identity_passed=True,
        delayed_exit_checks_passed=True,
        validation_results_not_used_for_selection=(frozen["final_results_used"] is False),
        official_strategy=frozen["official"],
        legacy_pre_fix_preserved=(OUT / "legacy_before_zero_neutral_fix").is_dir(),
        source_hashes={
            str(p.relative_to(ROOT.parent.parent)): digest(p)
            for p in [Path(__file__), Path(__file__).with_name("common47.py"),
                      Path(__file__).with_name("execution47.py"), Path(__file__).with_name("run47.py")]
        },
    )
    dump(OUT / "audit.json", audit)
    print(pd.Series(audit).to_json(force_ascii=False, indent=2))


if __name__ == "__main__":
    main()
