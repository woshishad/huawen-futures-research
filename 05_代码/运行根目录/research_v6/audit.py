"""不训练的独立复核：准备数据、标签、日期前推、冻结模型和逐笔成交。"""

import argparse
from dataclasses import replace
import json

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from fees import Fees
from market import ROOT, DATES, Execution, TICK, TICK_VALUE, backtest, execution_features
from models import predict
from prepare import OUT, META, digest, dump
from train import plan, metrics, statistics, choose_threshold, rank, passed, THRESHOLDS
from sc_data_research import read_raw, prepare_stream
from sc_features_v2 import quote_lookup


def read(path):
    """审计必须基于真实产物，缺文件不能当作通过。"""
    if not path.exists():
        raise FileNotFoundError(f"缺少审计产物：{path}；训练须由用户手动启动。")
    return json.loads(path.read_text(encoding="utf-8"))


def equal(left, right, context=""):
    """递归比较指标，允许浮点末位误差但不忽略缺项或未平仓。"""
    if isinstance(left, dict):
        assert set(left) == set(right), (context, set(left), set(right))
        for k in left:
            equal(left[k], right[k], f"{context}/{k}")
    elif isinstance(left, list):
        assert len(left) == len(right), context
        for i, (a, b) in enumerate(zip(left, right, strict=True)):
            equal(a, b, f"{context}/{i}")
    elif isinstance(left, (int, float)) and not isinstance(left, bool):
        assert np.isclose(left, right, atol=1e-7, rtol=1e-9), (context, left, right)
    else:
        assert left == right, (context, left, right)


def label_checks(data, books, fees, execution):
    """直接由报价独立计算标签，不调用生产标签函数；覆盖取消和未知退出。"""
    counts = {"decisions": len(data), "label_values": 0, "unresolved_labels": 0}
    delay = int(execution.latency * 1e9)
    for sid, g in data.groupby("session_id", sort=False):
        q = books[sid]
        ticks = np.rint(q[["bid_price1", "ask_price1"]].to_numpy() / TICK).astype(np.int64)
        times = q.ts_ns.to_numpy(np.int64)
        t = g.ts_ns.to_numpy(np.int64)
        e = np.searchsorted(times, t + delay, side="left" if delay else "right")
        es = np.minimum(e, len(q) - 1)
        valid = ((e < len(q)) & (times[es] <= t + delay + int(execution.entry_timeout * 1e9)) &
                 (ticks[es, 1] - ticks[es, 0] <= execution.max_spread) &
                 (q.bid_volume1.to_numpy()[es] >= 1) & (q.ask_volume1.to_numpy()[es] >= 1) &
                 (g.spread.to_numpy() <= execution.max_spread + 1e-6) & (g.close_ns.to_numpy() - t > int(20e9)))
        fees_ticks = np.array([sum(fees.round_trip(d, d)) for d in g.trade_date]) / TICK_VALUE
        for h in (5, 8, 10):
            x = np.searchsorted(times, t + delay + int(h * 1e9), side="left" if delay else "right")
            xs = np.minimum(x, len(q) - 1)
            filled = valid & (x < len(q)) & (x > e)
            unknown = valid & ~filled
            states = np.where(~valid, "cancelled", np.where(filled, "filled", "unresolved"))
            np.testing.assert_array_equal(g[f"target_{h}_entry_state"], states)
            for side in ("long", "short"):
                expected = np.full(len(g), np.nan)
                expected[~valid] = 0.
                movement = ticks[xs, 0] - ticks[es, 1] if side == "long" else ticks[es, 0] - ticks[xs, 1]
                expected[filled] = movement[filled] - 2 * execution.slip_ticks - fees_ticks[filled]
                np.testing.assert_allclose(g[f"target_{h}_{side}"], expected, atol=1e-9, rtol=0, equal_nan=True)
                counts["label_values"] += len(g)
            exit_ns = g[f"target_{h}_exit_ns"]
            np.testing.assert_array_equal(exit_ns.notna().to_numpy(), filled)
            np.testing.assert_array_equal(exit_ns[filled].to_numpy(np.int64), times[xs[filled]])
            late = times[xs[filled]] - t[filled] - delay - int(h * 1e9) > int(2e9)
            np.testing.assert_array_equal(g.loc[filled, f"target_{h}_late"].to_numpy(), late.astype(float))
            assert g.loc[~filled, f"target_{h}_late"].isna().all()
            counts["unresolved_labels"] += int(unknown.sum())
    return counts


def audit_prepared():
    """核对原始文件与源码哈希，重建盘口和新增因子，不接触模型拟合。"""
    experiment = plan(4)
    prepared = experiment["prepared"]
    data, books = pd.read_parquet(OUT / "dataset.parquet"), joblib.load(OUT / "books.joblib")
    assert len(data) == prepared["rows"] == 147165
    assert data.ts_ns.is_monotonic_increasing and data.ts_ns.is_unique
    assert sorted(data.trade_date.unique()) == DATES
    features = prepared["features"]
    assert len(features["基线176"]) == 176 and len(features["执行增强190"]) == 190
    assert len(set(features["执行增强190"])) == 190
    assert not any(c.startswith(("target_", "future_", "net_")) for c in features["执行增强190"])
    assert np.isfinite(data[features["执行增强190"]].to_numpy()).all()
    raw = read_raw()
    stream = prepare_stream(raw)
    expected_books = quote_lookup(stream)
    assert set(books) == set(expected_books)
    for sid, q in books.items():
        pd.testing.assert_frame_equal(q, expected_books[sid][list(q.columns)])
    source = pd.read_parquet(ROOT / "output_v4/research_dataset.parquet", columns=list(dict.fromkeys(META + features["基线176"])))
    pd.testing.assert_frame_equal(data[source.columns], source)
    rebuilt, new = execution_features(source, stream)
    pd.testing.assert_frame_equal(data[new], rebuilt[new])
    # 在每个交易日中途截断未来，检查同一函数的历史前缀不受未来数据影响。
    for _, g in source.groupby("trade_date", sort=False):
        cutoff = int(g.ts_ns.iloc[len(g) // 2])
        past = g[g.ts_ns <= cutoff]
        prefix, _ = execution_features(past, stream[stream.ts_ns <= cutoff])
        pd.testing.assert_frame_equal(prefix[new], rebuilt.loc[past.index, new])
    checks = label_checks(data, books, Fees(**prepared["fees"]), Execution(**prepared["execution"]))
    result = {"status": "通过", "model_training_performed": False, "input_and_source_hashes_verified": True,
              "causal_prefix_days": 7, "feature_counts": [176, 190], "account_fee_confirmed": prepared["account_fee_confirmed"], **checks}
    dump(OUT / "准备独立审计.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return data, books


def trade_checks(trades, scores, books, fees, horizon, threshold, execution):
    """独立逐笔核对首报价、方向、跳动、费用、冷却和逐快照损益。"""
    source = scores.set_index("ts_ns")
    previous, daily_counts = -1, {}
    for r in trades.itertuples():
        s = source.loc[r.decision_ns]
        assert r.session_id == s.session_id and r.trade_date == s.trade_date
        assert r.decision_ns > previous and s.close_ns - r.decision_ns > int(20e9)
        assert s.spread <= execution.max_spread + 1e-6
        sign = 1 if s.pred_long >= s.pred_short else -1
        assert r.direction == sign and max(s.pred_long, s.pred_short) > threshold
        if "profit_probability_long" in source:
            assert s["profit_probability_long" if sign == 1 else "profit_probability_short"] >= .55
        equal(r.predicted_net_ticks, max(s.pred_long, s.pred_short))
        q = books[r.session_id]
        delay = int(execution.latency * 1e9)
        # 用布尔过滤而非撮合器的searchsorted寻找延迟后的第一条报价。
        entry_at = r.decision_ns + delay
        exit_at = r.decision_ns + int(horizon * 1e9) + delay
        eligible_entry = q[q.ts_ns >= entry_at] if delay else q[q.ts_ns > entry_at]
        eligible_exit = q[q.ts_ns >= exit_at] if delay else q[q.ts_ns > exit_at]
        first, last = eligible_entry.iloc[0], eligible_exit.iloc[0]
        # 混合数值行可能把纳秒整数提升成浮点，时间戳必须直接从整型列读取。
        assert r.entry_ns == int(eligible_entry.ts_ns.iloc[0]) and r.exit_ns == int(eligible_exit.ts_ns.iloc[0])
        assert r.entry_ns <= entry_at + int(execution.entry_timeout * 1e9)
        assert min(first.bid_volume1, first.ask_volume1) >= 1
        assert round((first.ask_price1 - first.bid_price1) / TICK) <= execution.max_spread
        opening = first.ask_price1 + execution.slip_ticks * TICK if sign == 1 else first.bid_price1 - execution.slip_ticks * TICK
        closing = last.bid_price1 - execution.slip_ticks * TICK if sign == 1 else last.ask_price1 + execution.slip_ticks * TICK
        equal(r.entry_price, opening)
        equal(r.exit_price, closing)
        for price in (r.entry_price, r.exit_price):
            equal(price / TICK, round(price / TICK))
        opening_fee, closing_fee = fees.round_trip(r.trade_date, r.trade_date)
        equal(r.open_fee_cny, opening_fee)
        equal(r.close_fee_cny, closing_fee)
        equal(r.fee_cny, opening_fee + closing_fee)
        equal(r.gross_cny, sign * (closing - opening) / TICK * TICK_VALUE)
        equal(r.net_cny, r.gross_cny - r.fee_cny)
        path_quotes = q[q.ts_ns.between(r.entry_ns, r.exit_ns)]
        liquidation = path_quotes.bid_price1 - execution.slip_ticks * TICK if sign == 1 else path_quotes.ask_price1 + execution.slip_ticks * TICK
        path = np.r_[0., sign * (liquidation.to_numpy() - opening) / TICK * TICK_VALUE - opening_fee - closing_fee]
        equal(r.path_min, float(path.min()))
        equal(r.path_max, float(path.max()))
        equal(r.path_drawdown, float((np.maximum.accumulate(path) - path).max()))
        equal(r.holding_seconds, (r.exit_ns - r.entry_ns) / 1e9)
        assert r.late_exit == (r.exit_ns - exit_at > int(2e9))
        assert r.account_fee_confirmed == fees.account_confirmed
        daily_counts[r.trade_date] = daily_counts.get(r.trade_date, 0) + 1
        assert daily_counts[r.trade_date] <= execution.daily_limit
        previous = r.exit_ns + int(execution.cooldown * 1e9)
    return len(trades)


def scores_check(scores, expected, config):
    """完整决策覆盖与概率合法性，不允许只保留未来可标记的评价锚点。"""
    pd.testing.assert_frame_equal(scores[META].reset_index(drop=True), expected[META].reset_index(drop=True))
    assert np.isfinite(scores[["pred_long", "pred_short"]].to_numpy()).all()
    if config["spec"]["kind"] == "hurdle":
        p = scores[["profit_probability_long", "profit_probability_short"]].to_numpy()
        assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()


def audit_training(data, books):
    """复核全部搜索与冻结推理；此入口从不调用fit。"""
    destination = OUT / "train"
    experiment = read(destination / "experiment_plan.json")
    equal(experiment, plan(experiment["threads_per_model"]), "训练计划")
    for name, value in read(destination / "output_manifest.json").items():
        assert digest(destination / name) == value, name
    prepared = experiment["prepared"]
    fees, execution = Fees(**prepared["fees"]), Execution(**prepared["execution"])
    records, total_trades, prediction_files = [], 0, 0
    for config in experiment["configs"]:
        identifier, h = config["id"], config["horizon"]
        r = read(destination / "search" / f"{identifier}.json")
        assert r["config"] == config and len(r["folds"]) == 2
        predictions = []
        for fold, dates, day in zip(r["folds"], [DATES[:1], DATES[:2]], DATES[1:3], strict=True):
            assert max(dates) < day == fold["validation_date"] and fold["training_dates"] == dates
            path = destination / "search" / f"{identifier}_{day}.parquet"
            assert digest(path) == r["prediction_hashes"][path.name]
            scores = pd.read_parquet(path)
            validation = data[data.trade_date == day]
            scores_check(scores, validation, config)
            labels = [f"target_{h}_{side}" for side in ("long", "short")]
            training = data[data.trade_date.isin(dates) & data[labels].notna().all(axis=1)]
            assert fold["training_rows"] == len(training)
            # 每日等权的均值等于先逐日求均值、再跨日等权平均。
            means = {side: float(training.groupby("trade_date")[label].mean().mean()) for side, label in zip(("long", "short"), labels, strict=True)}
            equal(means, fold["training_means"])
            calculated = metrics(scores, validation, {"config": config, "training_means": means})
            equal(calculated, {key: fold[key] for key in calculated})
            predictions.append(scores)
            prediction_files += 1
        grid = []
        for threshold in THRESHOLDS:
            t, a = backtest(predictions[0], books, fees, h, threshold, execution)
            grid.append({"threshold": threshold, **statistics(t, a)})
            equal(a, r["execution_audits16"][str(threshold)])
            total_trades += trade_checks(t, predictions[0], books, fees, h, threshold, execution)
        equal(grid, r["grid16"])
        assert choose_threshold(grid) == r["threshold"]
        equal(next(row for row in grid if row["threshold"] == r["threshold"]), r["checks16"])
        t, a = backtest(predictions[1], books, fees, h, r["threshold"], execution)
        equal(statistics(t, a), r["checks17"])
        equal(a, r["execution_audit17"])
        total_trades += trade_checks(t, predictions[1], books, fees, h, r["threshold"], execution)
        records.append(r)
    selected, gates = read(destination / "frozen_selection.json"), read(destination / "frozen_gates.json")
    assert selected["used_dates"] == DATES[1:3] and gates["used_dates"] == DATES[1:4]
    assert selected["primary_id"] == rank(records)[0]["config"]["id"]
    table = pd.read_csv(destination / "最终策略比较.csv")
    expected_gates = {}
    for h in (5, 8, 10):
        r = rank([r for r in records if r["config"]["horizon"] == h])[0]
        equal(r, selected["winners"][str(h)])
        config, threshold = r["config"], r["threshold"]
        identifier = config["id"]
        assert gates["thresholds"][identifier] == threshold
        bundle = joblib.load(destination / "models" / f"{identifier}.joblib")
        assert bundle["config"] == config and bundle["features"] == prepared["features"][config["feature_set"]]
        assert bundle["training_dates"] == DATES[:3]
        labels = [f"target_{h}_{side}" for side in ("long", "short")]
        training = data[data.trade_date.isin(DATES[:3]) & data[labels].notna().all(axis=1)]
        assert bundle["training_rows"] == len(training)
        for name, q in [("lower", .005), ("upper", .995)]:
            pd.testing.assert_series_equal(bundle[name], training[bundle["features"]].quantile(q))
        for stage, dates in [("检查18", DATES[3:4]), ("后三日", DATES[4:])]:
            validation = data[data.trade_date.isin(dates)]
            scores = pd.read_parquet(destination / "predictions" / f"{stage}_{identifier}.parquet")
            scores_check(scores, validation, config)
            reproduced = predict(bundle, validation)
            pd.testing.assert_frame_equal(scores.reset_index(drop=True), reproduced.reset_index(drop=True), check_exact=False, atol=1e-8, rtol=1e-8)
            prediction_files += 1
            scenarios = {"默认双边各1跳": execution}
            if stage == "后三日":
                scenarios.update({"仅价差无额外滑点": replace(execution, slip_ticks=0),
                                  "延迟500毫秒": replace(execution, latency=.5), "双边各2跳": replace(execution, slip_ticks=2)})
            for scenario, ex in scenarios.items():
                t, a = backtest(scores, books, fees, h, threshold, ex)
                stem = f"检查18_{identifier}" if stage == "检查18" else f"后三日_{scenario}_{identifier}"
                stored = pd.read_csv(destination / "trades" / f"{stem}.csv")
                pd.testing.assert_frame_equal(stored, t, check_dtype=False, check_exact=False, atol=1e-7, rtol=1e-9)
                equal(a, read(destination / "trades" / f"{stem}_审计.json"))
                total_trades += trade_checks(t, scores, books, fees, h, threshold, ex)
                stats = statistics(t, a)
                saved = table[(table.id == identifier) & (table.阶段 == stage) & (table.场景 == scenario)]
                assert len(saved) == 1
                for key, value in stats.items():
                    if value is None:
                        assert pd.isna(saved.iloc[0][key])
                    else:
                        equal(value, saved.iloc[0][key])
                if stage == "检查18":
                    metric = metrics(scores, validation, bundle)
                    for key, value in metric.items():
                        if value is None:
                            assert pd.isna(saved.iloc[0][key])
                        else:
                            equal(value, saved.iloc[0][key])
                    success = passed([r["checks16"], r["checks17"], stats])
                    expected_gates[identifier] = {"research_pass": success, "account_fee_confirmed": fees.account_confirmed,
                                                  "account_gate": success and fees.account_confirmed, "independent_unseen_validation": False}
            if stage == "后三日":
                t, a = backtest(scores, books, fees, h, threshold, execution, enabled=expected_gates[identifier]["account_gate"])
                stored = pd.read_csv(destination / "trades" / f"账户门控_{identifier}.csv")
                pd.testing.assert_frame_equal(stored, t, check_dtype=False, check_exact=False, atol=1e-7, rtol=1e-9)
                equal(a, read(destination / "trades" / f"账户门控_{identifier}_审计.json"))
                saved = table[(table.id == identifier) & (table.阶段 == "账户门控")]
                assert len(saved) == 1
                for key, value in statistics(t, a).items():
                    if value is None:
                        assert pd.isna(saved.iloc[0][key])
                    else:
                        equal(value, saved.iloc[0][key])
                total_trades += trade_checks(t, scores, books, fees, h, threshold, execution)
    equal(expected_gates, gates["gates"])
    summary = read(destination / "summary.json")
    assert summary["completed"] and summary["configs"] == len(records) == 30
    assert summary["primary_id"] == selected["primary_id"] and summary["gates"] == expected_gates
    assert summary["account_confirmed"] == fees.account_confirmed and summary["boundary"] == experiment["boundary"]
    result = {"status": "通过", "model_training_performed": False, "configs": len(records),
              "prediction_files_checked": prediction_files, "final_model_predictions_reproduced": 6,
              "trade_records_checked_including_threshold_scenarios": total_trades,
              "selection_and_gates_verified": True, "account_fee_confirmed": fees.account_confirmed,
              "independent_unseen_validation": False}
    dump(destination / "独立审计.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="第六版独立审计，绝不训练")
    parser.add_argument("--prepared-only", action="store_true", help="仅复核准备数据，供用户训练前使用")
    args = parser.parse_args()
    if not args.prepared_only:
        read(OUT / "train/summary.json")
    with threadpool_limits(limits=4):
        data, books = audit_prepared()
        if not args.prepared_only:
            audit_training(data, books)
