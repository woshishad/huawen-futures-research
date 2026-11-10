"""兼容浮点精度的第五版独立审计；只读取已有预测和模型，不训练。"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sc_data_research import read_raw, prepare_stream
from sc_features_v2 import quote_lookup
from sc_inputs_v5 import temporal_inputs
from sc_models_v5 import make_config, predict_candidate
from sc_backtest_v2 import summarize
from sc_backtest_v5 import simulate_horizon, select_threshold
from run_research_v5 import read_json, mark_evaluation, make_scores, prediction_metrics, rank_results, DATES


def check_probabilities(values):
    """按存储类型设置误差上限，有限性、非负和上界检查仍然严格执行。"""
    if values.dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise AssertionError("概率存储类型不受支持。")
    assert np.isfinite(values).all() and (values >= 0).all() and (values <= 1).all()
    tolerance = 4 * np.finfo(values.dtype).eps
    error = np.abs(values.astype(np.float64).sum(axis=1) - 1)
    assert (error <= tolerance).all(), "概率和偏差超出存储精度。"
    return float(error.max(initial=0))


def audit():
    """复核哈希、全部搜索指标、冻结选择、模型推理、交易和门控。"""
    out = ROOT / "output_v5/full"
    plan = read_json(out / "experiment_plan.json")
    selection = read_json(out / "frozen_selection.json")
    execution = read_json(out / "frozen_trading.json")
    summary = read_json(out / "summary.json")
    for group, base in [("input_sha256", ROOT), ("code_sha256", ROOT / "src")]:
        for name, expected in plan[group].items():
            assert hashlib.sha256((base / name).read_bytes()).hexdigest() == expected, name
    print("原始输入与第五版源码哈希一致，开始复算搜索指标。", flush=True)
    stream = prepare_stream(read_raw())
    source = pd.read_parquet(ROOT / "output_v4/research_dataset.parquet")
    data = mark_evaluation(temporal_inputs(source, stream, plan["features"]))
    pd.testing.assert_frame_equal(data[list(source.columns)], source)
    for sets in plan["input_catalog"].values():
        for columns in sets.values():
            assert np.isfinite(data[columns].to_numpy()).all()
    for _, g in data[data.evaluation_anchor].groupby("session_id"):
        assert (g.ts_ns.diff().dropna() >= int(13e9)).all()
    configs = (plan["initial_configs"] + read_json(out / "frozen_parameter_probes.json")
               + read_json(out / "frozen_history_probes.json"))
    assert len(configs) == len({c["id"] for c in configs}) == summary["candidate_count"]
    results, max_error = [], 0.
    for c in configs:
        assert make_config(c["spec"], c["feature_set"], c["horizon"], c["history"], c["input_mode"]) == c
        record = read_json(out / "search" / f"{c['id']}.json")
        assert record["config"] == c and len(record["folds"]) == 2
        values = []
        for fold, dates, day in zip(record["folds"], [DATES[:1], DATES[:2]], DATES[1:3], strict=True):
            assert fold["training_dates"] == (dates[-1:] if c["history"] == "last1" else dates)
            assert max(fold["training_dates"]) < day == fold["validation_date"]
            path = f"search/{c['id']}_{day}.parquet"
            assert hashlib.sha256((out / path).read_bytes()).hexdigest() == record["prediction_sha256"][path]
            scores = pd.read_parquet(out / path)
            expected = data[(data.trade_date == day) & data.evaluation_anchor]
            np.testing.assert_array_equal(scores.ts_ns, expected.ts_ns)
            np.testing.assert_allclose(scores.target, expected[f"y{c['horizon']}"])
            p = scores[["p_down", "p_flat", "p_up"]].to_numpy()
            max_error = max(max_error, check_probabilities(p))
            np.testing.assert_array_equal(np.array([-1, 0, 1])[p.argmax(1)], scores.prediction)
            for name, value in prediction_metrics(scores, fold["priors"]).items():
                assert abs(value - fold[name]) < 1e-8, (c["id"], name)
            values.append(fold["balanced_accuracy"])
        assert abs(record["score"] - (np.mean(values) - .25 * np.std(values))) < 1e-10
        results.append(record)
    assert selection["selected_using"] == DATES[1:3]
    assert selection["candidate_count"] == len(configs) <= plan["max_config_count"]
    for h in plan["horizons"]:
        assert rank_results(results, h)[0] == selection["winners"][str(h)]
    initial_ids = {c["id"] for c in plan["initial_configs"]}
    initial_results = [r for r in results if r["config"]["id"] in initial_ids]
    probes = {}
    for h in plan["horizons"]:
        for mode in plan["input_catalog"]:
            for seed in [r for r in rank_results(initial_results, h) if r["config"]["input_mode"] == mode][:2]:
                c = seed["config"]
                for spec in plan["specs"]:
                    if spec["kind"] == c["spec"]["kind"] and spec != c["spec"]:
                        new = make_config(spec, c["feature_set"], h, input_mode=mode)
                        if new["id"] not in initial_ids:
                            probes[new["id"]] = new
    assert list(probes.values()) == read_json(out / "frozen_parameter_probes.json")
    history = []
    for h in plan["horizons"]:
        for seed in rank_results([r for r in results if r["config"]["history"] == "expanding"], h)[:2]:
            c = seed["config"]
            history.append(make_config(c["spec"], c["feature_set"], h, "last1", c["input_mode"]))
    assert history == read_json(out / "frozen_history_probes.json")
    print("200组搜索及选型复核通过，开始复现最终预测与交易。", flush=True)
    comparisons = pd.read_csv(out / "冻结模型预测比较.csv")
    books = quote_lookup(stream)
    prediction_count, trade_count, record_count = 0, 0, 0
    trading_rows = []
    for identifier, item in execution["chosen"].items():
        c = item["config"]
        h = c["horizon"]
        bundle = joblib.load(out / "models" / f"{identifier}.joblib")
        assert bundle["config"] == c
        assert bundle["features"] == plan["input_catalog"][c["input_mode"]][c["feature_set"]]
        assert bundle["training_dates"] == (DATES[2:3] if c["history"] == "last1" else DATES[:3])
        stored_scores = {}
        for stage, dates in [("前推16", DATES[1:2]), ("前推17", DATES[2:3]),
                             ("检查18", DATES[3:4]), ("后三日回溯", DATES[4:])]:
            stored = pd.read_parquet(out / "predictions" / f"{stage}_{identifier}.parquet")
            target = data[data.trade_date.isin(dates)]
            np.testing.assert_array_equal(stored.ts_ns, target.ts_ns)
            assert stored.trade_date.tolist() == target.trade_date.tolist()
            check_probabilities(stored[["p_down", "p_flat", "p_up"]].to_numpy())
            np.testing.assert_allclose(stored.long_score, stored.p_up - stored.p_down)
            np.testing.assert_allclose(stored.short_score, -stored.long_score)
            if stage in ("检查18", "后三日回溯"):
                actual = make_scores(target, predict_candidate(bundle, target), h)
                pd.testing.assert_frame_equal(stored.reset_index(drop=True), actual.reset_index(drop=True),
                                              check_exact=False, atol=1e-8, rtol=1e-8)
                expected = comparisons[(comparisons.id == identifier) & (comparisons.stage == stage)].iloc[0]
                for name, value in prediction_metrics(actual, bundle["priors"]).items():
                    assert abs(value - expected[name]) < 1e-8
                prediction_count += 1
            else:
                sparse = pd.read_parquet(out / "search" / f"{identifier}_{dates[0]}.parquet")
                pd.testing.assert_frame_equal(stored[stored.evaluation_anchor].reset_index(drop=True), sparse.reset_index(drop=True))
            stored_scores[stage] = stored
        threshold16, _, _ = select_threshold(stored_scores["前推16"], books, plan["thresholds"], h)
        threshold18, passed, _ = select_threshold(stored_scores["检查18"], books, plan["thresholds"], h)
        assert threshold18 == execution["thresholds"][identifier]
        for stage, threshold in [("前推17", threshold16), ("检查18", threshold18), ("后三日回溯", threshold18)]:
            trades, checks = simulate_horizon(stored_scores[stage], books, threshold, h)
            stored = pd.read_csv(out / "trades" / f"{stage}_{identifier}.csv")
            pd.testing.assert_frame_equal(stored, trades, check_dtype=False, check_exact=False, atol=1e-7, rtol=1e-9)
            stat = summarize(trades, checks)
            assert stat["unresolved_positions"] == 0
            trading_rows.append({"id": identifier, "stage": stage, **stat})
            trade_count += 1
            record_count += len(trades)
            if stage == "前推17":
                first_pass = stat["trades"] >= 30 and stat["net_cny"] > 0
        assert execution["gates"][identifier] == bool(passed and first_pass)
    comparison_trades = pd.read_csv(out / "冻结模型交易比较.csv").set_index(["id", "stage"])
    for row in trading_rows:
        saved = comparison_trades.loc[(row["id"], row["stage"])]
        for key in ("trades", "gross_cny", "net_cny", "fee_cny", "mtm_drawdown"):
            assert abs(row[key] - saved[key]) < 1e-6
    for h in plan["horizons"]:
        identifier = selection["winners"][str(h)]["config"]["id"]
        t = pd.read_csv(out / "trades" / f"实际门控{h}秒.csv")
        assert summary["decisions"][str(h)] == "不交易" and not execution["gates"][identifier] and t.empty
        trade_count += 1
    result = {"status": "通过", "model_training_performed": False, "candidate_count": len(configs),
              "search_prediction_files": len(configs) * 2, "final_predictions_reproduced": prediction_count,
              "trade_files_reproduced": trade_count, "trade_records": record_count,
              "maximum_probability_sum_error": max_error, "probability_tolerance": "4 * 存储类型机器精度",
              "original_inputs_and_code_unchanged": True, "selection_and_gates_verified": True}
    destination = ROOT / "output_strategy_v1"
    destination.mkdir(exist_ok=True)
    (destination / "第五版兼容审计.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return result


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        audit()
