"""第七版独立复核，加载冻结模型只做推理，绝不训练。"""

import argparse
from dataclasses import replace

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from common import ROOT, OUT, META, TARGETS, DATES, HORIZONS, Fees, Execution, digest, read, dump, current_eligible
from learners import predict, combine
from preprocess import fit_preprocess, weights
from factors import sequence_index
from scoring import evaluate_search, prediction_metrics, simulate, statistics
from benchmarks import holding, relative
from audit import trade_checks


def equivalent(left, right):
    """递归核对冻结记录、数组与浮点指标，不漏掉任何键。"""
    if isinstance(left, dict):
        assert set(left) == set(right)
        for k in left:
            equivalent(left[k], right[k])
    elif isinstance(left, np.ndarray):
        np.testing.assert_allclose(left, right, atol=1e-8, rtol=1e-8)
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            equivalent(a, b)
    elif isinstance(left, (float, np.floating)):
        assert np.isclose(left, right, atol=1e-7, rtol=1e-8), (left, right)
    else:
        assert left == right, (left, right)


def prepared_check():
    """核对数据、原标签、索引、盘口与新基准，保留精确纳秒时间。"""
    p = read(OUT / "prepared.json")
    for manifest in (p["manifest"], p["upstream_manifest"]):
        for name, expected in manifest.items():
            assert digest(ROOT / name) == expected, name
    data = pd.read_parquet(OUT / "dataset.parquet")
    previous = pd.read_parquet(ROOT / "output_v6/dataset.parquet")
    pd.testing.assert_frame_equal(data[previous.columns], previous)
    assert len(data) == 147165 and len(p["features"]["扩展262"]) == 262
    assert np.isfinite(data[p["features"]["扩展262"]]).all().all()
    saved = np.load(OUT / "sequence_index.npz")
    indexes, ages = sequence_index(data)
    np.testing.assert_array_equal(indexes, saved["indexes"])
    np.testing.assert_array_equal(ages, saved["ages"])
    books = joblib.load(ROOT / p["books_path"])
    fees, execution = Fees(**p["fees"]), Execution(**p["execution"])
    baselines = read(OUT / "持有基准.json")
    for stage, days in (("前推16", DATES[1:2]), ("前推17", DATES[2:3]), ("检查18", DATES[3:4]), ("后三日", DATES[4:])):
        equivalent(holding(data, books, fees, days, execution), baselines[stage])
    result = {"status": "通过", "rows": len(data), "nominal_factors": 262, "sequence_steps": 16,
              "sequence_features": len(p["sequence_features"]), "new_features_causal_prefix_days": p["causal_prefix_days"],
              "old_features_and_labels_unchanged": True, "model_training_performed": False}
    dump(OUT / "准备审计.json", result)
    print(result, flush=True)
    return p, data, books, indexes, ages, baselines


def full_check(p, data, books, indexes, ages, baselines):
    """重载42个基础折次模型、复现全部组合、选型及交易。"""
    destination = OUT / "train"
    experiment = read(destination / "experiment_plan.json")
    assert read(destination / "summary.json")["completed"]
    assert digest(OUT / "prepared.json") == experiment["prepared_sha256"]
    for name, value in experiment["code"].items():
        assert digest(ROOT / name) == value, name
    for name, value in read(destination / "output_manifest.json").items():
        assert digest(destination / name) == value, name
    fees, execution = Fees(**p["fees"]), Execution(**p["execution"])
    saved_predictions, means, model_count, prediction_count = {}, {}, 0, 0
    for phase in ("search", "final"):
        saved_predictions[phase], means[phase] = {}, {}
        for config in experiment["configs"]:
            name = config["id"]
            record = read(destination / "checkpoints" / f"{phase}_{name}.json")
            assert record["config"] == config and record["phase"] == phase
            saved_predictions[phase][name], means[phase][name] = [], []
            for fold_index, fold in enumerate(record["folds"]):
                dates = DATES[:fold_index + 1] if phase == "search" else DATES[:3]
                assert fold["training_dates"] == dates and max(dates) < min(fold["validation_dates"])
                suffix = DATES[fold_index + 1] if phase == "search" else "final"
                bundle = joblib.load(destination / "models" / f"{name}_{suffix}.joblib")
                assert bundle["config"] == config
                mask = data.trade_date.isin(dates) & current_eligible(data) & data[TARGETS].notna().all(axis=1)
                rows = np.flatnonzero(mask.to_numpy())
                assert len(rows) == fold["training_rows"] == bundle["training_rows"]
                preprocess = fit_preprocess(data, rows, p["features"][config["feature_set"]], config["feature_set"] == "训练内精选96")
                equivalent(preprocess, bundle["preprocess"])
                mean = np.average(data.iloc[rows][TARGETS], axis=0, weights=weights(data.iloc[rows]))
                np.testing.assert_allclose(mean, bundle["training_net_mean"])
                means[phase][name].append(mean.tolist())
                if "chosen_epochs" in bundle:
                    assert 1 <= bundle["chosen_epochs"] <= experiment["max_epochs"]
                    assert bundle["inner_train_last_ns"] + int(12e9) < bundle["inner_validation_first_ns"]
                stages = [(suffix, [suffix])] if phase == "search" else [("检查18", DATES[3:4]), ("后三日", DATES[4:])]
                for stage, days in stages:
                    validation = np.flatnonzero(data.trade_date.isin(days).to_numpy())
                    scores = pd.read_parquet(destination / "predictions" / f"{name}_{stage}.parquet")
                    pd.testing.assert_frame_equal(scores[META], data.iloc[validation][META].reset_index(drop=True))
                    actual = predict(bundle, data, validation, indexes, ages, device="cpu")
                    # GPU训练后的CPU推理允许合理浮点误差，交易复现仍用原保存预测。
                    pd.testing.assert_frame_equal(scores, actual, check_exact=False, atol=2e-4, rtol=2e-5)
                    saved_predictions[phase][name].append(scores)
                    prediction_count += 1
                model_count += 1
            print(f"{phase} {name} 预处理及冻结推理核对通过", flush=True)
        stages = DATES[1:3] if phase == "search" else ("检查18", "后三日")
        for recipe in experiment["ensembles"]:
            name = recipe["id"]
            saved_predictions[phase][name] = []
            means[phase][name] = means[phase][recipe["members"][0]]
            for i, stage in enumerate(stages):
                actual = combine(recipe, {m: saved_predictions[phase][m][i] for m in recipe["members"]})
                saved = pd.read_parquet(destination / "predictions" / f"{name}_{stage}.parquet")
                pd.testing.assert_frame_equal(actual, saved)
                saved_predictions[phase][name].append(saved)
                prediction_count += 1
    records, frozen = evaluate_search(saved_predictions["search"], data, books, fees, execution, baselines, means["search"])
    equivalent(records, read(destination / "search_evaluation.json"))
    equivalent(frozen, read(destination / "frozen_selection.json"))
    total_trades, check18 = 0, {}
    table = pd.read_csv(destination / "策略与基准.csv")
    forecasts = pd.read_csv(destination / "预测结果.csv")
    for stage in ("检查18", "后三日"):
        for name, expected in (("买入持有1手", baselines[stage]), ("全程空仓", {"net_cny": 0., "fee_cny": 0., "mtm_drawdown": 0., "trades": 0})):
            row = table[(table.策略 == name) & (table.阶段 == stage)]
            assert len(row) == 1
            for key in ("net_cny", "fee_cny", "mtm_drawdown", "trades"):
                equivalent(float(expected[key]), float(row.iloc[0][key]))
    for name, scores_by_stage in saved_predictions["final"].items():
        for i, (stage, days) in enumerate((("检查18", DATES[3:4]), ("后三日", DATES[4:]))):
            for h in HORIZONS:
                j = HORIZONS.index(h) * 2
                metric = prediction_metrics(scores_by_stage[i], data[data.trade_date.isin(days)], h, np.asarray(means["final"][name][0])[j:j + 2])
                stored = forecasts[(forecasts.模型 == name) & (forecasts.周期秒 == h) & (forecasts.阶段 == stage)]
                assert len(stored) == 1
                for key, value in metric.items():
                    assert pd.isna(stored.iloc[0][key]) if value is None else np.isclose(value, stored.iloc[0][key], atol=1e-7)
    for h in HORIZONS:
        choice = frozen["relative_active"][str(h)]
        if choice is None:
            continue
        name, threshold = choice["id"], choice["threshold"]
        for i, stage in enumerate(("检查18", "后三日")):
            variants = {"默认": execution}
            if stage == "后三日":
                variants.update({"延迟500毫秒": replace(execution, latency=.5), "双边各2跳": replace(execution, slip_ticks=2)})
            scores = saved_predictions["final"][name][i]
            for scenario, ex in variants.items():
                t, audit = simulate(scores, books, fees, ex, h, threshold)
                stem = f"{stage}_{h}_{scenario}"
                stored = pd.read_csv(destination / "trades" / f"{stem}.csv")
                pd.testing.assert_frame_equal(stored, t, check_dtype=False, check_exact=False, atol=1e-7, rtol=1e-9)
                equivalent(audit, read(destination / "trades" / f"{stem}_审计.json"))
                narrow = scores[META].copy()
                for side in ("long", "short"):
                    narrow[f"pred_{side}"] = scores[f"pred_{h}_{side}"]
                total_trades += trade_checks(t, narrow, books, fees, h, threshold, ex)
                benchmark = baselines[stage] if scenario == "默认" else holding(data, books, fees, DATES[4:], ex)
                stat = statistics(t, audit)
                row = table[(table.策略 == name) & (table.周期秒 == h) & (table.阶段 == stage) & (table.场景 == scenario)]
                assert len(row) == 1
                for key in ("net_cny", "fee_cny", "trades", "mtm_drawdown", "unresolved_positions"):
                    equivalent(float(stat[key]), float(row.iloc[0][key]))
                for key, value in relative(stat, benchmark).items():
                    equivalent(value, row.iloc[0][key])
                if stage == "检查18":
                    prior = next(r for r in records if r["id"] == name and r["horizon"] == h)
                    rel = relative(stat, benchmark)
                    check18[str(h)] = {"relative_pass": all(x["beats_hold"] and x["unresolved_positions"] == 0
                                                          for x in (prior["active16"], prior["active17"], {**stat, **rel})),
                                       "trades_16_17_18": prior["active16"]["trades"] + prior["active17"]["trades"] + stat["trades"],
                                       "not_worse_cash_18": rel["not_worse_cash"], "account_fee_confirmed": fees.account_confirmed}
    equivalent(check18, read(destination / "检查18.json"))
    result = {"status": "通过", "models_reproduced": model_count, "prediction_files": prediction_count,
              "trade_records_checked": total_trades, "model_training_performed": False,
              "independent_unseen": False, "account_fee_confirmed": p["account_fee_confirmed"]}
    dump(destination / "独立审计.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="第七版独立审计，不训练")
    parser.add_argument("--prepared-only", action="store_true")
    args = parser.parse_args()
    if not args.prepared_only and not (OUT / "train/summary.json").exists():
        raise FileNotFoundError("尚无第七版训练结果；请用户运行训练命令后再审计，或传--prepared-only。")
    with threadpool_limits(limits=4):
        prepared = prepared_check()
        if not args.prepared_only:
            full_check(*prepared)
