"""第八版只读复核：重载所有冻结模型，不重新训练，不改变任何选择结果。"""

from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
import experiment as exp
from audit_v7 import equivalent


def run():
    """复核哈希、特征、训练边界、全部预测、搜索门槛和最终逐笔成交。"""
    plan = exp.read(exp.DEST / "experiment_plan.json")
    summary = exp.read(exp.DEST / "summary.json")
    assert summary["completed"] and not summary["independent_unseen"]
    for manifest, root in ((plan["input_sha256"], exp.ROOT), (plan["code_sha256"], exp.ROOT),
                           (exp.read(exp.DEST / "output_manifest.json"), exp.DEST)):
        for name, expected in manifest.items():
            assert exp.digest(root / name) == expected, name
    data = pd.read_parquet(exp.DEST / "dataset.parquet")
    assert data.ts_ns.is_unique and data.ts_ns.is_monotonic_increasing
    assert np.isfinite(data[plan["pool_features"]]).all().all()
    original = pd.read_parquet(exp.ROOT / "output_v7/dataset.parquet")
    pd.testing.assert_frame_equal(data, exp.expand(original)[0])
    books = joblib.load(exp.ROOT / plan["books_path"])
    fees, execution = exp.Fees(**plan["fees"]), exp.Execution(**plan["execution"])
    exp.label_checks(data, books, fees, execution)
    model_count, prediction_count, trade_count = 0, 0, 0
    cache, means = {}, {}
    factor_rows = []
    for path in sorted((exp.DEST / "models").glob("*.joblib")):
        bundle = joblib.load(path)
        config, days = bundle["config"], bundle["training_dates"]
        h = config["horizon"]
        suffix = "final" if path.stem.endswith("_final") else path.stem[-10:]
        validation = exp.DATES[3:] if suffix == "final" else [suffix]
        assert days == (exp.DATES[:3] if suffix == "final" else exp.DATES[:exp.DATES.index(suffix)])
        assert max(days) < min(validation)
        targets = [f"target_{h}_{s}" for s in ("long", "short")]
        train = data[data.trade_date.isin(days) & exp.current_eligible(data) & data[targets].notna().all(axis=1)]
        assert len(train) == bundle["training_rows"]
        assert bundle["training_last_ns"] == int(train.ts_ns.max()) < int(data[data.trade_date.isin(validation)].ts_ns.min())
        features = plan["base_features"] if config["features"] == "base" else plan["pool_features"]
        if config["features"] == "select":
            features, ranking = exp.select_features(train, features, h)
            equivalent(ranking, bundle["ranking"])
        equivalent(exp.fitted_scale(train, features), bundle["scaler"])
        equivalent(np.average(train[targets], axis=0, weights=exp.weights(train)), bundle["training_mean"])
        scores = pd.read_parquet(exp.DEST / "predictions" / (path.stem + ".parquet"))
        actual = exp.predict(bundle, data[data.trade_date.isin(validation)])
        # 纳秒时间及决策元信息必须精确相等，不能被浮点相对容差掩盖。
        pd.testing.assert_frame_equal(scores[exp.META], actual[exp.META], check_exact=True)
        pd.testing.assert_frame_equal(scores, actual, check_exact=False, atol=1e-10, rtol=1e-10)
        cache[(config["id"], h, suffix)] = scores
        means[(config["id"], h, suffix)] = bundle["training_mean"]
        factor_rows.extend({"模型": config["id"], "期限秒": h, "折次": suffix, "因子": f,
                            "训练内筛选分数": bundle["ranking"].get(f), "新增因子": f.startswith("v8_")} for f in features)
        model_count += 1
        prediction_count += 1
    records = exp.read(exp.DEST / "search_evaluation.json")
    frozen = exp.read(exp.DEST / "frozen_selection.json")

    def scores_for(name, h, suffix):
        """组合只按冻结等权规则计算，元数据必须逐行一致。"""
        if name != "fixed_mean":
            return cache[(name, h, suffix)]
        members = [cache[(m, h, suffix)] for m in plan["ensemble"]]
        result = members[0][exp.META].copy()
        for member in members[1:]:
            pd.testing.assert_frame_equal(result, member[exp.META])
        result[["pred_long", "pred_short"]] = np.mean([m[["pred_long", "pred_short"]].to_numpy() for m in members], axis=0)
        return result

    for record in records:
        name, h = record["id"], record["horizon"]
        for i, day in enumerate(exp.DATES[1:3]):
            scores = scores_for(name, h, day)
            mean = means[(plan["ensemble"][0] if name == "fixed_mean" else name, h, day)]
            equivalent(exp.metric(scores, data[data.trade_date == day], h, mean), record[f"metric{16+i}"])
        grid = []
        for saved in record["grid16"]:
            scores = scores_for(name, h, exp.DATES[1])
            t,a = exp.simulate(scores, books, fees, execution, h, saved["threshold"], saved["max_spread"])
            actual = {"threshold": saved["threshold"], "max_spread": saved["max_spread"], **exp.statistics(t,a)}
            equivalent(actual, saved)
            trade_count += exp.trade_checks(t, scores, books, fees, h, saved["threshold"], execution)
            grid.append(actual)
        active = [g for g in grid if g["trades"] > 0 and g["unresolved_positions"] == 0]
        chosen = max(active or grid, key=lambda g: (g["utility"], -g["trades"], g["threshold"]))
        equivalent(chosen, record["selected16"])
        t,a = exp.simulate(scores_for(name,h,exp.DATES[2]), books, fees, execution, h, chosen["threshold"], chosen["max_spread"])
        equivalent(exp.statistics(t,a), record["stat17"])
        assert record["gate"] == all(s["trades"] >= 10 and s["net_cny"] > 0 and s["unresolved_positions"] == 0 for s in (chosen, record["stat17"]))
    for h in exp.HORIZONS:
        group = [r for r in records if r["horizon"] == h]
        forecast = min(group, key=lambda r: ((r["metric16"]["rmse_ratio"]+r["metric17"]["rmse_ratio"])/2, r["id"]))
        assert frozen[str(h)]["forecast"] == forecast["id"]
        active = [r for r in group if r["selected16"]["trades"] > 0]
        candidate = max(active, key=lambda r: (r["stat17"]["utility"], r["selected16"]["utility"], r["id"])) if active else forecast
        assert frozen[str(h)]["candidate"] == candidate["id"]
        equivalent(frozen[str(h)]["candidate_threshold"], candidate["selected16"]["threshold"])
        assert frozen[str(h)]["candidate_spread"] == candidate["selected16"]["max_spread"]
        qualified = [r for r in group if r["gate"]]
        approved = max(qualified, key=lambda r: r["stat17"]["utility"]) if qualified else None
        assert frozen[str(h)]["policy"] == (approved["id"] if approved else "cash")
        equivalent(frozen[str(h)]["policy_threshold"], approved["selected16"]["threshold"] if approved else None)
        equivalent(frozen[str(h)]["policy_spread"], approved["selected16"]["max_spread"] if approved else None)
    forecast_table = pd.read_csv(exp.DEST / "预测结果.csv")
    for row in forecast_table.to_dict("records"):
        name, h, stage = row["模型"], row["周期秒"], row["阶段"]
        days = exp.DATES[3:4] if stage == "检查18" else exp.DATES[4:]
        scores = scores_for(name,h,"final")
        mean = means[(plan["ensemble"][0] if name == "fixed_mean" else name, h, "final")]
        metrics = exp.metric(scores[scores.trade_date.isin(days)], data[data.trade_date.isin(days)], h, mean)
        for key,value in metrics.items():
            equivalent(value, row[key])
    table = pd.read_csv(exp.DEST / "策略结果.csv")
    for row in table.to_dict("records"):
        name, h, stage = row["模型"], row["周期秒"], row["阶段"]
        if name == "cash":
            assert row["trades"] == 0 and row["net_cny"] == 0 and pd.isna(row["win_rate"])
            continue
        choice = frozen[str(h)]
        prefix = "candidate" if row["口径"] == "候选诊断" else "policy"
        threshold, spread = choice[f"{prefix}_threshold"], choice[f"{prefix}_spread"]
        ex = execution if row["场景"] == "默认" else exp.replace(execution, latency=.5) if row["场景"] == "500毫秒延迟" else exp.replace(execution, slip_ticks=2)
        days = exp.DATES[3:4] if stage == "检查18" else exp.DATES[4:]
        scores = scores_for(name,h,"final")
        scores = scores[scores.trade_date.isin(days)]
        trades,audit = exp.simulate(scores, books, fees, ex, h, threshold, spread)
        stem = f"{stage}_{h}_{row['口径']}_{row['场景']}"
        saved = pd.read_csv(exp.DEST / "trades" / (stem + ".csv"))
        pd.testing.assert_frame_equal(saved, trades, check_dtype=False, check_exact=False, atol=1e-8, rtol=1e-10)
        equivalent(exp.read(exp.DEST / "trades" / (stem + ".json")), audit)
        trade_count += exp.trade_checks(trades, scores, books, fees, h, threshold, ex)
        for key,value in exp.statistics(trades,audit).items():
            assert pd.isna(row[key]) if value is None else np.isclose(value,row[key],atol=1e-8)
    pd.DataFrame(factor_rows).to_csv(exp.DEST / "实际入模因子.csv", index=False, encoding="utf-8-sig")
    result = {"status": "通过", "models_reproduced": model_count, "prediction_files": prediction_count,
              "trade_records_checked_including_repeated_thresholds": trade_count,
              "input_code_output_hashes_verified": True, "model_training_performed": False,
              "independent_unseen": False, "account_fee_confirmed": fees.account_confirmed}
    exp.dump(exp.DEST / "独立审计.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        run()
