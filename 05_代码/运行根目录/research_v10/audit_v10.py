"""独立复核第十版：不训练，验证标签、历史边界、模型推理、选型及报价成交。"""

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "2"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from dataclasses import replace
import joblib
from threadpoolctl import threadpool_limits
from common_v10 import *
from models_v10 import predict
from policy_v10 import calibrate, metrics, simulate, statistics, signals, select
from run_v10 import check_plan
from audit import label_checks, trade_checks, equal


def model_check(path, plan):
    """独立重建训练预处理并复现保存预测，不调用任何模型拟合方法。"""
    with threadpool_limits(limits=2), threadpool_limits(limits=1, user_api="blas"):
        data = pd.read_parquet(ROOT/plan["dataset_path"])
        bundle = joblib.load(path)
        suffix, config = bundle["suffix"], bundle["config"]
        days = DATES[:4] if suffix=="final" else DATES[:DATES.index(suffix)]
        validation = DATES[4:] if suffix=="final" else [suffix]
        assert config in plan["configs"] and bundle["training_dates"]==days
        assert max(days) < min(validation)
        rows = training_rows(data, days)
        d = data.iloc[rows]
        assert bundle["training_rows"]==len(rows) and bundle["training_last_ns"]==int(d.ts_ns.max())
        rebuilt = preprocess(config, d, plan, suffix)
        for part in ("current", "sequence"):
            assert rebuilt[part]["features"]==bundle["preprocess"][part]["features"]
            for key in ("lower", "upper", "mean", "std"):
                np.testing.assert_allclose(rebuilt[part][key], bundle["preprocess"][part][key], rtol=0, atol=1e-10)
        assert rebuilt["dates"]==bundle["preprocess"]["dates"]
        np.testing.assert_allclose(bundle["training_mean"], np.average(target(d), axis=0, weights=weights(d)))
        np.testing.assert_allclose(bundle["training_quantiles"], np.quantile(target(d), QUANTILES, axis=0).T)
        if config["kind"] in NEURAL:
            assert 1 <= bundle["epochs"] <= plan["epochs"]
            assert bundle["inner_last_ns"]+int(10e9) < bundle["inner_valid_ns"]
        rows = np.flatnonzero(data.trade_date.isin(validation).to_numpy())
        actual = predict(bundle, data, rows, device="cpu")
        stored = pd.read_parquet(OUT/"predictions"/f"{path.stem}.parquet")
        pd.testing.assert_frame_equal(stored[META+["context_id"]], actual[META+["context_id"]], check_exact=True)
        pd.testing.assert_frame_equal(stored, actual, atol=1e-7, rtol=1e-7)
        _, q = arrays(stored)
        assert np.isfinite(q).all() and (np.diff(q, axis=-1)>=0).all()
        checkpoint = read(OUT/"checkpoints"/f"{path.stem}.json")
        assert checkpoint["plan_hash"]==digest(OUT/"experiment_plan.json")
        for name, expected in checkpoint["files"].items():
            assert digest(OUT/name)==expected
        return dict(model=config["id"], suffix=suffix, factors=rebuilt["current"]["features"])


def run(prepared_only=False):
    """全部检查成功后才生成通过标志，空仓不会跳过模型与标签审计。"""
    plan = read(OUT/"experiment_plan.json")
    check_plan(plan)
    data = pd.read_parquet(ROOT/plan["dataset_path"])
    assert data.ts_ns.is_unique and data.ts_ns.is_monotonic_increasing
    assert np.isfinite(data[plan["pool_features"]].to_numpy()).all()
    books = joblib.load(ROOT/plan["books_path"])
    fees, ex = Fees(**plan["fees"]), Execution(**plan["execution"])
    labels = label_checks(data, books, fees, ex)
    for suffix, names in plan["selected_by_fold"].items():
        old = joblib.load(ROOT/"output_v9/models"/f"lgb96_{suffix}.joblib")
        assert names==old["preprocess"]["current"]["features"]
        expected = DATES[:4] if suffix=="final" else DATES[:DATES.index(suffix)]
        assert old["training_dates"]==expected
    print(f"数据及继承标签独立核验：{labels}", flush=True)
    if prepared_only:
        dump(OUT/"准备审计.json", dict(status="通过", labels=labels, model_training_performed=False))
        return
    assert read(OUT/"summary.json")["completed"]
    for name, expected in read(OUT/"output_manifest.json").items():
        assert digest(OUT/name)==expected, name
    paths = sorted((OUT/"models").glob("*.joblib"))
    assert len(paths)==len(plan["configs"])*4
    factors = []
    with ProcessPoolExecutor(max_workers=3, max_tasks_per_child=1, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(model_check, path, plan) for path in paths]
        for i, future in enumerate(as_completed(futures), 1):
            result = future.result()
            factors.extend(dict(模型=result["model"], 折次=result["suffix"], 因子=f) for f in result["factors"])
            print(f"模型复现 {i}/{len(paths)} {result['model']} {result['suffix']}", flush=True)
    records = read(OUT/"search_evaluation.json")
    count = 0
    for record in records:
        name = record["id"]
        scores = [pd.read_parquet(OUT/"predictions"/f"{name}_{day}.parquet") for day in DATES[1:4]]
        cals = read(OUT/"calibration"/f"{name}.json")
        for key, n in (("before17", 1), ("before18", 2), ("final", 3)):
            equal(cals[key], calibrate(pd.concat(scores[:n], ignore_index=True), data))
        for i, day in enumerate((16, 17, 18)):
            bundle = joblib.load(OUT/"models"/f"{name}_{DATES[i+1]}.joblib")
            cal = None if day==16 else cals[f"before{day}"]
            equal(record[f"metric{day}"], metrics(scores[i], data, bundle, cal))
            equal(record[f"raw{day}"], metrics(scores[i], data, bundle))
        grid = []
        for g in record["grid17"]:
            p = g["policy"]
            t, a = simulate(scores[1], books, fees, p, cals["before17"], ex)
            actual = dict(policy=p, **statistics(t, a))
            equal(g, actual)
            grid.append(actual)
            count += trade_checks(t, signals(scores[1], p, cals["before17"]), books, fees, 8, p["threshold"], ex)
        assert [g["policy"] for g in grid]==plan["policies"]
        enough = [g for g in grid if g["trades"]>=5 and g["unresolved_positions"]==0]
        active = [g for g in grid if g["trades"]>0 and g["unresolved_positions"]==0]
        selected = max(enough or active or grid, key=lambda g: (g["utility"], -g["trades"], g["policy"]["id"]))
        equal(selected, record["selected17"])
        p = selected["policy"]
        t, a = simulate(scores[2], books, fees, p, cals["before18"], ex)
        equal(statistics(t, a), record["stat18"])
        assert record["gate"]==all(g["trades"]>=5 and g["net_cny"]>0 and g["unresolved_positions"]==0 for g in (selected, record["stat18"]))
        count += trade_checks(t, signals(scores[2], p, cals["before18"]), books, fees, 8, p["threshold"], ex)
    equal(select(records), read(OUT/"frozen_selection.json"))
    forecasts = pd.read_csv(OUT/"预测结果.csv")
    strategies = pd.read_csv(OUT/"策略结果.csv")
    by_name = {r["id"]: r for r in records}
    for name, rows in forecasts.groupby("模型"):
        s = pd.read_parquet(OUT/"predictions"/f"{name}_final.parquet")
        b = joblib.load(OUT/"models"/f"{name}_final.joblib")
        cal = read(OUT/"calibration"/f"{name}.json")["final"]
        for row in rows.to_dict("records"):
            part = s if row["阶段"]=="后三日" else s[s.trade_date==row["阶段"]]
            actual = metrics(part, data, b, cal if row["口径"]=="历史校准" else None)
            for key, value in actual.items():
                assert pd.isna(row[key]) if value is None else np.isclose(value, row[key], atol=1e-8)
        p = by_name[name]["selected17"]["policy"]
        for row in strategies[strategies["模型"]==name].to_dict("records"):
            execution = ex if row["场景"]=="默认" else replace(ex, latency=.5) if row["场景"]=="延迟500ms" else replace(ex, slip_ticks=2)
            t, a = simulate(s, books, fees, p, cal, execution)
            stem = f"{name}_{row['场景']}"
            stored = pd.read_csv(OUT/"trades"/f"{stem}.csv")
            pd.testing.assert_frame_equal(stored, t, check_dtype=False, atol=1e-8, rtol=1e-10)
            for field in ("decision_ns", "entry_ns", "exit_ns"):
                np.testing.assert_array_equal(stored[field].to_numpy(np.int64), t[field].to_numpy(np.int64))
            equal(read(OUT/"trades"/f"{stem}.json"), a)
            for key, value in statistics(t, a).items():
                assert pd.isna(row[key]) if value is None else np.isclose(value, row[key], atol=1e-8)
            count += trade_checks(t, signals(s, p, cal), books, fees, 8, p["threshold"], execution)
    pd.DataFrame(factors).to_csv(OUT/"实际入模因子.csv", index=False, encoding="utf-8-sig")
    result = dict(status="通过", model_training_performed=False, models_reproduced=len(paths),
                  predictions_reproduced=len(paths), trades_checked_including_repeated_policies=count,
                  labels=labels, independent_unseen=False, account_fee_confirmed=fees.account_confirmed)
    dump(OUT/"独立审计.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="第十版只读模型与成交复核")
    parser.add_argument("--prepared-only", action="store_true")
    with threadpool_limits(limits=2), threadpool_limits(limits=1, user_api="blas"):
        run(parser.parse_args().prepared_only)
