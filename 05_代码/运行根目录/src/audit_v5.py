"""第五版独立复核：检查计划、时序输入、各周期赢家和真实成交；不训练。"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import argparse
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from sc_data_research import ROOT, read_raw, prepare_stream
from sc_features_v2 import quote_lookup
from sc_inputs_v5 import temporal_inputs
from sc_models_v5 import HORIZONS, predict_candidate, make_config
from run_research_v5 import read_json, mark_evaluation, prediction_metrics, rank_results, DATES, make_scores


def main(profile):
    """只加载已有模型推理，不调用fit或通过缺失产物触发训练。"""
    out = ROOT/"output_v5"/profile
    required = ["experiment_plan.json", "summary.json", "frozen_selection.json", "frozen_trading.json"]
    for name in required:
        if not (out/name).exists():
            raise FileNotFoundError(f"缺少{name}，请先自行运行第五版训练。审计不会自动训练。")
    plan = read_json(out/"experiment_plan.json")
    frozen = read_json(out/"frozen_selection.json")
    execution = read_json(out/"frozen_trading.json")
    summary = read_json(out/"summary.json")
    for name, expected in plan["input_sha256"].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected, name
    for name, expected in plan["code_sha256"].items():
        assert hashlib.sha256((ROOT/"src"/name).read_bytes()).hexdigest()==expected, name
    stream = prepare_stream(read_raw())
    source = pd.read_parquet(ROOT/"output_v4/research_dataset.parquet")
    data = mark_evaluation(temporal_inputs(source, stream, plan["features"]))
    pd.testing.assert_frame_equal(data[list(source.columns)], source)
    for mode, sets in plan["input_catalog"].items():
        for columns in sets.values():
            assert np.isfinite(data[columns].to_numpy()).all(), mode
    for _, group in data[data.evaluation_anchor].groupby("session_id"):
        assert (group.ts_ns.diff().dropna()>=int(13e9)).all()
    expected_configs = plan["initial_configs"]+read_json(out/"frozen_parameter_probes.json")+read_json(out/"frozen_history_probes.json")
    assert len(expected_configs)==len({c["id"] for c in expected_configs})<=plan["max_config_count"]
    results, search_prediction_count = [], 0
    for c in expected_configs:
        rebuilt = make_config(c["spec"], c["feature_set"], c["horizon"], c["history"], c["input_mode"])
        assert rebuilt==c
        record = read_json(out/"search"/f"{c['id']}.json")
        assert record["config"]==c
        assert len(record["folds"])==2
        values = []
        for fold, base_dates, day in zip(record["folds"], [DATES[:1], DATES[:2]], DATES[1:3], strict=True):
            expected_dates = base_dates[-1:] if c["history"]=="last1" else base_dates
            assert fold["training_dates"]==expected_dates and fold["validation_date"]==day
            assert max(expected_dates)<day
            path = f"search/{c['id']}_{day}.parquet"
            assert hashlib.sha256((out/path).read_bytes()).hexdigest()==record["prediction_sha256"][path]
            scores = pd.read_parquet(out/path)
            expected = data[(data.trade_date==day)&data.evaluation_anchor]
            np.testing.assert_array_equal(scores.ts_ns, expected.ts_ns)
            np.testing.assert_allclose(scores.target, expected[f"y{c['horizon']}"])
            p = scores[["p_down", "p_flat", "p_up"]].to_numpy()
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-8)
            assert (p>=0).all() and np.isfinite(p).all()
            np.testing.assert_array_equal(np.array([-1, 0, 1])[p.argmax(1)], scores.prediction)
            metrics = prediction_metrics(scores, fold["priors"])
            assert metrics["samples"]==fold["samples"]
            for key in metrics:
                assert abs(metrics[key]-fold[key])<1e-8, (c["id"], key)
            values.append(metrics["balanced_accuracy"])
            search_prediction_count += 1
        assert abs(record["score"]-(np.mean(values)-.25*np.std(values)))<1e-10
        results.append(record)
    assert len(results)==summary["candidate_count"]==frozen["candidate_count"]
    assert frozen["selected_using"]==DATES[1:3]
    for h in HORIZONS:
        assert rank_results(results, h)[0]==frozen["winners"][str(h)]
    # 参数与最近1日对照的范围也必须由先前阶段排名确定，而不是事后增补。
    initial_ids = {c["id"] for c in plan["initial_configs"]}
    first = [r for r in results if r["config"]["id"] in initial_ids]
    expected_parameters = {}
    if profile=="full":
        for h in HORIZONS:
            for mode in plan["input_catalog"]:
                seeds = [r for r in rank_results(first, h) if r["config"]["input_mode"]==mode][:2]
                for seed in seeds:
                    c = seed["config"]
                    for spec in plan["specs"]:
                        if spec["kind"]==c["spec"]["kind"] and spec!=c["spec"]:
                            probe = make_config(spec, c["feature_set"], h, input_mode=mode)
                            if probe["id"] not in initial_ids:
                                expected_parameters[probe["id"]] = probe
    assert list(expected_parameters.values())==read_json(out/"frozen_parameter_probes.json")
    expanded = [r for r in results if r["config"]["history"]=="expanding"]
    history = []
    for h in HORIZONS:
        for seed in rank_results(expanded, h)[:2]:
            c = seed["config"]
            history.append(make_config(c["spec"], c["feature_set"], h, "last1", c["input_mode"]))
    assert history==read_json(out/"frozen_history_probes.json")
    comparisons = pd.read_csv(out/"冻结模型预测比较.csv")
    final_prediction_count = 0
    for identifier, item in execution["chosen"].items():
        config = item["config"]
        h = config["horizon"]
        bundle = joblib.load(out/"models"/f"{identifier}.joblib")
        assert bundle["config"]==config
        assert bundle["features"]==plan["input_catalog"][config["input_mode"]][config["feature_set"]]
        assert bundle["training_dates"]==(DATES[2:3] if config["history"]=="last1" else DATES[:3])
        for stage, dates in [("检查18", DATES[3:4]), ("后三日回溯", DATES[4:])]:
            target = data[data.trade_date.isin(dates)]
            stored = pd.read_parquet(out/"predictions"/f"{stage}_{identifier}.parquet")
            actual = make_scores(target, predict_candidate(bundle, target), h)
            pd.testing.assert_frame_equal(stored.reset_index(drop=True), actual.reset_index(drop=True), check_exact=False, atol=1e-8, rtol=1e-8)
            expected = comparisons[(comparisons.id==identifier)&(comparisons.stage==stage)].iloc[0]
            for key, value in prediction_metrics(actual, bundle["priors"]).items():
                assert abs(value-expected[key])<1e-8
            final_prediction_count += 1
    books = quote_lookup(stream)
    quote = stream.set_index("ts_ns")
    decision_table = data.set_index("ts_ns")
    trade_records, trade_files = 0, 0
    for path in sorted((out/"trades").glob("*.csv")):
        t = pd.read_csv(path)
        trade_files += 1
        if t.empty:
            continue
        trade_records += len(t)
        e, x, d = quote.loc[t.entry_ns], quote.loc[t.exit_ns], decision_table.loc[t.decision_ns]
        assert (e.top_valid & x.top_valid.to_numpy()).all()
        assert (e.session_id.to_numpy()==t.session_id.to_numpy()).all()
        assert (x.session_id.to_numpy()==t.session_id.to_numpy()).all()
        assert t.horizon_seconds.isin(HORIZONS).all() and (t.direction.abs()==1).all()
        np.testing.assert_array_equal(t.intended_exit_ns, t.decision_ns+t.horizon_seconds.astype("int64")*int(1e9)+int(.1e9))
        assert (t.entry_ns-t.decision_ns>=int(.1e9)).all()
        assert (t.entry_ns-t.decision_ns<=int(2.1e9)).all()
        assert (t.exit_ns>=t.intended_exit_ns).all()
        assert (d.close_ns.to_numpy()-t.decision_ns.to_numpy()>int(20e9)).all()
        assert (d.spread<=3).all() and ((e.ask_price1-e.bid_price1)<=.3000001).all()
        assert (t.entry_ns.to_numpy()[1:]>t.exit_ns.to_numpy()[:-1]).all()
        long = t.direction.to_numpy()==1
        entry = np.where(long, e.ask_price1, e.bid_price1)
        exit_price = np.where(long, x.bid_price1, x.ask_price1)
        np.testing.assert_allclose(t.entry_price, entry, atol=1e-7)
        np.testing.assert_allclose(t.exit_price, exit_price, atol=1e-7)
        np.testing.assert_allclose(t.gross_cny, t.direction*(exit_price-entry)*1000, atol=1e-6)
        np.testing.assert_allclose(t.net_cny, t.gross_cny-40, atol=1e-6)
        for col in ("entry_price", "exit_price"):
            np.testing.assert_allclose(t[col]/.1, np.rint(t[col]/.1), atol=1e-6)
        for sid, group in t.groupby("session_id"):
            qt = books[sid].ts_ns.to_numpy()
            np.testing.assert_array_equal(group.entry_ns, qt[np.searchsorted(qt, group.decision_ns.to_numpy()+int(.1e9))])
            np.testing.assert_array_equal(group.exit_ns, qt[np.searchsorted(qt, group.intended_exit_ns.to_numpy())])
    trading = pd.read_csv(out/"冻结模型交易比较.csv")
    for row in trading.itertuples():
        t = pd.read_csv(out/"trades"/f"{row.stage}_{row.id}.csv")
        assert len(t)==row.trades and abs(t.net_cny.sum()-row.net_cny)<1e-6
        assert row.unresolved_positions==0, "存在未平仓时不能宣称完整收益"
    for h in HORIZONS:
        identifier = frozen["winners"][str(h)]["config"]["id"]
        t = pd.read_csv(out/"trades"/f"实际门控{h}秒.csv")
        if summary["decisions"][str(h)]=="不交易":
            assert not execution["gates"][identifier] and t.empty
    result = {"status": "通过", "model_training_performed": False, "profile": profile,
              "candidate_count": len(results), "search_prediction_files": search_prediction_count,
              "final_predictions_reproduced": final_prediction_count, "trade_files": trade_files,
              "trade_records": trade_records, "inputs_and_code_hash_match": True,
              "horizon_and_exit_time_aligned": True, "selection_and_probes_verified": True,
              "decisions": summary["decisions"]}
    (out/"audit_checks.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="第五版不训练产物审计")
    parser.add_argument("--profile", choices=["quick", "full"], default="full")
    with threadpool_limits(limits=4):
        main(parser.parse_args().profile)
