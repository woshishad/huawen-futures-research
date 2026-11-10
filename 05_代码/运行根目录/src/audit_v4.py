"""第四版产物独立审计：仅读取并复算预测，不启动模型训练或组合搜索。"""

import hashlib
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score
from threadpoolctl import threadpool_limits

from sc_data_research import ROOT, read_raw, prepare_stream
from sc_features_v2 import quote_lookup, spaced_sample
from sc_models_v3 import predict_balanced
from sc_factor_search_v4 import CombinationSearch, candidate_key

OUT = ROOT/"output_v4"


def read_json(name):
    """明确提示训练尚未完成，不自动启动训练以补产物。"""
    path = OUT/name
    if not path.exists():
        raise FileNotFoundError(f"缺少{path}；请先自行启动并完成 src/run_research_v4.py。审计不会自动训练。")
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    """检查源数据、因子覆盖、搜索选择、保存模型和真实报价成交的一致性。"""
    plan = read_json("experiment_plan.json")
    summary = read_json("summary.json")
    frozen = read_json("frozen_combination.json")
    selected_list = read_json("最佳因子组合.json")
    execution = read_json("frozen_trading_selection.json")
    candidates = read_json("search_candidates.json")
    for name, expected in plan["source_sha256"].items():
        assert hashlib.sha256((ROOT/"sc(1)"/name).read_bytes()).hexdigest()==expected, name
    for name, expected in plan["code_sha256"].items():
        assert hashlib.sha256((ROOT/"src"/name).read_bytes()).hexdigest()==expected, name
    for name, expected in plan["prior_output_sha256"].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected, "第三版产物变更"
    old = pd.read_parquet(ROOT/"output_v3/research_dataset.parquet")
    data = pd.read_parquet(OUT/"research_dataset.parquet")
    pd.testing.assert_frame_equal(data[list(old.columns)], old)
    assert data.ts_ns.dtype==np.dtype("int64") and data.ts_ns.is_unique
    assert np.isfinite(data[plan["features"]]).all().all()
    assert data.y8.isna().any()
    assert len(plan["features"])==len(set(plan["features"]))
    assert not any(f.startswith(("y8", "net_", "future_")) for f in plan["features"])
    covered = plan["core"]+[f for pack in plan["packs"].values() for f in pack]
    assert len(covered)==len(set(covered))==len(plan["features"])
    assert set(covered)==set(plan["features"])
    assert len(candidates)<=plan["max_candidates"]
    assert len({r["candidate_id"] for r in candidates})==len(candidates)==summary["searched_candidates"]
    fold_dates = [(["2026-06-15"], "2026-06-16"), (["2026-06-15", "2026-06-16"], "2026-06-17")]
    for candidate in candidates:
        assert candidate_key(candidate["pool"], candidate["selection_count"])==candidate["candidate_id"]
        values = []
        for fold, (train_dates, validation_date) in zip(candidate["folds"], fold_dates, strict=True):
            assert fold["training_dates"]==train_dates
            assert fold["validation_date"]==validation_date
            assert set(fold["features"])<=set(candidate["pool"])
            assert len(fold["features"])==fold["feature_count"]
            if candidate["selection_count"] is not None:
                assert len(fold["features"])<=candidate["selection_count"]
            values.append(fold["balanced_accuracy"])
        assert abs(candidate["mean"]-np.mean(values))<1e-12
        assert abs(candidate["score"]-(np.mean(values)-.25*np.std(values)))<1e-12
    best = CombinationSearch.best(candidates)
    near = [r for r in candidates if r["score"]>=best["score"]-plan["compact_tolerance"]]
    compact = min(near, key=lambda r: (r["mean_feature_count"], -r["score"], r["candidate_id"]))
    identifier = best["candidate_id"]
    assert identifier==frozen["best"]["candidate_id"]==summary["selected"]["candidate_id"]
    assert identifier==selected_list["candidate_id"]==execution["selected"]
    assert compact["candidate_id"]==frozen["compact"]["candidate_id"]==summary["compact"]["candidate_id"]
    assert frozen["selected_using"]==["2026-06-16", "2026-06-17"]
    table = pd.read_csv(OUT/"冻结组合预测比较.csv")
    by_id = {c["candidate_id"]: c for c in candidates}
    prediction_files = 0
    for path in sorted((OUT/"predictions").glob("*.parquet")):
        prediction_files += 1
        stage, cid = path.stem.split("_", 1)
        p = pd.read_parquet(path)
        arr = p[["p_down", "p_flat", "p_up"]].to_numpy()
        assert np.isfinite(arr).all() and (arr>=0).all()
        np.testing.assert_allclose(arr.sum(1), 1, atol=1e-10)
        np.testing.assert_array_equal(np.array([-1, 0, 1])[arr.argmax(1)], p.class_prediction)
        dates = {"前推16": ["2026-06-16"], "前推17": ["2026-06-17"], "检查18": ["2026-06-18"],
                 "后三日回溯": plan["retrospective_dates"]}[stage]
        target = data[data.trade_date.isin(dates)]
        np.testing.assert_array_equal(p.ts_ns, target.ts_ns)
        np.testing.assert_allclose(p.y8, target.y8, equal_nan=True)
        sampled = spaced_sample(p[p.y8.notna()])
        actual = balanced_accuracy_score(sampled.y8, sampled.class_prediction)
        if stage.startswith("前推"):
            expected = next(r["balanced_accuracy"] for r in by_id[cid]["folds"] if r["validation_date"]==dates[0])
        else:
            row = table[(table.candidate_id==cid)&(table.stage==stage)].iloc[0]
            expected = row.balanced_accuracy
            assert len(sampled)==row.samples
            assert abs(f1_score(sampled.y8, sampled.class_prediction, average="macro")-row.macro_f1)<1e-10
            bundle = joblib.load(OUT/"models"/f"{cid}.joblib")
            assert bundle["training_dates"]==plan["search_dates"]
            np.testing.assert_allclose(predict_balanced(bundle, target), arr, atol=1e-10)
            if cid==identifier:
                assert bundle["features"]==selected_list["features"]
        assert abs(actual-expected)<1e-10
    # 成交复核只对照原始报价，不读取收益标签来决定哪些订单应该保留。
    stream = prepare_stream(read_raw())
    books = quote_lookup(stream)
    quote, decisions = stream.set_index("ts_ns"), data.set_index("ts_ns")
    trade_files, trade_count = 0, 0
    for path in sorted((OUT/"trades").glob("*.csv")):
        trade_files += 1
        t = pd.read_csv(path)
        if t.empty:
            continue
        trade_count += len(t)
        e, x, d = quote.loc[t.entry_ns], quote.loc[t.exit_ns], decisions.loc[t.decision_ns]
        assert (e.top_valid & x.top_valid.to_numpy()).all()
        assert (e.session_id.to_numpy()==t.session_id.to_numpy()).all()
        assert (x.session_id.to_numpy()==t.session_id.to_numpy()).all()
        assert (t.direction.abs()==1).all()
        assert (t.entry_ns-t.decision_ns>=int(.1e9)).all()
        assert (t.entry_ns-t.decision_ns<=int(2.1e9)).all()
        assert (t.exit_ns-t.decision_ns>=int(8.1e9)).all()
        assert (d.close_ns.to_numpy()-t.decision_ns.to_numpy()>int(20e9)).all()
        assert (t.entry_ns.to_numpy()[1:]>t.exit_ns.to_numpy()[:-1]).all()
        assert (d.spread<=3).all() and ((e.ask_price1-e.bid_price1)<=.3000001).all()
        long = t.direction.to_numpy()==1
        entry = np.where(long, e.ask_price1, e.bid_price1)
        exit_price = np.where(long, x.bid_price1, x.ask_price1)
        np.testing.assert_allclose(t.entry_price, entry, atol=1e-7)
        np.testing.assert_allclose(t.exit_price, exit_price, atol=1e-7)
        np.testing.assert_allclose(t.gross_cny, t.direction*(exit_price-entry)*1000, atol=1e-6)
        np.testing.assert_allclose(t.net_cny, t.gross_cny-40, atol=1e-6)
        for name in ("entry_price", "exit_price"):
            np.testing.assert_allclose(t[name]/.1, np.rint(t[name]/.1), atol=1e-6)
        for sid, group in t.groupby("session_id"):
            qt = books[sid].ts_ns.to_numpy()
            np.testing.assert_array_equal(group.entry_ns, qt[np.searchsorted(qt, group.decision_ns.to_numpy()+int(.1e9))])
            np.testing.assert_array_equal(group.exit_ns, qt[np.searchsorted(qt, group.decision_ns.to_numpy()+int(8.1e9))])
    trades = pd.read_csv(OUT/"冻结组合交易比较.csv")
    for row in trades.itertuples():
        t = pd.read_csv(OUT/"trades"/f"{row.stage}_{row.candidate_id}.csv")
        assert len(t)==row.trades and abs(t.net_cny.sum()-row.net_cny)<1e-6
        assert row.unresolved_positions==0, "有未平仓，不能宣称完整净收益"
    if summary["decision"]=="不交易":
        assert not execution["gates"][identifier]
        assert pd.read_csv(OUT/"trades/实际门控.csv").empty
    result = {"status": "通过", "model_training_performed": False, "feature_count": len(plan["features"]),
              "candidate_count": len(candidates), "prediction_files_checked": prediction_files,
              "trade_files_checked": trade_files, "trade_records_checked": trade_count,
              "source_and_code_hashes_match": True, "v3_outputs_unchanged": True,
              "causal_decision_and_label_coverage_equal_v3": True,
              "best_and_compact_selection_verified": True, "saved_models_reproduce_predictions": True,
              "decision": summary["decision"]}
    (OUT/"audit_checks.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
