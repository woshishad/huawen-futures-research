"""独立检查第三版决策覆盖、预测指标、选型依据和逐笔交易。"""

import hashlib
import json
import unittest
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

from sc_data_research import ROOT, read_raw, prepare_stream
from sc_features_v2 import quote_lookup, spaced_sample
from sc_models_v3 import ENSEMBLE_NAME, ENSEMBLE_MEMBERS, predict_balanced

OUT = ROOT/"output_v3"


def main():
    """核对源数据和代码、模型选择、全部交易及保存预测，不修改实验结果。"""
    suite = unittest.defaultTestLoader.discover(str(ROOT/"tests"))
    tests = unittest.TextTestRunner(verbosity=1).run(suite)
    if not tests.wasSuccessful():
        raise AssertionError("测试失败，停止第三版验收。")
    plan = json.loads((OUT/"experiment_plan.json").read_text())
    summary = json.loads((OUT/"summary.json").read_text())
    frozen = json.loads((OUT/"frozen_model_selection.json").read_text())
    execution = json.loads((OUT/"frozen_trading_selection.json").read_text())
    for name, expected in plan["source_sha256"].items():
        assert hashlib.sha256((ROOT/"sc(1)"/name).read_bytes()).hexdigest()==expected
    for name, expected in plan["code_sha256"].items():
        assert hashlib.sha256((ROOT/"src"/name).read_bytes()).hexdigest()==expected, name
    for name, expected in plan["prior_output_sha256"].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected, "二版产物被改变"
    old = pd.read_parquet(ROOT/"output_v2/research_dataset.parquet")
    data = pd.read_parquet(OUT/"research_dataset.parquet")
    pd.testing.assert_frame_equal(data[list(old.columns)], old)
    assert np.isfinite(data[plan["features"]]).all().all()
    assert data.ts_ns.dtype==np.dtype("int64") and data.ts_ns.is_unique
    assert data.y8.isna().any(), "标签不完整的决策必须保留"
    assert not any(c.startswith(("y8", "net_", "future_")) for c in plan["features"])
    metrics = pd.read_csv(OUT/"预测模型比较.csv")
    pre = metrics[metrics.stage.isin(["前推16", "前推17"])]
    score = pre.groupby("model").balanced_accuracy.agg(lambda x: x.mean()-.25*x.std(ddof=0))
    assert frozen["selected"]==score.idxmax()==summary["selected_model"]==execution["selected"]
    assert frozen["selected_using"]==["2026-06-16", "2026-06-17"]
    # 逐个预测文件独立计算同覆盖分类指标，避免报告与预测文件不一致。
    prediction_files = 0
    for path in sorted((OUT/"predictions").glob("*.parquet")):
        prediction_files += 1
        stage, name = path.stem.split("_", 1)
        p = pd.read_parquet(path)
        arr = p[["p_down", "p_flat", "p_up"]].to_numpy()
        assert np.isfinite(arr).all() and (arr>=0).all()
        np.testing.assert_allclose(arr.sum(1), 1, atol=1e-8)
        np.testing.assert_array_equal(np.array([-1, 0, 1])[arr.argmax(1)], p.class_prediction)
        expected_dates = {"前推16": ["2026-06-16"], "前推17": ["2026-06-17"],
                          "后验检查18": ["2026-06-18"], "后三日回溯": plan["retrospective_dates"]}[stage]
        expected_data = data[data.trade_date.isin(expected_dates)]
        np.testing.assert_array_equal(p.ts_ns, expected_data.ts_ns)
        np.testing.assert_allclose(p.y8, expected_data.y8, equal_nan=True)
        d = spaced_sample(p[p.y8.notna()])
        metric = metrics[(metrics.stage==stage)&(metrics.model==name)].iloc[0]
        assert len(d)==metric.samples
        assert abs(balanced_accuracy_score(d.y8, d.class_prediction)-metric.balanced_accuracy)<1e-10
    # 用保存模型复算冻结候选，证明最终预测文件来自可复用模型。
    selected = frozen["selected"]
    names = ENSEMBLE_MEMBERS if selected==ENSEMBLE_NAME else [selected]
    retro = data[data.trade_date.isin(plan["retrospective_dates"])]
    probs = []
    for name in names:
        bundle = joblib.load(OUT/"models"/f"{name}.joblib")
        assert bundle["training_dates"]==["2026-06-15", "2026-06-16", "2026-06-17"]
        probs.append(predict_balanced(bundle, retro))
    saved = pd.read_parquet(OUT/"predictions"/f"后三日回溯_{selected}.parquet")
    np.testing.assert_allclose(np.mean(probs, axis=0), saved[["p_down", "p_flat", "p_up"]], atol=1e-10)
    stream = prepare_stream(read_raw())
    books = quote_lookup(stream)
    q = stream.set_index("ts_ns")
    decisions = data.set_index("ts_ns")
    trade_files, trade_count = 0, 0
    for path in sorted((OUT/"trades").glob("*.csv")):
        trade_files += 1
        t = pd.read_csv(path)
        if t.empty:
            continue
        trade_count += len(t)
        e, x, d = q.loc[t.entry_ns], q.loc[t.exit_ns], decisions.loc[t.decision_ns]
        assert (e.top_valid & x.top_valid.to_numpy()).all()
        assert (t.session_id.to_numpy()==e.session_id.to_numpy()).all()
        assert (t.session_id.to_numpy()==x.session_id.to_numpy()).all()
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
        np.testing.assert_allclose(t.entry_price/.1, np.rint(t.entry_price/.1), atol=1e-6)
        for sid, group in t.groupby("session_id"):
            qt = books[sid].ts_ns.to_numpy()
            np.testing.assert_array_equal(group.entry_ns, qt[np.searchsorted(qt, group.decision_ns.to_numpy()+int(.1e9))])
            np.testing.assert_array_equal(group.exit_ns, qt[np.searchsorted(qt, group.decision_ns.to_numpy()+int(8.1e9))])
    trade_metrics = pd.read_csv(OUT/"交易比较.csv")
    for row in trade_metrics.itertuples():
        t = pd.read_csv(OUT/"trades"/f"{row.stage}_{row.model}.csv")
        assert len(t)==row.trades
        assert abs(t.net_cny.sum()-row.net_cny)<1e-6
        assert row.unresolved_positions==0, "存在未平仓，不能宣称完整收益"
    if summary["decision"]=="不交易":
        assert not execution["gates"][selected]
        assert pd.read_csv(OUT/"trades/实际门控.csv").empty
    result = {"status": "通过", "unit_tests": tests.testsRun, "features": len(plan["features"]),
              "prediction_files_checked": prediction_files, "trade_files_checked": trade_files,
              "trade_records_checked": trade_count, "old_outputs_unchanged": True,
              "decision_and_label_coverage_equal_v2": True, "selected_model_reproduced": True,
              "selection_uses_only_forward16_17": True, "source_and_code_hashes_match": True,
              "decision": summary["decision"]}
    (OUT/"audit_checks.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
