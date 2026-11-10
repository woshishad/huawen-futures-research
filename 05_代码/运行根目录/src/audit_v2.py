"""独立复核第二版落盘产物，逐笔核对原始报价、延迟、成本与门控。"""

import hashlib
import json
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

from sc_data_research import ROOT, OUT


def main():
    """执行回归测试并验证模型/回测产物与源数据保持一致。"""
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    test_result = unittest.TextTestRunner(verbosity=1).run(suite)
    if not test_result.wasSuccessful():
        raise AssertionError("关键约束测试未通过，不能完成验收。")
    plan = json.loads((OUT / "experiment_plan.json").read_text())
    summary = json.loads((OUT / "summary.json").read_text())
    for name, expected in plan["source_sha256"].items():
        assert hashlib.sha256((ROOT / "sc(1)" / name).read_bytes()).hexdigest() == expected, name
    for name, expected in plan["code_sha256"].items():
        assert hashlib.sha256((ROOT / "src" / name).read_bytes()).hexdigest() == expected, name
    quotes = pd.read_parquet(OUT / "quote_stream.parquet").set_index("ts_ns")
    decisions = pd.read_parquet(OUT / "research_dataset.parquet").set_index("ts_ns")
    assert decisions.index.is_unique
    assert decisions.y8.isna().any(), "缺少标签的因果决策必须保留"
    assert np.isfinite(decisions[plan["features"]]).all().all()
    assert not any(n.startswith(("y", "net_", "future_")) for n in plan["features"])
    inspected_files, inspected_trades = 0, 0
    for path in sorted((OUT / "trades").glob("*.csv")):
        t = pd.read_csv(path)
        inspected_files += 1
        if t.empty:
            continue
        inspected_trades += len(t)
        entry = quotes.loc[t.entry_ns]
        exit_quotes = quotes.loc[t.exit_ns]
        signal = decisions.loc[t.decision_ns]
        assert (entry.session_id.to_numpy() == t.session_id.to_numpy()).all()
        assert (exit_quotes.session_id.to_numpy() == t.session_id.to_numpy()).all()
        assert (entry.top_valid & exit_quotes.top_valid.to_numpy()).all()
        assert (t.entry_ns-t.decision_ns >= int(.1e9)).all()
        assert (t.entry_ns-t.decision_ns <= int(2.1e9)).all()
        assert (t.exit_ns-t.decision_ns >= int(8.1e9)).all()
        assert (signal.close_ns.to_numpy()-t.decision_ns.to_numpy() > 20e9).all()
        assert (t.entry_ns.to_numpy()[1:] > t.exit_ns.to_numpy()[:-1]).all()
        long = t.direction.to_numpy() == 1
        ep = np.where(long, entry.ask_price1, entry.bid_price1)
        xp = np.where(long, exit_quotes.bid_price1, exit_quotes.ask_price1)
        np.testing.assert_allclose(t.entry_price, ep, atol=1e-7)
        np.testing.assert_allclose(t.exit_price, xp, atol=1e-7)
        np.testing.assert_allclose(t.gross_cny, t.direction*(xp-ep)*1000, atol=1e-6)
        np.testing.assert_allclose(t.net_cny, t.gross_cny-40, atol=1e-6)
        np.testing.assert_allclose(t.entry_price/.1, np.rint(t.entry_price/.1), atol=1e-6)
        np.testing.assert_allclose(t.exit_price/.1, np.rint(t.exit_price/.1), atol=1e-6)
    compare = pd.read_csv(OUT / "模型比较.csv")
    for _, row in compare[compare.split == "回溯留出三日"].iterrows():
        t = pd.read_csv(OUT / "trades" / f"{row.model}_回溯三日.csv")
        assert len(t) == row.trades
        assert abs(t.net_cny.sum()-row.net_cny) < 1e-6
        assert row.unresolved_positions == 0, "有未平仓时不得给出完整绩效结论"
    if summary["decision"] == "不交易":
        assert pd.read_csv(OUT / "trades" / "实际门控_回溯三日.csv").empty
        assert summary["gated_retrospective"]["trades"] == 0
    result = {"status": "通过", "unit_tests": test_result.testsRun,
              "inspected_trade_files": inspected_files, "inspected_trades_including_repeated_partitions": inspected_trades,
              "source_and_code_hashes_match": True, "feature_count": len(plan["features"]),
              "decision": summary["decision"], "checks": ["因果前缀一致", "标签不筛选决策", "缺失退出不静默删除",
                       "断流重新预热", "纳秒整数", "真实10秒间隔", "所有交易核对独立报价",
                       "不跨时段持仓", "最小跳动", "延迟和手续费", "真实不交易门控", "训练及回测汇总一致"]}
    (OUT / "audit_checks.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
