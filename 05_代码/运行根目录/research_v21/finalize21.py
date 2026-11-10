"""Verify v21 deliverables and freeze the archive without changing old results."""

from common21 import *
from prepare21 import freeze
from PIL import Image
import json
import re


def main():
    plan = freeze()
    audit, stress_audit = read(OUT / "audit.json"), read(OUT / "压力核验.json")
    assert audit["passed"] and audit["strategy_replays"] == 64 and audit["trades_replayed"] == 239
    assert audit["model_bundles"] == 6 and audit["prediction_rows_replayed"] == 266052
    assert audit["signal_side_values_checked"] == 3189664 and audit["target_points"] == 1710
    assert stress_audit["passed"] and stress_audit["scenario_replays"] == 96 and stress_audit["independent_replays"] == 24
    final = pd.read_csv(OUT / "策略结果_final.csv")
    table = final.set_index(["entry", "variant", "policy"])
    assert len(table) == 32 and not table.index.duplicated().any()
    for variant, count, value in (("base", 9, -4720), ("direction", 3, 560),
                                   ("past_amplitude", 2, 440), ("predicted_amplitude", 2, 340)):
        row = table.loc[("stack_rules_positive", variant, "hold60")]
        assert row.trades == count and row.net_cny == value
    assert table.loc[("stack_rules_positive", "predicted_amplitude", "hold8"), "net_cny"] == -1060
    assert table.loc[("gru_rank99", "predicted_amplitude", "hold60"), "net_cny"] == 340
    assert table.loc[("cat_positive", "predicted_amplitude", "hold60"), "net_cny"] == 120
    assert final.unresolved_positions.eq(0).all()
    early = pd.read_csv(OUT / f"策略结果_{DATES[3]}.csv")
    qualified = early[early.variant.ne("base") & early.trades.ge(3) & early.net_cny.gt(0) & early.unresolved_positions.eq(0)]
    selection = read(OUT / "frozen_selection.json")
    assert qualified.empty and not selection["early_pass"] and selection["entry"] is None
    assert selection["policy"] == selection["production_policy"] == "cash" and not selection["independent_unseen"]
    total_trades = 0
    for phase in (DATES[3], "final"):
        for row in pd.read_csv(OUT / f"策略结果_{phase}.csv").itertuples(index=False):
            trades = pd.read_csv(OUT / "trades" / f"{row.entry}_{row.variant}_{row.policy}_{phase}.csv")
            assert len(trades) == row.trades
            np.testing.assert_allclose(trades.net_cny.sum(), row.net_cny, atol=1e-7)
            total_trades += len(trades)
    assert total_trades == audit["trades_replayed"]
    stress = pd.read_csv(OUT / "执行压力测试.csv")
    assert len(stress) == 96
    for row in stress.itertuples(index=False):
        trades = pd.read_csv(OUT / "stress_trades" / f"{row.entry}_{row.variant}_{row.policy}_{row.scenario}.csv")
        assert len(trades) == row.trades
        np.testing.assert_allclose(trades.net_cny.sum(), row.net_cny, atol=1e-7)
    costs = pd.read_csv(OUT / "固定成交时刻成本冲击.csv")
    assert len(costs) == 64
    for row in costs.itertuples(index=False):
        baseline = table.loc[(row.entry, row.variant, row.policy)]
        np.testing.assert_allclose(row.frozen_fill_net, baseline.net_cny-baseline.trades*row.extra_cost_per_trade)
    rule_shock = costs.query("entry=='stack_rules_positive' and variant=='predicted_amplitude' and policy=='hold60' and scenario=='extra_tick_each_side'").iloc[0]
    assert rule_shock.frozen_fill_net == -60
    episodes = pd.read_csv(OUT / "盈利交易预测与重叠片段.csv")
    filtered = episodes[episodes.variant.eq("predicted_amplitude")]
    assert len(episodes) == 8 and episodes.overlap_episode.nunique() == 3
    assert filtered.overlap_episode.nunique() == 2 and filtered.trade_date.nunique() == 1
    assert episodes.label_resolved.all()
    checkpoints = list((OUT / "checkpoints").glob("*.json"))
    assert len(checkpoints) == 6
    for path in checkpoints:
        record = read(path)
        assert record["plan_hash"] == digest(OUT / "plan.json")
        assert record["last_label_ns"] < record["next_ns"]
        for name, h in record["files"].items():
            assert digest(OUT / name) == h
    for name, h in read(OUT / "prepared.json")["files"].items():
        assert digest(OUT / name) == h
    for name, h in plan["protected"].items():
        assert digest(WORKSPACE / name) == h, name
    assert len(plan["protected"]) == 1186
    for path in OUT.rglob("*.json"):
        json.loads(path.read_text(), parse_constant=lambda v: (_ for _ in ()).throw(ValueError(v)))
    tests = (LOG / "tests.log").read_text()
    assert re.search(r"Ran 6 tests", tests) and tests.rstrip().endswith("OK")
    assert digest(SOURCE / "test21.py") == plan["code"]["test21.py"]
    summary = read(OUT / "summary.json")
    assert summary["newly_trained_model_bundles"] == 6 and summary["feature_count"] == 440
    assert summary["final_resolved_metric_points"] == 50083 and summary["final_common_eligible_points"] == 68113
    assert summary["final_large_range_points"] == 470 and summary["final_amplitude_gate_points"] == 41
    assert summary["final_amplitude_true_positives"] == 3 and not summary["independent_unseen"]
    metrics = pd.read_csv(OUT / "预测指标_final.csv").iloc[0]
    assert metrics.samples == summary["final_resolved_metric_points"]
    np.testing.assert_allclose(metrics.gate_precision, 3/41)
    np.testing.assert_allclose(metrics.gate_recall, 3/470)
    images = list(OUT.glob("*.png"))
    assert len(images) == 2
    for path in images:
        with Image.open(path) as im:
            assert min(im.size) > 500 and np.asarray(im.convert("RGB")).std() > 10
    docs = list(SOURCE.glob("*.md"))+list(DOC.glob("*.md"))+list(OUT.glob("*.md"))
    docs += [WORKSPACE / p for p in ("README.md", "01_研究总览/当前研究结论.md", "01_研究总览/实验路线与版本关系.md",
              "02_研究文档/README.md", "04_实验结果/README.md", "05_代码/README.md", "06_运行日志/README.md")]
    pending = {OUT / "交付核验.json", OUT / "本轮最终清单.json"}
    targets = []
    for doc in docs:
        for target in re.findall(r"\]\(([^)]+)\)", doc.read_text(encoding="utf-8")):
            if not target.startswith(("http://", "https://", "#")):
                path = (doc.parent / target.split("#")[0]).resolve()
                assert path.exists() or path in pending, (str(doc), str(path))
                targets.append(path)
    report = (DOC / "第二十一版方向与波动联合过滤验证报告.md").read_text()
    for fact in ("50,083", "68,113", "470", "41", "1,186", "91.53%", "7.32%", "cash"):
        assert fact in report, fact
    dump(OUT / "交付核验.json", dict(passed=True, unit_tests=6, frozen_fit_code_unchanged=True,
        strategy_replays=64, baseline_trade_records=239, stress_replays=96, independently_replayed_stress=24,
        trained_model_bundles=6, fixed_fill_cost_rows=64, protected_files=len(plan["protected"]),
        local_links=len(targets), charts=2, report_facts_checked=True, independent_unseen=False,
        postfit_scripts=["audit21.py", "study21.py", "diagnose21.py", "report21.py", "finalize21.py"]))
    paths = [p for folder in (SOURCE, DOC, OUT, LOG) for p in folder.rglob("*")
             if p.is_file() and p.name != "本轮最终清单.json" and "__pycache__" not in p.parts]
    manifest = {str(p.relative_to(WORKSPACE)): digest(p) for p in sorted(paths)}
    dump(OUT / "本轮最终清单.json", manifest)
    for name, h in manifest.items():
        assert digest(WORKSPACE / name) == h
    assert all(p.exists() for p in targets)
    print(dict(passed=True, archived_files=len(manifest), local_links=len(targets), protected_files=len(plan["protected"])), flush=True)


if __name__ == "__main__":
    main()
