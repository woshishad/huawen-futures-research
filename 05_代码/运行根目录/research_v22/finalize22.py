"""Check delivered claims, frozen lineage and archives; no policy retuning."""

from common22 import *
from prepare22 import freeze
from PIL import Image
import json
import re


def main():
    plan = freeze()
    audit = read(OUT / "audit.json")
    assert audit["passed"] and audit["model_bundles"] == 18 and audit["strategy_replays"] == 80
    assert audit["trades_replayed"] == 99 and audit["prediction_rows_replayed"] == 798156
    assert audit["target_points"] == 1595 and audit["signal_side_values_checked"] == 3987080
    pressure = read(OUT / "压力核验.json")
    assert pressure["passed"] and pressure["scenario_replays"] == 120 and pressure["independent_replays"] == 24
    diag = read(OUT / "期限诊断核验.json")
    assert diag["passed"] and diag["diagnostic_points"] == 49301 and diag["independent_side_checks"] == 242
    for checkpoint in [read(OUT / "prepared.json"), diag]:
        for name, h in checkpoint["files"].items():
            assert digest(OUT / name) == h, name
    checkpoints = list((OUT / "checkpoints").glob("*.json"))
    assert len(checkpoints) == 18
    for path in checkpoints:
        record = read(path)
        assert record["plan_hash"] == digest(OUT / "plan.json")
        assert record["last_label_ns"] < record["next_ns"]
        for name, h in record["files"].items():
            assert digest(OUT / name) == h
    total_trades = 0
    for phase in (DATES[3], "final"):
        table = pd.read_csv(OUT / f"策略结果_{phase}.csv")
        assert len(table) == 40
        assert not table.duplicated(["entry", "variant", "policy"]).any()
        assert table.unresolved_positions.eq(0).all()
        new = table[table.variant.isin(["mean_space", "upper_space", "upper_risk"])]
        assert len(new) == 24 and new.trades.eq(0).all() and new.net_cny.eq(0).all()
        for row in table.itertuples(index=False):
            trades = pd.read_csv(OUT / "trades" / f"{row.entry}_{row.variant}_{row.policy}_{phase}.csv")
            assert len(trades) == row.trades
            np.testing.assert_allclose(trades.net_cny.sum(), row.net_cny, atol=1e-7)
            if len(trades):
                np.testing.assert_allclose(trades.entry_price/TICK, np.rint(trades.entry_price/TICK), atol=1e-8)
                np.testing.assert_allclose(trades.exit_price/TICK, np.rint(trades.exit_price/TICK), atol=1e-8)
                np.testing.assert_allclose(trades.gross_cny-trades.fee_cny, trades.net_cny, atol=1e-7)
            total_trades += len(trades)
    assert total_trades == 99
    final = pd.read_csv(OUT / "策略结果_final.csv").set_index(["entry", "variant", "policy"])
    assert final.loc[("stack_rules_positive", "direction", "hold60"), "net_cny"] == 560
    assert final.loc[("stack_rules_positive", "predicted_amplitude", "hold60"), "net_cny"] == 340
    selection = read(OUT / "frozen_selection.json")
    assert selection["entry"] is None and not selection["early_pass"] and selection["policy"] == "cash"
    assert selection["production_policy"] == "cash" and not selection["independent_unseen"]
    stress = pd.read_csv(OUT / "执行压力测试.csv")
    assert len(stress) == 120
    for row in stress.itertuples(index=False):
        trades = pd.read_csv(OUT / "stress_trades" / f"{row.entry}_{row.variant}_{row.policy}_{row.scenario}.csv")
        assert len(trades) == row.trades
        np.testing.assert_allclose(trades.net_cny.sum(), row.net_cny, atol=1e-7)
    fixed = pd.read_csv(OUT / "固定成交时刻成本冲击.csv")
    assert len(fixed) == 80
    for row in fixed.itertuples(index=False):
        baseline = final.loc[(row.entry, row.variant, row.policy)]
        assert row.trades == baseline.trades
        np.testing.assert_allclose(row.frozen_fill_net, baseline.net_cny-baseline.trades*row.extra_cost_per_trade)
    relations = pd.read_csv(OUT / "短长窗口关系摘要.csv").set_index("side")
    for side, wins, miss in (("long", 4913, 4723), ("short", 6862, 6588)):
        row = relations.loc[side]
        assert row.resolved_points == 49301 and row.profit60_points == wins and row.profit60_without_space8 == miss
        np.testing.assert_allclose(row.share_without_space8, miss/wins)
        assert row.mean_hypothetical_net60 < 0
    cross = pd.read_csv(OUT / "八秒空间与六十秒结果交叉.csv")
    assert cross.query("scope=='final'").groupby("side").points.sum().eq(49301).all()
    b = pd.read_csv(OUT / "开仓门槛瓶颈.csv")
    direction = b.query("scope=='final' and domain=='direction_only'")
    assert direction.mean_positive.eq(0).all() and direction.upper_ge1.eq(0).all()
    assert direction.risk_le10.gt(0).all()
    summary = read(OUT / "summary.json")
    assert summary["model_bundles"] == 18 and summary["new_filter_total_trade_records"] == 0
    assert summary["final_common_eligible_points"] == 68113 and summary["final_resolved_metric_points"] == 49301
    assert summary["actual_positive_space_counts"] == {"long": 284, "short": 383}
    assert not summary["independent_unseen"]
    for name, h in plan["protected"].items():
        assert digest(WORKSPACE / name) == h, name
    assert len(plan["protected"]) == 1614
    tests = (LOG / "tests.log").read_text()
    assert re.search(r"Ran 8 tests", tests) and tests.rstrip().endswith("OK")
    assert digest(SOURCE / "test22.py") == plan["code"]["test22.py"]
    for path in SOURCE.glob("*.py"):
        compile(path.read_text(), str(path), "exec")
    for path in OUT.rglob("*.json"):
        json.loads(path.read_text(), parse_constant=lambda v: (_ for _ in ()).throw(ValueError(v)))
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
    report = (DOC / "第二十二版多空空间风险与期限错位研究报告.md").read_text()
    for claim in ("49,301", "68,113", "4,723", "6,588", "96.13%", "96.01%", "1,614", "cash", "零成交"):
        assert claim in report, claim
    dump(OUT / "交付核验.json", dict(passed=True, unit_tests=8, model_bundles=18,
        frozen_fit_code_unchanged=True, strategy_replays=80, baseline_trade_records=99, stress_replays=120,
        independently_replayed_stress=24, independent_stress_all_new_policy_cash=True,
        diagnostic_points=49301, diagnostic_side_checks=242, fixed_fill_cost_rows=80,
        protected_files=len(plan["protected"]), local_links=len(targets), charts=2,
        report_facts_checked=True, independent_unseen=False,
        postfit_scripts=["audit22.py", "study22.py", "diagnose22.py", "report22.py", "finalize22.py"]))
    paths = [p for folder in (SOURCE, DOC, OUT, LOG) for p in folder.rglob("*")
        if p.is_file() and p.name != "本轮最终清单.json" and "__pycache__" not in p.parts]
    manifest = {str(p.relative_to(WORKSPACE)): digest(p) for p in sorted(paths)}
    dump(OUT / "本轮最终清单.json", manifest)
    for name, h in manifest.items():
        assert digest(WORKSPACE / name) == h
    assert all(p.exists() for p in targets)
    print(dict(passed=True, archived_files=len(manifest), protected_files=len(plan["protected"]), local_links=len(targets)), flush=True)


if __name__ == "__main__":
    main()
