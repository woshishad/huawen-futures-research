"""Verify factual delivery, independent checks and protected historical archives."""

from common23 import *
from run23 import freeze
from PIL import Image
import json
import re


def main():
    plan = freeze()
    audit, pressure, paired = [read(OUT / name) for name in ("audit.json", "压力核验.json", "配对核验.json")]
    assert audit["passed"] and audit["strategy_replays"] == 40 and audit["trades_replayed"] == 256
    assert audit["signal_side_values_checked"] == 996770 and audit["newly_trained_models"] == 0
    assert pressure["passed"] and pressure["scenario_replays"] == 60 and pressure["independent_replays"] == 15
    assert paired["passed"] and paired["independent_side_replays"] == 196
    total = 0
    for phase in PHASES:
        table = pd.read_csv(OUT / f"策略结果_{phase}.csv")
        assert len(table) == 20 and not table.duplicated(["entry", "policy"]).any()
        assert table.unresolved_positions.eq(0).all()
        for r in table.itertuples(index=False):
            trades = pd.read_csv(OUT / "trades" / f"{r.entry}_{r.policy}_{phase}.csv")
            assert len(trades) == r.trades
            np.testing.assert_allclose(trades.net_cny.sum(), r.net_cny, atol=1e-7)
            np.testing.assert_allclose(trades.gross_cny-trades.fee_cny, trades.net_cny, atol=1e-7)
            total += len(trades)
    assert total == 256
    final = pd.read_csv(OUT / "策略结果_final.csv").set_index(["entry", "policy"])
    expected = {"legacy_rules_direction": (3, 560), "direction_only": (12, -8660),
        "direction_vol_q75": (11, -7080), "cat_rank99_direction": (10, -5000), "gru_rank99_direction": (13, -6140)}
    for entry, (n, pnl) in expected.items():
        row = final.loc[(entry, "hold60")]
        assert row.trades == n and row.net_cny == pnl
    new = final.reset_index().query("entry!='legacy_rules_direction'")
    assert len(new) == 16 and new.net_cny.lt(0).all() and new.gross_cny.lt(0).all()
    early = pd.read_csv(OUT / f"策略结果_{DATES[3]}.csv")
    qualified = early[early.entry.ne("legacy_rules_direction") & early.policy.eq("hold60") & early.trades.ge(3)
        & early.net_cny.gt(0) & early.unresolved_positions.eq(0)]
    assert qualified.empty
    selection = read(OUT / "frozen_selection.json")
    assert selection["entry"] is None and not selection["early_pass"] and selection["policy"] == "cash"
    assert selection["production_policy"] == "cash" and not selection["independent_unseen"]
    stress = pd.read_csv(OUT / "执行压力测试.csv")
    assert len(stress) == 60
    for row in stress.itertuples(index=False):
        trades = pd.read_csv(OUT / "stress_trades" / f"{row.entry}_{row.policy}_{row.scenario}.csv")
        assert len(trades) == row.trades
        np.testing.assert_allclose(trades.net_cny.sum(), row.net_cny, atol=1e-7)
    fixed = pd.read_csv(OUT / "固定成交成本冲击.csv")
    assert len(fixed) == 40
    for row in fixed.itertuples(index=False):
        r = final.loc[(row.entry, row.policy)]
        assert row.trades == r.trades
        np.testing.assert_allclose(row.frozen_fill_net, r.net_cny-r.trades*row.extra_cost_per_trade)
    split = pd.read_csv(OUT / "退出与入场变化分解.csv")
    np.testing.assert_allclose(split.actual_net-split.baseline_net, split.exit_change+split.changed_opportunity_and_risk)
    holdings = pd.read_csv(OUT / "实际持仓与退出.csv")
    for row in holdings.itertuples(index=False):
        t = pd.read_csv(OUT / "trades" / f"{row.entry}_{row.policy}_final.csv")
        assert row.trades == len(t) and row.held_gt8 == int(t.holding_seconds.gt(8).sum())
        np.testing.assert_allclose(row.mean_seconds, t.holding_seconds.mean())
        assert row.stop+row.take+row.trailing+row.timeout+row.session_close == len(t)
    econ = pd.read_csv(OUT / "主策略经济诊断.csv").set_index("entry")
    assert econ.loc["direction_only", "held_gt8"] == 10
    assert econ.loc["direction_only", "correct_direction8"] == 8
    assert econ.loc["direction_only", "correct_but_loss60"] == 5
    detail = pd.read_csv(OUT / "主策略逐笔方向与持仓.csv")
    assert len(detail) == 49
    summary = read(OUT / "summary.json")
    assert summary["new_final_combinations"] == 16 and summary["new_profitable_combinations"] == 0
    assert not summary["new_entry_short_cost_recovery_required"] and not summary["eight_second_forced_exit"]
    assert summary["prediction_label_seconds"] == 8 and summary["primary_exit_cap_seconds"] == 60
    assert summary["newly_trained_models"] == 0 and not summary["independent_unseen"]
    for name, h in read(OUT / "prepared.json")["files"].items():
        assert digest(OUT / name) == h
    checkpoints = list((OUT / "checkpoints").glob("*.json"))
    assert len(checkpoints) == 10
    for path in checkpoints:
        r = read(path)
        assert r["plan_hash"] == digest(OUT / "plan.json")
        for name, h in r["files"].items():
            assert digest(OUT / name) == h
    for name, h in plan["protected"].items():
        assert digest(WORKSPACE / name) == h, name
    assert len(plan["protected"]) == 2185
    for path in OUT.rglob("*.json"):
        json.loads(path.read_text(), parse_constant=lambda v: (_ for _ in ()).throw(ValueError(v)))
    tests = (LOG / "tests.log").read_text()
    assert re.search(r"Ran 7 tests", tests) and tests.rstrip().endswith("OK")
    for path in SOURCE.glob("*.py"):
        compile(path.read_text(), str(path), "exec")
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
    report = (DOC / "第二十三版短预测与独立长退出验证报告.md").read_text()
    for claim in ("8,660", "7,080", "68,113", "2,185", "996,770", "196", "cash", "不要求8秒内平仓"):
        assert claim in report, claim
    dump(OUT / "交付核验.json", dict(passed=True, unit_tests=7, frozen_signal_code_unchanged=True,
        strategy_replays=40, baseline_trade_records=256, stress_replays=60, independently_replayed_stress=15,
        paired_side_replays=196, fixed_fill_cost_rows=40, newly_trained_models=0,
        protected_files=len(plan["protected"]), local_links=len(targets), charts=2,
        report_facts_checked=True, independent_unseen=False))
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
