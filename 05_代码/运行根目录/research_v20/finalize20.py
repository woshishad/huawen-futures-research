"""Validate the delivered comparisons, evidence and protected archives."""

from common20 import *
from run20 import freeze
from PIL import Image
import re
import json


def main():
    plan = freeze()
    audit, stress_audit = read(OUT / "audit.json"), read(OUT / "压力核验.json")
    assert audit["passed"] and audit["strategy_replays"] == 120 and audit["trades_replayed"] == 469
    assert audit["baseline_h8_side_points"] == 44956 and audit["additional_quote_side_checks"] == 1812
    assert stress_audit["passed"] and stress_audit["scenarios"] == 180 and stress_audit["independent_strategy_replays"] == 21
    table = pd.read_csv(OUT / "策略结果_final.csv").set_index(["entry", "policy"])
    assert len(table) == 60
    expected_cat = {"hold8": -680., "hold15": -480., "hold30": -180., "hold60": 120., "hold120": 120., "trail60": 120.}
    for policy, value in expected_cat.items():
        row = table.loc[("cat_positive", policy)]
        assert row.trades == 1 and row.net_cny == value
    assert table.loc[("stack_rules_positive", "hold60"), "net_cny"] == -4720
    assert table.loc[("stack_rules_positive", "hold60"), "mtm_drawdown"] == 6680
    assert table.loc[("stack_rules_positive", "trail60"), "net_cny"] == -4340
    rank = table.reset_index().query("gate=='rank99'")
    assert len(rank) == 24 and rank.net_cny.lt(0).all()
    assert table.loc[(slice(None), slice(None)), "unresolved_positions"].eq(0).all()
    early = pd.read_csv(OUT / f"策略结果_{DATES[3]}.csv")
    ranked = early[early.trades.ge(3) & early.unresolved_positions.eq(0)].sort_values(["utility", "entry", "policy"], ascending=[False, True, True])
    selected = read(OUT / "frozen_selection.json")
    assert (selected["entry"], selected["policy"]) == (ranked.iloc[0].entry, ranked.iloc[0].policy)
    assert not selected["early_pass"] and selected["early_net"] == -1340.
    assert table.loc[(selected["entry"], selected["policy"]), "net_cny"] == -7040.
    pairs = pd.read_csv(OUT / "同入场与完整策略分解.csv")
    np.testing.assert_allclose(pairs.actual_net-pairs.baseline_net, pairs.exit_change_cny+pairs.remaining_entry_risk_change_cny)
    costs = pd.read_csv(OUT / "固定成交时刻成本冲击.csv")
    one = costs[(costs.entry == "cat_positive") & (costs.policy == "hold60") & (costs.scenario == "extra_tick_each_side")].iloc[0]
    assert one.frozen_fill_net == -80.
    for phase in (DATES[3], "final"):
        phase_table = pd.read_csv(OUT / f"策略结果_{phase}.csv").set_index(["entry", "policy"])
        for entry in ENTRIES:
            for policy in POLICIES:
                trades = pd.read_csv(OUT / "trades" / f"{entry}_{policy}_{phase}.csv")
                row = phase_table.loc[(entry, policy)]
                assert len(trades) == row.trades
                np.testing.assert_allclose(trades.net_cny.sum(), row.net_cny, atol=1e-7)
    stress = pd.read_csv(OUT / "执行压力测试.csv")
    for row in stress.itertuples(index=False):
        trades = pd.read_csv(OUT / "stress_trades" / f"{row.entry}_{row.policy}_{row.scenario}.csv")
        assert len(trades) == row.trades
        np.testing.assert_allclose(trades.net_cny.sum(), row.net_cny, atol=1e-7)
    for checkpoint in (OUT / "checkpoints").glob("*.json"):
        r = read(checkpoint)
        assert r["plan_hash"] == digest(OUT / "plan.json")
        assert digest(OUT / r["file"]) == r["hash"]
    for name, h in read(OUT / "prepared.json")["files"].items():
        assert digest(OUT / name) == h
    for name, h in plan["protected"].items():
        assert digest(WORKSPACE / name) == h, name
    for path in OUT.rglob("*.json"):
        json.loads(path.read_text(), parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    tests = (LOG / "tests.log").read_text()
    assert re.search(r"Ran 8 tests", tests) and tests.rstrip().endswith("OK")
    assert digest(SOURCE / "test20.py") == plan["code"]["test20.py"]
    summary = read(OUT / "summary.json")
    assert summary["positive_combinations"] == 3 and summary["positive_combinations_all_one_entry"]
    assert summary["newly_trained_models"] == 0 and not summary["independent_unseen"]
    images = list(OUT.glob("*.png"))
    assert len(images) == 2
    for path in images:
        with Image.open(path) as picture:
            assert min(picture.size) > 500 and np.asarray(picture.convert("RGB")).std() > 10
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
    dump(OUT / "交付核验.json", dict(passed=True, unit_tests=8, original_execution_code_unchanged_after_freeze=True,
         strategy_replays=120, stress_replays=180, independently_replayed_stress=21,
         protected_files=len(plan["protected"]), local_links=len(targets), charts=2,
         report_facts_checked=True, newly_trained_models=0, independent_unseen=False))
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
