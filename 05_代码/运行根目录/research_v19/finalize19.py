"""Validate reported numbers and links, then freeze the complete delivery."""

from common19 import *
from run19 import freeze
from PIL import Image
import json
import re


def main():
    plan = freeze()
    audit = read(OUT / "audit.json")
    assert audit["passed"] and audit["model_bundles"] == 8
    assert audit["prediction_rows_replayed"] == 398708 and audit["quote_side_checks"] == 2238
    assert audit["strategy_replays"] == 18 and audit["trades_replayed"] == 27
    summary = read(OUT / "summary.json")
    assert summary["model_bundles"] == 8 and summary["trained_heads"] == 36
    assert summary["production_policy"] == "cash" and not summary["independent_unseen"]
    for phase in (DATES[3], "final"):
        strategies = pd.read_csv(OUT / f"策略结果_{phase}.csv").set_index("model")
        assert strategies.loc[COMPARISONS[4:], "trades"].eq(0).all()
        assert strategies.loc[COMPARISONS[4:], "net_cny"].eq(0).all()
        for name in ("cat", "gru", "stack_base", "stack_rules"):
            expected = pd.read_csv(PREVIOUS / f"策略结果_{phase}.csv")
            expected = expected[(expected.model == name) & (expected.policy == "take2")].iloc[0]
            for key in ("trades", "net_cny", "mtm_drawdown"):
                np.testing.assert_allclose(strategies.loc[name, key], expected[key])
    metric = pd.read_csv(OUT / "预测指标_final.csv").set_index("model")
    np.testing.assert_allclose(metric.loc["C_direct", "payoff_lift"], 3.604223031219002)
    np.testing.assert_allclose(metric.loc["C_ev", "max_net"], -.7098351949604047)
    assert metric.samples.eq(68113).all()
    tails = pd.read_csv(OUT / "历史阈值尾部.csv")
    assert tails[tails.phase.eq("final")].mean_net.lt(0).all()
    pairs = pd.read_csv(OUT / "逐日配对.csv")
    rule = pairs[pairs.comparison.eq("D_rule_context")]
    assert (rule.event_ap_second > rule.event_ap_first).sum() == 1
    for name, h in plan["protected"].items():
        assert digest(WORKSPACE / name) == h, name
    for checkpoint in (OUT / "checkpoints").glob("*.json"):
        r = read(checkpoint)
        assert r["plan_hash"] == digest(OUT / "plan.json")
        for name, h in r["files"].items():
            assert digest(OUT / name) == h
    for path in OUT.rglob("*.json"):
        json.loads(path.read_text(), parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    images = list(OUT.glob("*.png"))
    assert len(images) == 2
    for path in images:
        with Image.open(path) as picture:
            assert min(picture.size) > 500 and np.asarray(picture.convert("RGB")).std() > 10
    docs = list(SOURCE.glob("*.md"))+list(DOC.glob("*.md"))+list(OUT.glob("*.md"))+list(LOG.glob("*.md"))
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
    test_record = LOG / "单元测试记录.md"
    assert test_record.read_text().count("|ok|") == 5
    assert digest(SOURCE / "test19.py") == plan["code"]["test19.py"]
    dump(OUT / "交付核验.json", dict(passed=True, model_bundles=8, unit_tests=5,
         tests_record=str(test_record.relative_to(WORKSPACE)), original_training_code_unchanged=True,
         prediction_rows_replayed=audit["prediction_rows_replayed"], quote_side_checks=audit["quote_side_checks"],
         strategy_replays=18, protected_files=len(plan["protected"]), local_links=len(targets),
         charts=2, report_facts_checked=True, independent_unseen=False))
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
