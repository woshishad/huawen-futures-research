"""Check report facts and archive the diagnostic work without touching v18."""

from diagnose import DEST, ROOT, WORKSPACE, np, pd, read, dump, digest
from pathlib import Path
import re


def main():
    report = WORKSPACE / "02_研究文档/改进方案/v18之后的模型与策略改进方案_20260918.md"
    nested = pd.read_csv(DEST / "标签嵌套检查.csv")
    assert nested.actual_profit_without_strict8.eq(nested.nonnested_exits_after8).all()
    later = nested[(nested.policy == "take2") & (nested.date >= "2026-06-22")]
    assert later.actual_profit.sum() == 494 and later.actual_profit_without_strict8.sum() == 135
    support = pd.read_csv(DEST / "信号支持范围.csv")
    r = support[(support.model == "stack_rules") & (support.policy == "take2") &
                (support.side == "short") & (support.scope == "positive_net")].iloc[0]
    assert r.samples == 38 and r.outside_training_range == 38 and r.clipped_positive_count == 33
    terms = pd.read_csv(DEST / "系数与跨日贡献.csv")
    t = terms[(terms.model == "stack_rules") & (terms.policy == "take2") & (terms.side == "short")]
    assert t.loc[t.feature == "cat_p_short", "outside_on_positive"].iloc[0] == 38
    np.testing.assert_allclose(t.loc[t.feature == "cat_pred_short", "mean_positive_term"].iloc[0], 7.613083, atol=1e-6)
    assert len(pd.read_csv(DEST / "重复输入.csv")) == 5
    cap = pd.read_csv(DEST / "窗口最优与实际退出.csv")
    total = cap[cap.best_net_more_than.eq(0)].opportunities.sum()
    larger = cap[cap.best_net_more_than.eq(.2)].opportunities.sum()
    assert total == 678 and total-larger == 373
    info = read(DEST / "summary.json")
    protected = WORKSPACE / info["protected_manifest"]
    assert digest(protected) == info["protected_manifest_hash"]
    for name, expected in read(protected).items():
        assert digest(WORKSPACE / name) == expected, name
    documents = [report, DEST / "README.md"] + [WORKSPACE / p for p in (
        "README.md", "01_研究总览/当前研究结论.md", "02_研究文档/README.md", "04_实验结果/README.md", "05_代码/README.md")]
    links = 0
    for doc in documents:
        for target in re.findall(r"\]\(([^)]+)\)", doc.read_text(encoding="utf-8")):
            if not target.startswith(("http://", "https://", "#")):
                assert (doc.parent / target.split("#")[0]).exists(), (doc, target)
                links += 1
    dump(DEST / "核验.json", dict(passed=True, local_links=links, protected_v18_files=len(read(protected)),
                                 report_facts_checked=True, new_models_trained=0, new_backtests_run=0))
    files = list(Path(__file__).parent.glob("*.py")) + [report] + [p for p in DEST.iterdir() if p.is_file() and p.name != "归档清单.json"]
    manifest = {str(p.relative_to(WORKSPACE)): digest(p) for p in sorted(files)}
    dump(DEST / "归档清单.json", manifest)
    for name, expected in manifest.items():
        assert digest(WORKSPACE / name) == expected
    print(dict(passed=True, files=len(manifest), protected_v18_files=len(read(protected)), local_links=links))


if __name__ == "__main__":
    main()
