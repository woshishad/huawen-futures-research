"""Verify delivery artifacts and preserve earlier frozen versions."""

from common18 import *
from prepare18 import freeze_plan
import subprocess
import re
from PIL import Image


def main():
    plan = freeze_plan()
    audit = read(OUT / "audit.json")
    assert audit["passed"] and audit["model_bundles"] == 12
    for name, expected in read(OUT / "prepared.json")["files"].items():
        assert digest(OUT / name) == expected, name
    run = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "research_v18", "-p", "test*.py", "-v"],
                         cwd=ROOT, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"), capture_output=True, text=True)
    output = run.stdout+run.stderr
    (LOG / "tests.log").write_text(output, encoding="utf-8")
    assert run.returncode == 0, output
    tests = int(re.search(r"Ran (\d+) tests?", output).group(1))
    dump(OUT / "单元测试结果.json", dict(passed=True, tests=tests, output=output))
    early = pd.read_csv(OUT / f"预测指标_{DATES[3]}.csv")
    best = early[early.model.isin(MODELS)].sort_values(["payoff_lift", "model", "policy"], ascending=[False, True, True]).iloc[0]
    selected = read(OUT / "frozen_selection.json")
    assert selected["model"] == best.model and selected["policy"] == best.policy
    np.testing.assert_allclose(selected["early_payoff_lift"], best.payoff_lift, atol=1e-12)
    assert read(OUT / "complete.json")["selection_hash"] == digest(OUT / "frozen_selection.json")
    final = pd.read_csv(OUT / "预测指标_final.csv")
    assert final.samples.eq(68113).all()
    v16 = pd.read_csv(BASE / "预测指标.csv")
    for old, new in (("cat_s8", "cat"), ("gru_60s", "gru")):
        a = v16[(v16.model == old) & (v16.phase == "final")].iloc[0]
        b = final[(final.model == new) & (final.policy == "take2")].iloc[0]
        for field in ("event_ap", "payoff_ap", "payoff_base", "positive_predictions"):
            np.testing.assert_allclose(a[field], b[field], atol=1e-12)
    pairs = pd.read_csv(OUT / "规则增量配对.csv")
    for r in pairs[pairs.phase.eq("final")].itertuples():
        a = final[(final.model == "stack_base") & (final.policy == r.policy)].iloc[0]
        b = final[(final.model == "stack_rules") & (final.policy == r.policy)].iloc[0]
        np.testing.assert_allclose(r.event_ap_relative, b.event_ap/a.event_ap-1, atol=1e-12)
    protected = 0
    for name, expected in plan["protected"].items():
        assert digest(WORKSPACE / name) == expected
        for path, h in read(WORKSPACE / name).items():
            assert digest(WORKSPACE / path) == h, path
            protected += 1
    docs = list(SOURCE.glob("*.md")) + list(DOC.glob("*.md")) + list(OUT.glob("*.md"))
    docs += [WORKSPACE / p for p in ("README.md", "01_研究总览/当前研究结论.md", "01_研究总览/实验路线与版本关系.md",
                                    "02_研究文档/README.md", "04_实验结果/README.md", "05_代码/README.md", "06_运行日志/README.md")]
    targets = []
    pending = {OUT / "交付核验.json", OUT / "本轮最终清单.json"}
    for doc in docs:
        for target in re.findall(r"\]\(([^)]+)\)", doc.read_text(encoding="utf-8")):
            if not target.startswith(("http://", "https://", "#")):
                path = (doc.parent / target.split("#")[0]).resolve()
                assert path.exists() or path in pending, (str(doc), str(path))
                targets.append(path)
    images = list(OUT.glob("*.png"))
    assert len(images) == 2
    for path in images:
        with Image.open(path) as image:
            assert min(image.size) > 500 and np.asarray(image.convert("RGB")).std() > 10
    summary = read(OUT / "summary.json")
    assert summary["model_bundles"] == 12 and summary["head_fits"] == 72
    assert summary["production_policy"] == "cash" and not summary["independent_unseen"]
    dump(OUT / "交付核验.json", dict(passed=True, tests=tests, model_bundles=12, target_heads=72,
         archived_baselines_reproduced=2, independent_audit_passed=True, protected_v16_v17_files=protected,
         local_links=len(targets), charts=2, independent_unseen=False))
    files = [p for folder in (SOURCE, OUT, DOC, LOG) for p in folder.rglob("*")
             if p.is_file() and p.name != "本轮最终清单.json" and "__pycache__" not in p.parts]
    manifest = {str(p.relative_to(WORKSPACE)): digest(p) for p in sorted(files)}
    dump(OUT / "本轮最终清单.json", manifest)
    assert all(p.exists() for p in targets)
    for path, h in manifest.items():
        assert digest(WORKSPACE / path) == h, path
    print(dict(passed=True, files=len(manifest), tests=tests, local_links=len(targets), protected_files=protected), flush=True)


if __name__ == "__main__":
    main()
