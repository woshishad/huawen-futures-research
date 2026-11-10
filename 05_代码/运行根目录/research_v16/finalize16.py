"""Run focused existing tests, verify report links and freeze v16 deliverables."""

from common16 import *
import subprocess
import re
import time


def main():
    audit = read(OUT / "audit.json")
    assert audit["status"] == "通过"
    tests = []
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    for source in ("research_v16/test16.py", "research_v15/test15.py", "research_v11/test11.py"):
        result = subprocess.run([sys.executable, source, "-v"], cwd=ROOT, env=env, text=True, capture_output=True)
        output = result.stdout + result.stderr
        (LOG / f"{Path(source).parent.name}_tests.log").write_text(output, encoding="utf-8")
        tests.append(dict(source=source, exit_code=result.returncode, output=output))
        assert result.returncode == 0, output
    dump(OUT / "单元测试结果.json", dict(passed=True, tests=tests, count=25))
    report = DOC / "第十六版密集采样与完整因子GRU实验报告.md"
    documents = [report, WORKSPACE / "README.md", WORKSPACE / "01_研究总览/当前研究结论.md",
                 WORKSPACE / "01_研究总览/实验路线与版本关系.md", WORKSPACE / "02_研究文档/README.md",
                 WORKSPACE / "04_实验结果/README.md", WORKSPACE / "05_代码/README.md", WORKSPACE / "06_运行日志/README.md"]
    checked = 0
    for path in documents:
        for target in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
            if not target.startswith(("https://", "http://", "#")):
                assert (path.parent / target.split("#")[0]).exists(), (str(path), target)
                checked += 1
    final = read(OUT / "summary.json")
    assert final["model_folds"] == 12
    assert len(list((OUT / "models").glob("*.joblib"))) == 12
    assert not final["extension_allowed"]
    dump(OUT / "交付核验.json", dict(passed=True, tests=25, local_links=checked, model_folds=12,
          audit_passed=True, independent_unseen=False, optional_extensions_trained=False,
          note="原始训练终端未保存，逐轮损失和逐折资源记录来自检查点；初次审计CSV浮点比较已改逐项容差复核"))
    files = list(SOURCE.glob("*.py")) + list(SOURCE.glob("*.md")) + list(DOC.glob("*.md")) + [p for p in LOG.rglob("*") if p.is_file()]
    files += [p for p in OUT.rglob("*") if p.is_file() and p.name != "本轮最终清单.json"]
    manifest = {str(p.relative_to(WORKSPACE)): digest(p) for p in sorted(files)}
    dump(OUT / "本轮最终清单.json", manifest)
    for name, expected in manifest.items():
        assert digest(WORKSPACE / name) == expected
    print(dict(archive_files=len(manifest), tests=25, local_links=checked, status="通过"), flush=True)


if __name__ == "__main__":
    main()
