"""重新运行回归测试并核对交付清单，训练产物只读。"""

from common14 import *
import subprocess


def main():
    """源码、输入、模型与报告同时固定，后续可按哈希重放。"""
    plan = read(OUT / "plan.json")
    for name, expected in {**plan["code"], **plan["inputs"], **plan["raw_inputs"]}.items():
        assert digest(ROOT / name) == expected, name
    suites = []
    commands = [(["research_v14/test14.py"], 11), (["research_v13/test13.py"], 8),
                (["-m", "unittest", "discover", "-s", "research_v12", "-p", "test*.py"], 11),
                (["research_v11/test11.py"], 6)]
    for args, count in commands:
        result = subprocess.run([sys.executable] + args, cwd=ROOT, capture_output=True, text=True, check=True)
        output = result.stdout + result.stderr
        assert f"Ran {count} tests" in output and "OK" in output
        suites.append(dict(command=[sys.executable] + args, passed=count, output=output))
    dump(OUT / "单元测试结果.json", dict(passed=36, suites=suites))
    audit = read(OUT / "audit.json")
    assert audit["status"] == "通过" and audit["model_folds"] == 27
    checkpoints = list((OUT / "checkpoints").glob("*.json"))
    assert len(checkpoints) == 27
    for path in checkpoints:
        c = read(path)
        assert c["plan_hash"] == digest(OUT / "plan.json")
        for name, expected in c["files"].items():
            assert digest(OUT / name) == expected, name
    summary = read(OUT / "summary.json")
    frozen = read(OUT / "frozen_selection.json")
    assert summary["selected"] == frozen["selected"]
    assert summary["production_policy"] == frozen["production_policy"]
    assert summary["independent_unseen"] is False
    for name in ("01_窗口与树模型对照.png", "02_完整120秒输入示例.png"):
        assert (OUT / name).stat().st_size > 10000
    report = ROOT / summary["report"]
    assert report.stat().st_size > 10000
    tests = sum(c["passed"] for c in suites)
    result = dict(status="通过", unit_tests=tests, model_folds=len(checkpoints),
                  sequence_field_checks=audit["complete_window_field_checks"],
                  strategy_folds_checked=audit["strategy_folds_checked"],
                  actual_trades_checked=audit["actual_trades_checked"], independent_unseen=False)
    dump(OUT / "交付核验.json", result)
    paths = [p for p in OUT.rglob("*") if p.is_file() and p.name != "本轮最终清单.json"]
    paths += list((ROOT / "research_v14").glob("*.py")) + [report]
    manifest = {str(p.relative_to(ROOT)): digest(p) for p in sorted(paths)}
    dump(OUT / "本轮最终清单.json", manifest)
    for name, expected in manifest.items():
        assert digest(ROOT / name) == expected, name
    print(result, flush=True)
    print(f"最终清单已核验 {len(manifest)} 项", flush=True)


if __name__ == "__main__":
    main()
