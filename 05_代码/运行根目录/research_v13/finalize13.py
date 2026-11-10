"""核验本轮交付并冻结清单，不重新训练模型或改写历史产物。"""

from common13 import *
import subprocess


def main():
    """测试、模型检查点与报告逐项一致后记录可复核哈希。"""
    plan = read(OUT / "plan.json")
    for name, expected in {**plan["code"], **plan["inputs"]}.items():
        assert digest(ROOT / name) == expected, name
    suites = []
    for args, count in ((["research_v13/test13.py"], 8),
                        (["-m", "unittest", "discover", "-s", "research_v12", "-p", "test*.py"], 11),
                        (["research_v11/test11.py"], 6)):
        run = subprocess.run([sys.executable] + args, cwd=ROOT, capture_output=True, text=True, check=True)
        output = run.stdout + run.stderr
        assert f"Ran {count} tests" in output and "OK" in output
        suites.append(dict(command=[sys.executable] + args, passed=count, output=output))
    dump(OUT / "单元测试结果.json", dict(passed=25, suites=suites))
    assert read(OUT / "audit.json")["status"] == "通过"
    checkpoints = list((OUT / "checkpoints").glob("*.json"))
    assert len(checkpoints) == 16
    for path in checkpoints:
        checkpoint = read(path)
        assert checkpoint["plan_hash"] == digest(OUT / "plan.json")
        for name, expected in checkpoint["files"].items():
            assert digest(OUT / name) == expected, name
    strategy = pd.read_csv(OUT / "策略回测.csv")
    assert len(strategy) == 44
    models, rules = strategy[strategy.kind == "model"], strategy[strategy.kind == "rule"]
    assert len(models) == 20 and models.trades.eq(0).all()
    assert len(rules) == 24 and rules.trades.sum() == 88
    assert rules.loc[rules.phase == "final", "trades"].sum() == 41
    frozen = read(OUT / "frozen_selection.json")
    assert not any(c["approved"] for c in frozen["choices"])
    assert frozen["production_policy"] == "cash" and frozen["independent_unseen"] is False
    summary = read(OUT / "summary.json")
    assert summary["final_rule_trades"] == 41 and summary["nominal_features"] == 438
    for name in ("01_规则损益与排序敏感性.png", "02_实际交易局部复盘.png"):
        assert (OUT / name).stat().st_size > 10000
    report = ROOT / summary["report"]
    assert report.stat().st_size > 10000
    result = dict(status="通过", unit_tests=25, model_folds=16, strategy_fold_results=44,
                  diagnostic_trades=88, final_rule_trades=41, independent_unseen=False)
    dump(OUT / "交付核验.json", result)
    paths = [p for p in OUT.rglob("*") if p.is_file() and p.name != "本轮最终清单.json"]
    paths += list((ROOT / "research_v13").glob("*.py")) + [report]
    manifest = {str(p.relative_to(ROOT)): digest(p) for p in sorted(paths)}
    dump(OUT / "本轮最终清单.json", manifest)
    for name, expected in manifest.items():
        assert digest(ROOT / name) == expected, name
    print(result, flush=True)
    print(f"最终清单已核验 {len(manifest)} 项", flush=True)


if __name__ == "__main__":
    main()
