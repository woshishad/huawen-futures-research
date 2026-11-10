"""全因子序列交付前的回归测试、冻结文件一致性与最终清单。"""

from common15 import *
import subprocess


def main():
    """不重训模型，只核对测试、审计和完整输入示例。"""
    plan = read(OUT / "plan.json")
    for name, expected in {**plan["inputs"], **plan["code"]}.items():
        assert digest(ROOT / name) == expected, name
    suites = []
    for args, count in ((["research_v15/test15.py"], 12), (["research_v14/test14.py"], 11),
                        (["research_v13/test13.py"], 8),
                        (["-m", "unittest", "discover", "-s", "research_v12", "-p", "test*.py"], 11),
                        (["research_v11/test11.py"], 6)):
        result = subprocess.run([sys.executable] + args, cwd=ROOT, capture_output=True, text=True, check=True)
        output = result.stdout + result.stderr
        assert f"Ran {count} tests" in output and "OK" in output
        suites.append(dict(command=[sys.executable] + args, passed=count, output=output))
    dump(OUT / "单元测试结果.json", dict(passed=48, suites=suites))
    audit, summary = read(OUT / "audit.json"), read(OUT / "summary.json")
    assert audit["status"] == "通过" and audit["model_folds"] == 27
    assert summary["factor_count"] == 438 and summary["factors_at_every_snapshot"]
    assert summary["selected"] == read(OUT / "frozen_selection.json")["selected"]
    assert summary["independent_unseen"] is False
    checkpoints = list((OUT / "checkpoints").glob("*.json"))
    assert len(checkpoints) == 27
    for path in checkpoints:
        c = read(path)
        assert c["plan_hash"] == digest(OUT / "plan.json")
        assert c["factors_per_step"] == 438
        for name, expected in c["files"].items():
            assert digest(OUT / name) == expected, name
    example = read(OUT / "输入示例.json")
    matrix = np.load(OUT / "真实120秒模型输入.npy").reshape(256, 441)
    frame = pd.read_csv(OUT / "真实120秒全部438因子.csv")
    assert len(frame) == example["snapshots"] == matrix[:, -1].sum()
    np.testing.assert_allclose(matrix[:len(frame), :438], frame[FEATURES].to_numpy(np.float32)[::-1], rtol=1e-6, atol=1e-7)
    assert (matrix[len(frame):] == 0).all()
    mapping = pd.read_csv(OUT / "120秒展开列映射.csv")
    assert len(mapping) == 112896 and mapping.column.is_unique
    assert (mapping.groupby("lag").size() == 441).all()
    report = ROOT / summary["report"]
    assert report.stat().st_size > 10000 and (OUT / "01_全因子时间矩阵.png").stat().st_size > 10000
    result = dict(status="通过", unit_tests=48, trained_model_folds=27, factors_per_snapshot=438,
                  example_shape=[256, 441], sequence_factor_checks=audit["full_factor_values_checked"],
                  independent_unseen=False)
    dump(OUT / "交付核验.json", result)
    paths = [p for p in OUT.rglob("*") if p.is_file() and p.name != "本轮最终清单.json"]
    paths += list((ROOT / "research_v15").glob("*.py")) + [report]
    manifest = {str(p.relative_to(ROOT)): digest(p) for p in sorted(paths)}
    dump(OUT / "本轮最终清单.json", manifest)
    for name, expected in manifest.items():
        assert digest(ROOT / name) == expected, name
    print(result, flush=True)
    print(f"清单核验 {len(manifest)} 项", flush=True)


if __name__ == "__main__":
    main()
