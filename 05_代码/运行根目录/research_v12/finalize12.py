"""交付前执行测试、核实冻结结果并记录文件哈希，不启动训练。"""

from common12 import *
import subprocess


def main():
    """本轮源码独立冻结；历史产物只读取，不重新生成。"""
    plan = read(OUT/"plan.json")
    for name, expected in {**plan["code"], **plan["inputs"]}.items():
        assert digest(ROOT/name) == expected, name
    checks = []
    for args, expected_count in ((["-m", "unittest", "discover", "-s", "research_v12", "-p", "test*.py"], 11),
                                  (["research_v11/test11.py"], 6)):
        result = subprocess.run([sys.executable]+args, cwd=ROOT, capture_output=True, text=True, check=True)
        output = result.stdout+result.stderr
        assert f"Ran {expected_count} tests" in output and "OK" in output
        checks.append(dict(command=[sys.executable]+args,passed=expected_count,output=output))
    dump(OUT/"单元测试结果.json", dict(passed=17,suites=checks))
    assert read(OUT/"audit.json")["status"] == "通过"
    assert read(OUT/"complete.json")["trained_models"] == 20
    frozen = read(OUT/"frozen_selection.json")
    assert frozen["candidate"] == read(OUT/"complete.json")["candidate"]
    assert frozen["independent_unseen"] is False
    count = 0
    for path in (OUT/"checkpoints").glob("*.json"):
        c = read(path)
        assert c["plan_hash"] == digest(OUT/"plan.json")
        for name, h in c["files"].items():
            assert digest(OUT/name) == h, name
        count += 1
    assert count == 20
    strategy = pd.read_csv(OUT/"策略结果.csv")
    assert len(strategy) == 48
    assert (strategy.trades == 0).all() and (strategy.net_cny == 0).all()
    assert strategy.win_rate.isna().all() and strategy.unresolved_positions.eq(0).all()
    assert not any(c["approved"] for c in frozen["choices"])
    for path in ("01_数据结构与尾部信息.png", "02_排序与交易边际.png"):
        assert (OUT/path).stat().st_size > 10000
    report = ROOT/"第十二版数据结构诊断与改进实验报告.md"
    assert report.stat().st_size > 10000
    result = dict(status="通过",trained_model_folds=count,unit_tests=17,model_calibration_views=10,reference_models=2,
                  strategy_fold_results=len(strategy),actual_trades=0,unresolved_positions=0,independent_unseen=False,
                  model_training_performed=False,report=str(report.relative_to(ROOT)))
    dump(OUT/"交付核验.json", result)
    paths = [p for p in OUT.rglob("*") if p.is_file() and p.name != "本轮最终清单.json"]
    paths += list((ROOT/"research_v12").glob("*.py"))+[report]
    manifest = {str(p.relative_to(ROOT)):digest(p) for p in sorted(paths)}
    dump(OUT/"本轮最终清单.json", manifest)
    for name, expected in read(OUT/"本轮最终清单.json").items():
        assert digest(ROOT/name) == expected, name
    print(result, flush=True)
    print(f"最终清单已核验 {len(manifest)} 项", flush=True)


if __name__ == "__main__":
    main()
