"""保留文件内容的目录归类、完整性核验与可逆迁移；不运行模型。"""

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

import mistune


ROOT = Path(__file__).resolve().parents[2]
RECORD = ROOT / "07_整理记录/20260918"
RUNTIME = Path("05_代码/运行根目录")
DOCS = {
    "00_旧入口": ["README.md"],
    "v01": ["strategy_report.md"],
    "v02": ["数据研究报告.md", "策略改进与审计报告.md"],
    "v03": ["因子扩展与预测改进报告.md"],
    "v04": ["因子组合搜索报告.md", "第四版运行说明.md"],
    "v05": ["第五版运行说明.md", "模型参数与时间窗口报告_full.md", "预测结果与策略报告.md"],
    "v06": ["历史费率修正与第六版准备报告.md", "第六版净收益策略报告.md", "第六版运行说明.md"],
    "v07": ["第七版运行说明.md"],
    "v08": ["第八版研究与审计报告.md"],
    "v09": ["第九版研究与策略报告.md"],
    "v10": ["第十版模型对照与策略报告.md", "八秒盈利机会与预测漏判诊断报告.md"],
    "v11": ["第十一版实验推进记录.md", "第十一版逐步实验与策略改进报告.md"],
    "v12": ["第十二版数据结构诊断与改进实验报告.md"],
    "v13": ["第十三版图像因子与交易信号回测报告.md"],
    "v14": ["第十四版完整历史快照与树模型对照报告.md"],
    "v15": ["第十五版完整438因子历史序列报告.md"],
}


def save(name, value):
    """整理记录单独落盘，不改写原实验清单。"""
    RECORD.mkdir(parents=True, exist_ok=True)
    (RECORD / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read(name):
    return json.loads((RECORD / name).read_text(encoding="utf-8"))


def digest(path):
    """分块计算，避免把数 GB 的矩阵一次装入内存。"""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def local_links(path):
    """用 Markdown 语法树解析链接，兼容转义、引用式链接和图片。"""
    tokens = mistune.create_markdown(renderer="ast")(path.read_text(encoding="utf-8"))
    pending = list(tokens)
    while pending:
        token = pending.pop()
        pending.extend(token.get("children", []))
        if token["type"] not in {"link", "image"}:
            continue
        url = urlsplit(token["attrs"]["url"])
        if not url.scheme and not url.netloc and url.path:
            yield unquote(url.path)


def proposed_moves():
    moves = {"sc(1)": "03_数据/原始行情/sc(1)", "output_daily_charts": "03_数据/逐日图册"}
    moves.update({"output" if i == 1 else f"output_v{i}": f"04_实验结果/v{i:02d}" for i in range(1, 16)})
    moves.update({
        "output_v10_opportunities": "04_实验结果/v10_机会诊断",
        "output_strategy_v1": "04_实验结果/策略v1_费用修正",
        "output_strategy_v1_initial_20260916": "04_实验结果/策略v1_初始历史版",
    })
    for name in ["src", "tests", "strategy_v1", "diagnostics_v10", "benchmark_v6.py", "requirements.txt", "__pycache__"] + [f"research_v{i}" for i in range(6, 16)]:
        moves[name] = str(RUNTIME / name)
    for folder, names in DOCS.items():
        for name in names:
            moves[name] = str(Path("02_研究文档") / folder / name)
    for path in sorted(ROOT.glob("*.log")):
        moves[path.name] = str(Path("06_运行日志") / path.name)
    return moves


def prepare():
    """只生成计划与迁移前逐文件哈希，首次移动前完整执行。"""
    if (RECORD / "迁移计划.json").exists():
        raise RuntimeError("已有计划，拒绝覆盖；请使用 verify 或查看原记录。")
    moves = proposed_moves()
    unknown = {p.name for p in ROOT.iterdir()} - set(moves) - {".vscode", "07_整理记录"}
    if unknown:
        raise RuntimeError(f"存在未归类条目，请先核对：{sorted(unknown)}")
    links = {}
    for old, new in moves.items():
        if not (ROOT / old).exists() or (ROOT / new).exists():
            raise RuntimeError(f"原路径不存在或目标已占用：{old} -> {new}")
        alias = str(RUNTIME / old)
        if alias != new:
            links[alias] = new
    # 原报告不改字节；只为实际出现的旧式相对链接建立旁路。
    for old, new in moves.items():
        if not old.endswith(".md"):
            continue
        for target in local_links(ROOT / old):
            target_path = Path(target)
            first = target_path.parts[0]
            if first not in moves or not (ROOT / target_path).exists():
                raise RuntimeError(f"原报告链接需人工检查：{old}: {target}")
            alias = str(Path(new).parent / first)
            if alias != moves[first]:
                links[alias] = moves[first]
    files = []
    for old, new in moves.items():
        source = ROOT / old
        paths = sorted(source.rglob("*")) if source.is_dir() else [source]
        for path in paths:
            if path.is_symlink():
                raise RuntimeError(f"遇到原始符号链接，请人工核对：{path}")
            if not path.is_file():
                continue
            destination = Path(new) / path.relative_to(source) if source.is_dir() else Path(new)
            files.append(dict(old=str(path.relative_to(ROOT)), new=str(destination), bytes=path.stat().st_size, sha256=digest(path)))
        print(f"迁移前已核验：{old}，累计 {len(files)} 个文件", flush=True)
    save("迁移前文件清单.json", files)
    save("迁移计划.json", dict(moves=moves, links=links, runtime=str(RUNTIME), training_started=False))
    with (RECORD / "旧新路径对照.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["原根目录路径", "整理后路径"])
        writer.writerows(moves.items())
    print(f"计划完成：{len(moves)} 项迁移，{len(files)} 个文件，{sum(f['bytes'] for f in files):,} 字节。", flush=True)


def move():
    """同一文件系统原地重命名；不复制大矩阵，不覆盖已有目标。"""
    plan = read("迁移计划.json")
    for old, new in plan["moves"].items():
        source, target = ROOT / old, ROOT / new
        if not source.exists() or target.exists() or target.is_symlink():
            raise RuntimeError(f"迁移条件已变化：{old} -> {new}")
    for old, new in plan["moves"].items():
        target = ROOT / new
        target.parent.mkdir(parents=True, exist_ok=True)
        (ROOT / old).rename(target)
        print(f"已归类：{old} -> {new}", flush=True)
    for alias, target in plan["links"].items():
        path = ROOT / alias
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(os.path.relpath(ROOT / target, path.parent), target_is_directory=(ROOT / target).is_dir())
    save("迁移执行.json", dict(status="已移动，待核验", moved=len(plan["moves"]), links=len(plan["links"])))


def verify():
    """复核全部原文件及历史冻结清单，不调用训练或报告生成器。"""
    plan, files = read("迁移计划.json"), read("迁移前文件清单.json")
    failures, hashes = [], {}
    for index, item in enumerate(files, 1):
        path = ROOT / item["new"]
        actual = digest(path) if path.is_file() else None
        hashes[item["old"]] = actual
        if actual != item["sha256"] or path.stat().st_size != item["bytes"]:
            failures.append(item["new"])
        if index % 500 == 0:
            print(f"迁移后完整性核验：{index}/{len(files)}", flush=True)
    for alias, target in plan["links"].items():
        path = ROOT / alias
        if not path.is_symlink() or path.resolve() != (ROOT / target).resolve() or not path.exists():
            failures.append(alias)
    manifests = []
    for version in range(11, 16):
        path = ROOT / RUNTIME / f"output_v{version}/本轮最终清单.json"
        mapping = json.loads(path.read_text(encoding="utf-8"))
        mismatches = [name for name, value in mapping.items() if hashes.get(name) != value]
        manifests.append(dict(version=version, entries=len(mapping), mismatches=mismatches))
        failures.extend(f"v{version}冻结清单:{name}" for name in mismatches)
    result = dict(status="通过" if not failures else "需检查", original_files=len(files), original_bytes=sum(f["bytes"] for f in files), moved_entries=len(plan["moves"]), compatibility_links=len(plan["links"]), frozen_manifests=manifests, failures=failures, training_started=False, backtests_rerun=False)
    save("迁移核验.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    if failures:
        raise RuntimeError("完整性核验失败，详见记录。")


def restore():
    """先检查冲突，再逆向搬回；仅移除本工具创建的软链接。"""
    plan = read("迁移计划.json")
    for old, new in plan["moves"].items():
        if (ROOT / old).exists() or (ROOT / old).is_symlink():
            raise RuntimeError(f"旧位置已有文件，拒绝覆盖：{old}。请先另存新文件。")
        if not (ROOT / new).exists():
            raise RuntimeError(f"归档目标缺失：{new}")
    for alias, target in plan["links"].items():
        path = ROOT / alias
        if not path.is_symlink() or path.resolve() != (ROOT / target).resolve():
            raise RuntimeError(f"兼容链接已被更改，停止恢复：{alias}")
    for alias in plan["links"]:
        (ROOT / alias).unlink()
    for old, new in reversed(list(plan["moves"].items())):
        (ROOT / new).rename(ROOT / old)
    save("恢复执行.json", dict(status="已恢复原路径", preserved_new_directories=True))


def check():
    """串行运行现有边界测试并检查导航；不调用训练、回测或报告入口。"""
    save("路径与测试核验.json", dict(status="进行中"))
    failures, checked_links, documents = [], 0, 0
    # 不遍历兼容目录链接，避免同一结果目录反复检查或形成重复计数。
    for base, _, names in os.walk(ROOT, followlinks=False):
        for name in names:
            path = Path(base) / name
            if path.suffix != ".md" or path.is_symlink():
                continue
            documents += 1
            for target in local_links(path):
                checked_links += 1
                if not (path.parent / target).exists():
                    failures.append(f"文档链接失效：{path.relative_to(ROOT)} -> {target}")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    suites = []
    for args, expected in ((["research_v15/test15.py"], 12), (["research_v14/test14.py"], 11),
                           (["research_v13/test13.py"], 8),
                           (["-m", "unittest", "discover", "-s", "research_v12", "-p", "test*.py"], 11),
                           (["research_v11/test11.py"], 6)):
        result = subprocess.run([sys.executable, "-B", *args], cwd=ROOT / RUNTIME, env=env,
                                capture_output=True, text=True, timeout=180)
        output = result.stdout + result.stderr
        passed = result.returncode == 0 and f"Ran {expected} tests" in output and re.search(r"^OK$", output, re.M) is not None
        suites.append(dict(command=[sys.executable, "-B", *args], expected=expected, passed=passed, returncode=result.returncode, output=output))
        if not passed:
            failures.append(f"测试失败：{args}")
        print(f"路径回归：{args}，通过={passed}，预期 {expected} 项", flush=True)
    # 同一解释器沿 v15 到旧版导入链验证真实 ROOT 与数据别名。
    probe = "\n".join([
        "import json, sys", "from pathlib import Path",
        "sys.path.insert(0, str(Path.cwd() / 'research_v15'))",
        "import common15 as c",
        "assert c.ROOT == Path.cwd()",
        "assert len(c.FEATURES) == 438",
        "assert len(list((c.ROOT / 'sc(1)').glob('*.parquet'))) == 7",
        "assert (c.ROOT / 'output_v11/stage4/labels_take2_stop10.parquet').is_file()",
        "assert (c.OUT / 'summary.json').is_file()",
        "print(json.dumps(dict(runtime=str(c.ROOT), result=str(c.OUT.resolve()), factors=len(c.FEATURES)), ensure_ascii=False))",
    ])
    result = subprocess.run([sys.executable, "-B", "-c", probe], cwd=ROOT / RUNTIME, env=env,
                            capture_output=True, text=True, timeout=180)
    if result.returncode:
        failures.append("跨版本导入或运行根路径检查失败")
    save("路径与测试核验.json", dict(status="通过" if not failures else "需检查", documents=documents,
         local_links=checked_links, passed_tests=sum(s["expected"] for s in suites if s["passed"]),
         suites=suites, runtime_probe=dict(returncode=result.returncode, output=result.stdout + result.stderr),
         failures=failures, research_training_started=False, historical_backtests_rerun=False))
    print(f"文档 {documents} 份，本地链接 {checked_links} 项，失败 {len(failures)} 项。", flush=True)
    if failures:
        raise RuntimeError(str(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "move", "verify", "check", "restore"])
    actions = {"prepare": prepare, "move": move, "verify": verify, "check": check, "restore": restore}
    actions[parser.parse_args().action]()
