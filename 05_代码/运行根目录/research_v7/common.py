"""第七版公共入口：使用既有量化环境和冻结数据，不改写旧版实验。"""

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "research_v6"))
from fees import Fees
from market import Execution, DATES, TICK, TICK_VALUE, book_arrays, backtest

OUT = ROOT / "output_v7"
META = ["ts_ns", "trade_date", "session_id", "close_ns", "spread"]
HORIZONS = (5, 8, 10)
TARGETS = [f"target_{h}_{side}" for h in HORIZONS for side in ("long", "short")]


def digest(path):
    """分块计算哈希，避免读取整个大文件副本。"""
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for part in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(part)
    return result.hexdigest()


def read(path):
    """缺失产物应直接报错，不能静默跳过。"""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump(path, obj):
    """用临时文件原子保存检查点，禁止NaN进入JSON。"""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def current_eligible(data, execution=Execution()):
    """仅按当前已知盘口和固定收盘时间确定可考虑开仓的样本。"""
    return (data.spread <= execution.max_spread + 1e-6) & (data.close_ns - data.ts_ns > int(20e9))
