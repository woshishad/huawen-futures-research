"""Opportunity profiling uses future outcomes only as labels, never as features."""

from pathlib import Path
import sys
import os

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
sys.path.insert(0, str(ROOT / "research_v16"))
from common16 import DATES, META, SIDES, TICK, TICK_VALUE, FEES, EX, FEATURES, OLD, np, pd, joblib, read, dump, digest, csv
from sequence15 import load_builder
from execution11 import simulate
from policy_v10 import statistics

OUT = WORKSPACE / "04_实验结果/v17_盈利机会画像"
DOC = WORKSPACE / "02_研究文档/v17"
LOG = WORKSPACE / "06_运行日志/v17"
SOURCE = Path(__file__).parent
SEED = 20260918
DISCOVERY = DATES[:4]
CHECK = DATES[4:]


def json_records(frame):
    return frame.astype(object).where(frame.notna(), None).to_dict("records")


def load():
    return pd.read_parquet(OUT / "机会画像样本.parquet"), np.load(ROOT / "output_v15/factors.npy", mmap_mode="r")


def describe_factors():
    descriptions = {}
    for name in ("output_v7/因子字典.csv", "output_v8/新增因子字典.csv", "output_v9/新增因子详细说明.csv", "output_v13/图像启发因子字典.csv"):
        d = pd.read_csv(ROOT / name)
        field = "含义" if "含义" in d else "定义"
        descriptions.update(dict(zip(d["因子"], d[field])))
    for name in FEATURES:
        if name.startswith("v11_"):
            descriptions[name] = {
                "pressure_cost_alignment":"历史盘口压力与成本归一方向变动一致性",
                "flow_cost_excess":"历史方向成交代理与成本门槛交互",
                "entry_fragility":"历史价差及间隔反映的入场脆弱性",
                "age_pressure_response":"盘口压力与报价年龄及价格响应交互",
            }.get("_".join(name.split("_")[1:-1]), name)
    return descriptions
