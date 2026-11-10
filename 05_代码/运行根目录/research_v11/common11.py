"""第十一版顺序实验公共接口：旧版只读，所有新代码和结果隔离保存。"""

import os
# 多任务并行时限制底层线程，避免线程数量相乘。
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["OMP_NUM_THREADS"] = "4"
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research_v10"))
from common_v10 import DATES, META, SIDES, TICK, TICK_VALUE, Fees, Execution, book_arrays, read, dump, digest
from preprocess import fitted_scale, transform, weights
from market import backtest
from policy_v10 import statistics

OUT = ROOT / "output_v11"
OLD = read(ROOT / "output_v10/experiment_plan.json")
FEES = Fees(**OLD["fees"])
EX = Execution(**OLD["execution"])
FOLDS = [(DATES[:i], [DATES[i]], DATES[i]) for i in (1, 2, 3)] + [(DATES[:4], DATES[4:], "final")]


def eligible(d):
    """入场前只能使用当前价差和已知收盘时间。"""
    return (d.spread <= EX.max_spread + 1e-6) & (d.close_ns - d.ts_ns > int(20e9))


def load_base():
    """读取冻结因子和目标；训练函数显式限制白名单，未来列不进入特征。"""
    columns = list(dict.fromkeys(META + ["context_id"] + OLD["pool_features"] +
                                 ["target_8_long", "target_8_short", "target_8_exit_ns", "target_8_entry_state"]))
    d = pd.read_parquet(ROOT / OLD["dataset_path"], columns=columns)
    assert d.ts_ns.is_unique and d.ts_ns.is_monotonic_increasing
    return d


def csv(path, frame):
    """中文表格兼容Excel；精确纳秒同时保存在Parquet中。"""
    frame.to_csv(path, index=False, encoding="utf-8-sig")
