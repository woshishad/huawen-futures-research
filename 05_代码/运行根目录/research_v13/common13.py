"""图像启发的因果因子和事件模型实验；旧模型及冻结产物只读。"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research_v12"))
from common12 import DATES, META, SIDES, TICK, TICK_VALUE, FEES, EX, FOLDS, eligible, read, dump, digest, csv, np, pd, joblib
from common12 import SOURCE, PLAN11, load_labels, simulate, POLICIES
from common11 import OLD

OUT = ROOT / "output_v13"


def load_data():
    """固定相同248555个决策点，额外因子不得按未来盈亏删行。"""
    return pd.read_parquet(OUT / "data.parquet")


def reference(suffix, raw=False):
    """旧Cat分解模型作为同目标、同时间点的基线。"""
    folder = "predictions" if raw else "adjusted"
    return pd.read_parquet(SOURCE / folder / f"cat_dense_extra12_{suffix}.parquet")
