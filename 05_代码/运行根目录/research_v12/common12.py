"""第十二版公共接口：继承已审计成本与撮合，新实验隔离保存。"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research_v11"))
from common11 import DATES, META, SIDES, TICK, TICK_VALUE, FEES, EX, FOLDS, eligible, read, dump, digest, csv, np, pd, joblib
from execution11 import simulate, outcomes, POLICIES
from policy_v10 import statistics

OUT = ROOT / "output_v12"
SOURCE = ROOT / "output_v11/stage4"
PLAN11 = read(SOURCE / "plan.json")


def load_data():
    """白名单内仅有因果因子；未来列只在标签表中存在。"""
    return pd.read_parquet(ROOT / PLAN11["dataset"])


def load_labels():
    """本轮首先固定上一轮2/10路径退出，避免模型与策略同时变化。"""
    return pd.read_parquet(SOURCE / "labels_take2_stop10.parquet")
