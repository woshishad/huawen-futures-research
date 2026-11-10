"""完整历史快照树模型实验，沿用已核验的标签、费用和撮合。"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research_v13"))
from common13 import DATES, META, SIDES, TICK, TICK_VALUE, FEES, EX, eligible, read, dump, digest, csv, np, pd, joblib
from common13 import PLAN11, load_labels, simulate, reference

OUT = ROOT / "output_v14"
FOLDS = [(DATES[:2], [DATES[2]], DATES[2]),
         (DATES[:3], [DATES[3]], DATES[3]),
         (DATES[:4], DATES[4:], "final")]


def load_data():
    """旧438因子仅作为当前时点的共同上下文，历史逐条输入另行构建。"""
    return pd.read_parquet(ROOT / "output_v13/data.parquet")


def current_features():
    """沿用既有白名单，不从标签表推断输入字段。"""
    return PLAN11["features"] + read(ROOT / "output_v13/prepared.json")["new_features"]
