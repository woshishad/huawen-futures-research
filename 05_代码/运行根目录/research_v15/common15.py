"""完整因子历史实验；旧版只读，沿用因果白名单和已核验费用标签。"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research_v14"))
from common14 import DATES, META, SIDES, TICK, TICK_VALUE, FEES, EX, FOLDS, eligible, read, dump, digest, csv, np, pd, joblib
from common14 import load_labels, current_features, reference
from common13 import simulate

OUT = ROOT / "output_v15"
FEATURES = current_features()
CAPACITY = {0: 1, 60: 128, 120: 256}
CHANNELS = FEATURES + ["age_seconds", "gap_seconds", "present"]


def load_data():
    """元数据不携带未来标签，宽因子另从只读映射加载。"""
    return pd.read_parquet(OUT / "metadata.parquet")
