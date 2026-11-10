"""Eight-second models, independently specified longer execution policies."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research_v19"))
from common19 import (WORKSPACE, BASE, DATES, META, SIDES, FEES, EX, TICK,
                      TICK_VALUE, OLD, np, pd, joblib, read, dump, digest, csv,
                      eligible, statistics, load_frame)
from run19 import predictions as predictions19
from model19 import infer as infer19
from market import book_arrays

SOURCE = Path(__file__).parent
PREVIOUS = WORKSPACE / "04_实验结果/v19_稳定融合验证"
OUT = WORKSPACE / "04_实验结果/v20_短标签长持仓"
DOC = WORKSPACE / "02_研究文档/v20"
LOG = WORKSPACE / "06_运行日志/v20"
MODELS = ["cat", "gru", "stack_base", "stack_rules", "C_direct", "D_ev"]
RANK_MODELS = ["cat", "gru", "C_direct", "D_ev"]
POLICIES = {f"hold{h}": dict(horizon=h, take=2., stop=10., arm=None, back=None)
            for h in (8, 15, 30, 60, 120)}
POLICIES["trail60"] = dict(horizon=60, take=None, stop=10., arm=4., back=3.)
ENTRIES = {f"{name}_{gate}": dict(model=name, gate=gate)
           for gate, names in (("positive", MODELS), ("rank99", RANK_MODELS)) for name in names}


def reference_scores(name, phase, frame):
    if name in ("cat", "gru"):
        day = DATES[2] if phase == DATES[3] else DATES[3]
        base = "cat_s8" if name == "cat" else "gru_60s"
        return pd.read_parquet(BASE / "adjusted" / f"{base}_{day}.parquet")
    stem = "C_stable" if name == "C_direct" else "D_rules"
    bundle = joblib.load(PREVIOUS / "models" / f"{stem}_{phase}.joblib")
    result = infer19(bundle, frame.iloc[bundle["calibration_rows"]])
    if name == "C_direct":
        for side in SIDES:
            result[f"pred_{side}"] = result[f"direct_{side}"]
    return result


def rank_signals(scores, reference, field):
    reference = reference[eligible(reference)].copy()
    reference["second"] = reference.ts_ns // 1_000_000_000
    reference = reference.drop_duplicates(["session_id", "second"])
    assert len(reference) and int(reference.ts_ns.max()) < int(scores.ts_ns.min())
    result = scores[META].copy().reset_index(drop=True)
    details = {}
    for side in SIDES:
        history = np.sort(reference[f"{field}_{side}"].to_numpy(float))
        values = scores[f"{field}_{side}"].to_numpy(float)
        # A historical mid-rank avoids giving an entire tied maximum a 100% rank.
        rank = (np.searchsorted(history, values, "left")+np.searchsorted(history, values, "right"))/(2*len(history))
        result[f"pred_{side}"] = rank-.99
        result[f"source_{side}"] = values
        details[side] = dict(q99=float(np.quantile(history, .99)), samples=len(history),
                             minimum=float(history.min()), maximum=float(history.max()))
    return result, dict(last_reference_ns=int(reference.ts_ns.max()), next_ns=int(scores.ts_ns.min()),
                        reference_dates=sorted(reference.trade_date.unique()), field=field, sides=details)
