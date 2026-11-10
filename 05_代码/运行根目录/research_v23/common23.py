"""Short forecasts guide entry; cost recovery and exits belong to longer policies."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research_v22"))
from common22 import (WORKSPACE, DATES, META, SIDES, FEES, EX, TICK, TICK_VALUE, OLD,
    np, pd, joblib, read, dump, digest, csv, eligible, statistics, book_arrays, PRIOR21,
    PRIOR20, OUT as PRIOR22, forecasts21)
from execution20 import simulate, resolve

SOURCE = Path(__file__).parent
OUT = WORKSPACE / "04_实验结果/v23_短预测独立长退出"
DOC = WORKSPACE / "02_研究文档/v23"
LOG = WORKSPACE / "06_运行日志/v23"
ENTRIES = ["legacy_rules_direction", "direction_only", "direction_vol_q75", "cat_rank99_direction", "gru_rank99_direction"]
POLICIES = {f"hold{h}": dict(horizon=h, take=2., stop=10., arm=None, back=None) for h in (30, 60, 120)}
POLICIES["trail60"] = dict(horizon=60, take=None, stop=10., arm=4., back=3.)
PHASES = (DATES[3], "final")


def relative_threshold(reference, scores):
    old = reference[eligible(reference)].copy()
    old["second"] = old.ts_ns // 1_000_000_000
    old = old.drop_duplicates(["session_id", "second"])
    assert len(old) and old.ts_ns.max() < scores.ts_ns.min()
    return dict(threshold=float(old.predicted_range8.quantile(.75)), reference_rows=len(old),
        reference_dates=sorted(old.trade_date.unique()), last_reference_ns=int(old.ts_ns.max()),
        first_prediction_ns=int(scores.ts_ns.min()), quantile=.75)


def direction_signal(forecast, source=None, threshold=None):
    f = forecast.reset_index(drop=True)
    result = f[META].copy()
    if source is None:
        result["pred_long"] = f.p_up-.5
        result["pred_short"] = f.p_down-.5
    else:
        s = source.set_index("ts_ns").loc[f.ts_ns]
        chosen_long = s.pred_long.to_numpy() >= s.pred_short.to_numpy()
        for side, prob, chosen in (("long", "p_up", chosen_long), ("short", "p_down", ~chosen_long)):
            result[f"pred_{side}"] = np.where(chosen & f[prob].gt(.5).to_numpy(), s[f"pred_{side}"].to_numpy(), -1.)
    if threshold is not None:
        for side in SIDES:
            result[f"pred_{side}"] = np.where(f.predicted_range8.ge(threshold), result[f"pred_{side}"], -1.)
    return result
