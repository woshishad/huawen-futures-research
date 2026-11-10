"""Stable-score fusion experiments; previous versions are read-only inputs."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research_v18"))
from common18 import (WORKSPACE, BASE, DATES, META, SIDES, FEES, EX, TICK,
                      TICK_VALUE, OLD, np, pd, joblib, read, dump, digest, csv,
                      eligible, simulate, statistics)
from model18 import rows_for, weights

SOURCE = Path(__file__).parent
PREVIOUS = WORKSPACE / "04_实验结果/v18_规则模型融合"
OUT = WORKSPACE / "04_实验结果/v19_稳定融合验证"
DOC = WORKSPACE / "02_研究文档/v19"
LOG = WORKSPACE / "06_运行日志/v19"
SEED = 20260918
POLICY = dict(take=2., stop=10.)
RULES = ["v9_momentum_1s_mean_120", "day_vwap_offset", "v13_trend_cost_180",
         "momentum_1s", "ofi1_1s", "weighted_imbalance", "oi_flow_3s"]
CONFIGS = {
    "A_adjusted": dict(raw=False, rules=False, consistent=False),
    "B_raw": dict(raw=True, rules=False, consistent=False),
    "C_stable": dict(raw=True, rules=False, consistent=True),
    "D_rules": dict(raw=True, rules=True, consistent=True),
}
COMPARISONS = ["cat", "gru", "stack_base", "stack_rules", "A_adjusted",
               "B_raw", "C_direct", "C_ev", "D_ev"]


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1-1e-6)
    return np.log(p/(1-p))


def load_frame():
    frame = pd.read_parquet(PREVIOUS / "模型输入.parquet")
    for short, base in (("cat", "cat_s8"), ("gru", "gru_60s")):
        raw = pd.concat([pd.read_parquet(BASE / "predictions" / f"{base}_{phase}.parquet")
                         for phase in (*DATES[2:4], "final")], ignore_index=True)
        raw = raw.set_index("ts_ns").loc[frame.ts_ns]
        for field in ("p_fill", "p_long", "p_short"):
            frame[f"raw_{short}_{field}"] = raw[field].to_numpy()
    return frame


def load_labels():
    return pd.read_parquet(PREVIOUS / "labels_take2.parquet")


def design(frame, config):
    prefix = "raw_" if config["raw"] else ""
    result = pd.DataFrame(index=frame.index)
    for base in ("cat", "gru"):
        for side in SIDES:
            result[f"{base}_{side}"] = logit(frame[f"{prefix}{base}_p_{side}"])
    result["fill"] = logit(frame[f"{prefix}cat_p_fill"])
    result["spread"] = frame.spread.to_numpy()
    if config["rules"]:
        result[RULES] = frame[RULES]
    assert np.isfinite(result.to_numpy()).all()
    return result


def episode_count(frame, mask):
    points = frame.loc[np.asarray(mask, bool), ["session_id", "ts_ns"]]
    return int(((points.session_id != points.session_id.shift()) |
                (points.ts_ns.diff() > 8_000_000_000)).sum()) if len(points) else 0


def temporal_split(frame, labels, rows):
    boundary = int(frame.ts_ns.iloc[rows[int(len(rows)*.7)]])
    completed = labels[["exit_long", "exit_short", "occupied_ns"]].max(axis=1).fillna(0)
    fit = rows[(frame.ts_ns.iloc[rows].to_numpy()+10_000_000_000 < boundary) &
               (completed.iloc[rows].to_numpy() < boundary)]
    calibration = rows[frame.ts_ns.iloc[rows].to_numpy() >= boundary]
    assert len(fit) and len(calibration) and not np.intersect1d(fit, calibration).size
    return fit, calibration, boundary
