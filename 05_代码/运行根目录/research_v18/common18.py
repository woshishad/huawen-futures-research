"""Frozen base-model stacking with causal state and pressure features."""

from pathlib import Path
import sys
import os

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
sys.path.insert(0, str(ROOT / "research_v16"))
from common16 import (DATES, META, SIDES, FEATURES, FEES, EX, TICK, TICK_VALUE, OLD,
                      np, pd, joblib, read, dump, digest, csv, eligible, load_labels,
                      context, simulate, outcomes, statistics, score_metrics)

SOURCE = Path(__file__).parent
OUT = WORKSPACE / "04_实验结果/v18_规则模型融合"
DOC = WORKSPACE / "02_研究文档/v18"
LOG = WORKSPACE / "06_运行日志/v18"
BASE = WORKSPACE / "04_实验结果/v16"
PROFILE = WORKSPACE / "04_实验结果/v17_盈利机会画像"
SEED = 20260918
POLICIES = {"take2": dict(take=2., stop=10.), "take02": dict(take=.2, stop=10.)}
MODELS = {"stack_base": dict(rules=False, kind="linear"),
          "stack_rules": dict(rules=True, kind="linear"),
          "tree_rules": dict(rules=True, kind="cat")}
BASE_FIELDS = ["p_fill", "p_long", "p_short", "gain_long", "gain_short",
               "loss_long", "loss_short", "pred_long", "pred_short"]
FACTOR_NAMES = ["v9_momentum_1s_mean_120", "day_vwap_offset", "v13_trend_cost_180",
                "v9_imbalance_l1_surprise_30", "v9_imbalance_l1_surprise_60",
                "momentum_1s", "momentum_3s", "ofi1_1s", "ofi1_3s", "micro_offset",
                "imbalance_l1", "weighted_imbalance", "oi_flow_3s", "volume_3s", "realized_vol_10s"]
STATE_FACTORS = FACTOR_NAMES[:3]


def rule_features(factors, thresholds):
    result = factors[FACTOR_NAMES].copy()
    for side in SIDES:
        low = side == "long"
        masks = []
        for i, factor in enumerate(STATE_FACTORS):
            mask = factors[factor] <= thresholds[factor][0] if low else factors[factor] >= thresholds[factor][1]
            result[f"state_{side}_{i}"] = mask.astype(float)
            masks.append(mask.to_numpy())
        state = np.logical_or.reduce(masks)
        sign = 1 if low else -1
        trigger = (sign * factors.momentum_1s >= 0) & (sign * factors.ofi1_1s >= 0)
        result[f"state_{side}"] = state.astype(float)
        result[f"trigger_{side}"] = trigger.astype(float)
        result[f"gate_{side}"] = (state & trigger).astype(float)
    return result


def design(frame, with_rules):
    result = pd.DataFrame(index=frame.index)
    for base in ("cat", "gru"):
        for field in BASE_FIELDS:
            x = frame[f"{base}_{field}"].to_numpy(float)
            if field.startswith("p_"):
                x = np.log(np.clip(x, 1e-6, 1-1e-6) / (1-np.clip(x, 1e-6, 1-1e-6)))
            result[f"{base}_{field}"] = x
    result["spread"] = frame.spread.to_numpy()
    if with_rules:
        for col in frame.columns:
            if col in FACTOR_NAMES or col.startswith(("state_", "trigger_", "gate_")):
                result[col] = frame[col].to_numpy()
        for side in SIDES:
            for base in ("cat", "gru"):
                for field in (f"p_{side}", f"pred_{side}"):
                    result[f"interaction_{base}_{field}"] = result[f"{base}_{field}"] * frame[f"state_{side}"].to_numpy()
    assert np.isfinite(result.to_numpy()).all()
    return result


def load_frame():
    return pd.read_parquet(OUT / "模型输入.parquet")


def labels_for(policy):
    return pd.read_parquet(OUT / f"labels_{policy}.parquet")


def base_scores(frame, name):
    gate = name.endswith("_gate")
    base = name.removesuffix("_gate")
    weights = {"cat": (1., 0.), "gru": (0., 1.), "half": (.5, .5)}[base]
    s = frame[META].copy().reset_index(drop=True)
    for side in SIDES:
        s[f"pred_{side}"] = sum(w * frame[f"{b}_pred_{side}"].to_numpy() for w, b in zip(weights, ("cat", "gru")))
        s[f"event_{side}"] = sum(w * frame[f"{b}_p_fill"].to_numpy() * frame[f"{b}_p_{side}"].to_numpy() for w, b in zip(weights, ("cat", "gru")))
        if gate:
            allowed = frame[f"gate_{side}"].to_numpy(bool)
            s[f"pred_{side}"] = np.where(allowed, s[f"pred_{side}"], -1e6)
            s[f"event_{side}"] = np.where(allowed, s[f"event_{side}"], 0.)
    return s
