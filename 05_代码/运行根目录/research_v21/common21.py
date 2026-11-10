"""Causal eight-second direction and amplitude forecasts for existing entries."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research_v20"))
from common20 import (WORKSPACE, BASE, DATES, META, SIDES, FEES, EX, TICK, TICK_VALUE,
                      OLD, np, pd, joblib, read, dump, digest, csv, eligible, statistics, book_arrays)
from execution20 import simulate, outcomes
from common16 import context, FEATURES, day_weights

SOURCE = Path(__file__).parent
PREVIOUS = WORKSPACE / "04_实验结果/v20_短标签长持仓"
OUT = WORKSPACE / "04_实验结果/v21_方向波动联合过滤"
DOC = WORKSPACE / "02_研究文档/v21"
LOG = WORKSPACE / "06_运行日志/v21"
ENTRIES = ["cat_positive", "stack_rules_positive", "gru_rank99", "D_ev_rank99"]
VARIANTS = ["base", "direction", "past_amplitude", "predicted_amplitude"]
POLICIES = {f"hold{h}": dict(horizon=h, take=2., stop=10., arm=None, back=None) for h in (8, 60)}
FOLDS = {DATES[2]: (DATES[:2], [DATES[2]]), DATES[3]: (DATES[:3], [DATES[3]]), "final": (DATES[:4], DATES[4:])}
SEED = 20260918
PARAMS = dict(iterations=250, depth=4, learning_rate=.04, l2_leaf_reg=30., border_count=32,
              rsm=.5, thread_count=5, random_seed=SEED, verbose=False, allow_writing_files=False)


def cost_ticks(frame):
    fees = np.array([sum(FEES.round_trip(day, day))/TICK_VALUE for day in frame.trade_date])
    return frame.spread.to_numpy(float)+2*EX.slip_ticks+fees


def feature_matrix(builder, labels, rows):
    # Future targets are deliberately excluded; these columns are computed from <=t.
    return np.column_stack([np.asarray(builder.values[rows]),
                            labels.past_range8.iloc[rows].to_numpy(np.float32),
                            labels.past_rv8.iloc[rows].to_numpy(np.float32)]).astype(np.float32)


def apply_filter(scores, forecast, variant):
    result = scores[META+["pred_long", "pred_short"]].copy().reset_index(drop=True)
    forecast = forecast.set_index("ts_ns").loc[result.ts_ns].reset_index()
    preferred_long = result.pred_long.to_numpy() >= result.pred_short.to_numpy()
    for side, col in (("long", "p_up"), ("short", "p_down")):
        allowed = np.ones(len(result), bool)
        if variant != "base":
            allowed &= forecast[col].to_numpy() > .5
            allowed &= preferred_long if side == "long" else ~preferred_long
        if variant in ("past_amplitude", "predicted_amplitude"):
            amplitude = forecast["past_range8" if variant == "past_amplitude" else "predicted_range8"].to_numpy()
            allowed &= amplitude >= cost_ticks(result)+1.
        result[f"pred_{side}"] = np.where(allowed, result[f"pred_{side}"], -1.)
    return result
