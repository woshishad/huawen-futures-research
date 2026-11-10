"""Side-specific 8s net excursion forecasts with frozen entry and exit baselines."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research_v21"))
from common21 import (WORKSPACE, DATES, META, SIDES, FEES, EX, TICK, TICK_VALUE, OLD,
    np, pd, joblib, read, dump, digest, csv, eligible, statistics, book_arrays,
    context, FEATURES, day_weights, feature_matrix, FOLDS, PARAMS, POLICIES,
    OUT as PRIOR21, PREVIOUS as PRIOR20, cost_ticks)
from execution20 import simulate
from run21 import forecasts as forecasts21

SOURCE = Path(__file__).parent
OUT = WORKSPACE / "04_实验结果/v22_多空空间风险过滤"
DOC = WORKSPACE / "02_研究文档/v22"
LOG = WORKSPACE / "06_运行日志/v22"
ENTRIES = ["cat_positive", "stack_rules_positive", "gru_rank99", "D_ev_rank99"]
VARIANTS = ["direction", "predicted_amplitude", "mean_space", "upper_space", "upper_risk"]
TASKS = {f"{head}_{side}": dict(side=side, target=f"{target}_{side}", loss=loss, quantile=q)
         for side in SIDES for head, target, loss, q in (
             ("mfe_mean", "mfe_net", "RMSE", None),
             ("mfe_q80", "mfe_net", "Quantile:alpha=0.8", .8),
             ("mae_q80", "mae_net", "Quantile:alpha=0.8", .8))}


def apply_filter(scores, forecast, variant):
    assert variant in VARIANTS
    result = scores[META+["pred_long", "pred_short"]].copy().reset_index(drop=True)
    f = forecast.set_index("ts_ns").loc[result.ts_ns]
    original_long = result.pred_long.to_numpy() >= result.pred_short.to_numpy()
    for side, col, chosen in (("long", "p_up", original_long), ("short", "p_down", ~original_long)):
        allowed = chosen & (f[col].to_numpy() > .5)
        if variant == "predicted_amplitude":
            allowed &= f.predicted_range8.to_numpy() >= cost_ticks(result)+1
        if variant == "mean_space":
            allowed &= f[f"mfe_mean_{side}"].to_numpy() > 0
        if variant in ("upper_space", "upper_risk"):
            allowed &= f[f"mfe_q80_{side}"].to_numpy() >= 1
        if variant == "upper_risk":
            allowed &= f[f"mae_q80_{side}"].to_numpy() <= 10
        result[f"pred_{side}"] = np.where(allowed, result[f"pred_{side}"], -1.)
    return result


def forecasts(phase):
    f = forecasts21(phase)
    for task in TASKS:
        values = pd.read_parquet(OUT / "predictions" / f"{task}_{phase}.parquet")
        np.testing.assert_array_equal(values.ts_ns, f.ts_ns)
        f[task] = values[task].to_numpy()
    return f
