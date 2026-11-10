"""预测效果、相对基准策略与现金选择分开评价，亏损可以优于持有基准。"""

import numpy as np
import pandas as pd

from common import META, HORIZONS, TARGETS, current_eligible, backtest
from benchmarks import relative
from sc_features_v2 import spaced_sample
from sc_backtest_v2 import summarize

THRESHOLDS = (-6., -4., -2., 0., .5, 1., 2.)


def prediction_metrics(scores, data, h, training_mean):
    """同一当前可交易评价集每13秒取点，未来可标记性只影响指标，不影响回测。"""
    labels = [f"target_{h}_{s}" for s in ("long", "short")]
    keep = spaced_sample(data[current_eligible(data) & data[labels].notna().all(axis=1)], seconds=13)
    predicted = scores.set_index("ts_ns").loc[keep.ts_ns, [f"pred_{h}_{s}" for s in ("long", "short")]].to_numpy()
    actual = keep[labels].to_numpy()
    if len(actual) == 0:
        raise ValueError("没有可评价的前推样本。")
    rmse = float(np.sqrt(np.mean((predicted - actual) ** 2)))
    constant = float(np.sqrt(np.mean((actual - training_mean) ** 2)))
    true_move = (actual[:, 0] - actual[:, 1]) / 2
    pred_move = (predicted[:, 0] - predicted[:, 1]) / 2
    cls = lambda x: np.where(x > .5, 1, np.where(x < -.5, -1, 0))
    truth, guess = cls(true_move), cls(pred_move)
    recalls = [float((guess[truth == c] == c).mean()) for c in (-1, 0, 1) if (truth == c).any()]
    ic = float(np.corrcoef(true_move, pred_move)[0, 1]) if min(true_move.std(), pred_move.std()) > 1e-8 else None
    return {"samples": len(actual), "rmse": rmse, "constant_rmse": constant, "rmse_ratio": rmse / max(constant, 1e-8),
            "mae": float(abs(predicted - actual).mean()), "direction_balanced_accuracy": float(np.mean(recalls)), "movement_ic": ic}


def simulate(scores, books, fees, execution, h, threshold):
    """负净收益门槛只作相对持有诊断；不改旧撮合器，记录恢复真实预测值。"""
    narrow = scores[META].copy()
    for side in ("long", "short"):
        narrow[f"pred_{side}"] = scores[f"pred_{h}_{side}"].to_numpy()
    if threshold is None:
        return backtest(narrow, books, fees, h, 0., execution, enabled=False)
    # 同时平移两侧不改变方向，使旧接口的0门槛等价于预设负门槛。
    narrow[["pred_long", "pred_short"]] -= threshold
    trades, audit = backtest(narrow, books, fees, h, 0., execution)
    if len(trades):
        trades["predicted_net_ticks"] += threshold
    return trades, audit


def statistics(trades, audit):
    """未平仓和取消单完整保留，不能把不完整持仓当零收益。"""
    return summarize(trades, {k: v for k, v in audit.items() if k != "open_positions"})


def choose_threshold(grid, active=False):
    """只用16日选门槛；主动交易候选与现金候选分别记录，取消绝对盈利硬条件。"""
    candidates = [r for r in grid if r["unresolved_positions"] == 0 and (not active or r["trades"] > 0)]
    if not candidates:
        return None
    chosen = max(candidates, key=lambda r: (r["utility"], -r["trades"], r["threshold"]))
    if not active and chosen["utility"] <= 0:
        return None
    return chosen["threshold"]


def selection(records):
    """仅依据16/17日冻结预测赢家和主动候选，不用18日或后三日改选。"""
    result = {"used_dates": ["2026-06-16", "2026-06-17"], "forecast": {}, "relative_active": {}, "cash_preferred": {}}
    for h in HORIZONS:
        part = [r for r in records if r["horizon"] == h]
        winner = min(part, key=lambda r: (np.mean([r["metric16"]["rmse_ratio"], r["metric17"]["rmse_ratio"]]), r["id"]))
        result["forecast"][str(h)] = winner["id"]
        candidates = [r for r in part if r["active_threshold"] is not None and r["active17"]["unresolved_positions"] == 0]
        if candidates:
            active = max(candidates, key=lambda r: (r["active17"]["utility"], r["active16"]["utility"], r["id"]))
            result["relative_active"][str(h)] = {"id": active["id"], "threshold": active["active_threshold"]}
            result["cash_preferred"][str(h)] = min(active["active16"]["utility"], active["active17"]["utility"]) <= 0
        else:
            result["relative_active"][str(h)] = None
            result["cash_preferred"][str(h)] = True
    return result


def evaluate_search(predictions, data, books, fees, execution, baselines, training_means):
    """评估所有预先声明的基础及组合模型，不训练，不扩大门槛网格。"""
    rows = []
    for name, folds in predictions.items():
        for h in HORIZONS:
            means = [np.asarray(m)[2 * HORIZONS.index(h):2 * HORIZONS.index(h) + 2] for m in training_means[name]]
            metrics = [prediction_metrics(scores, data[data.trade_date == day], h, mean)
                       for scores, day, mean in zip(folds, ("2026-06-16", "2026-06-17"), means, strict=True)]
            grid = []
            for threshold in THRESHOLDS:
                trades, audit = simulate(folds[0], books, fees, execution, h, threshold)
                stat = statistics(trades, audit)
                grid.append({"threshold": threshold, **stat, **relative(stat, baselines["前推16"])})
            threshold = choose_threshold(grid)
            active = choose_threshold(grid, active=True)
            result = {"id": name, "horizon": h, "metric16": metrics[0], "metric17": metrics[1],
                      "grid16": grid, "threshold": threshold, "active_threshold": active}
            for label, value in (("policy", threshold), ("active", active)):
                for fold, day in enumerate((16, 17)):
                    trades, audit = simulate(folds[fold], books, fees, execution, h, value)
                    stat = statistics(trades, audit)
                    result[f"{label}{day}"] = {**stat, **relative(stat, baselines[f"前推{day}"])}
            rows.append(result)
    return rows, selection(rows)
