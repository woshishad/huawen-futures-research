"""收益均值与下行分位数决策：只在净期望过零时考虑交易。"""

from sklearn.metrics import average_precision_score
from common_v10 import *


def aligned(scores, data):
    """评价用同一11秒稀疏锚点；实际交易仍遍历完整决策流。"""
    d = data.set_index("ts_ns").loc[scores.ts_ns].reset_index()
    d = spaced_sample(d[eligible(d)], seconds=11)
    return scores.set_index("ts_ns").loc[d.ts_ns].reset_index(), d


def project_mean(mean):
    """两侧同持有期总收益不可能为正，对均值作确定性约束投影。"""
    return mean-np.maximum(mean.sum(axis=1), 0)[:, None]/2


def calibrate(scores, data):
    """只使用更早日期的前推预测，估计均值偏差和分位数残差修正。"""
    s, d = aligned(scores, data)
    mean, q = arrays(s)
    y = target(d)
    assert np.isfinite(y).all()
    bias = (y-mean).mean(axis=0)
    correction = np.stack([np.quantile(y-q[:, :, k], tau, axis=0) for k, tau in enumerate(QUANTILES)], axis=-1)
    adjusted = project_mean(mean+bias)
    latest_exit = int(d.target_8_exit_ns.fillna(0).max())
    return dict(bias=bias.tolist(), correction=correction.tolist(), samples=len(s),
                dates=sorted(d.trade_date.unique()), last_ns=int(d.ts_ns.max()), last_exit_ns=latest_exit,
                tail_threshold=float(np.quantile(adjusted.max(axis=1), .99)))


def calibrated(scores, cal=None):
    """分位数校准是历史经验修正，不声称满足独立样本的置信保证。"""
    mean, q = arrays(scores)
    if cal is not None:
        assert max(cal["last_ns"], cal["last_exit_ns"]) < int(scores.ts_ns.min()), "校准不得访问当前或未来日期"
        mean += np.asarray(cal["bias"])
        q += np.asarray(cal["correction"])[None]
    return project_mean(mean), ordered(q)


def policies():
    """12条固定规则，不使用负净收益门槛强制制造交易。"""
    return [dict(id=f"net{threshold:g}_risk{'off' if floor is None else '10'}_spread{spread}",
                 threshold=threshold, q10_floor=floor, spread=spread)
            for threshold in (0., .5, 1.) for floor in (None, -10.) for spread in (3, 1)]


def signals(scores, policy, cal=None):
    """先按各侧收益与风险判断，再交给已审计固定8秒撮合器。"""
    mean, q = calibrated(scores, cal)
    valid = np.broadcast_to((scores.spread.to_numpy() <= policy["spread"]+1e-6)[:, None], mean.shape).copy()
    if policy["q10_floor"] is not None:
        valid &= q[:, :, 0] > policy["q10_floor"]
    value = np.where(valid, mean, -1e9)
    result = scores[META].copy()
    result["pred_long"], result["pred_short"] = value[:, 0], value[:, 1]
    return result


def simulate(scores, books, fees, policy, cal=None, execution=Execution()):
    """费用已在预测标签中，撮合按真实报价另外核算实际损益，不能从预测重复扣费。"""
    return backtest(signals(scores, policy, cal), books, fees, 8, policy["threshold"], execution)


def statistics(trades, audit):
    """空仓胜率未定义；盯市日亏停开不等于硬性最大损失。"""
    result = summarize(trades, {key: value for key, value in audit.items() if key != "open_positions"})
    result["utility"] = result["net_cny"]-.25*result["mtm_drawdown"]
    if result["trades"] == 0:
        result["win_rate"] = None
    return result


def metrics(scores, data, bundle, cal=None):
    """分开报告均值误差、分位数质量、罕见盈利排序和高分信号标签收益。"""
    s, d = aligned(scores, data)
    mean, q = calibrated(s, cal)
    y = target(d)
    side = mean.argmax(axis=1)
    best = mean.max(axis=1)
    chosen_y = y[np.arange(len(y)), side]
    move, prediction = (y[:, 0]-y[:, 1])/2, (mean[:, 0]-mean[:, 1])/2
    truth_class = np.where(move>.5, 2, np.where(move<-.5, 0, 1))
    guess = np.where(prediction>.5, 2, np.where(prediction<-.5, 0, 1))
    recalls = [(guess[truth_class==c]==c).mean() for c in range(3) if (truth_class==c).any()]
    # 高分门槛由更早日预测确定，不在当前评价日重新选择前1%。
    tail = best > cal["tail_threshold"] if cal else np.zeros(len(best), dtype=bool)
    positive = y > 0
    baseline_q = np.broadcast_to(np.asarray(bundle["training_quantiles"]), q.shape)
    result = dict(samples=len(y), rmse=float(np.sqrt(np.mean((mean-y)**2))), mae=float(np.abs(mean-y).mean()),
                  constant_rmse=float(np.sqrt(np.mean((y-np.asarray(bundle["training_mean"]))**2))),
                  pinball=float(pinball(y, q).mean()), constant_pinball=float(pinball(y, baseline_q).mean()),
                  coverage_q10=float((y<=q[:, :, 0]).mean()), coverage_q50=float((y<=q[:, :, 1]).mean()),
                  coverage_q90=float((y<=q[:, :, 2]).mean()), interval_width=float((q[:, :, 2]-q[:, :, 0]).mean()),
                  profit_base_rate=float(positive.mean()),
                  profit_ap=float(average_precision_score(positive.ravel(), mean.ravel())) if positive.any() else 0.,
                  balanced_accuracy=float(np.mean(recalls)), quantile_crossed=float(s.quantile_crossed.mean()),
                  positive_predictions=int((best>0).sum()), max_predicted_net=float(best.max()),
                  tail_samples=int(tail.sum()), tail_mean_net=float(chosen_y[tail].mean()) if tail.any() else None,
                  tail_profit_rate=float((chosen_y[tail]>0).mean()) if tail.any() else None,
                  filled_samples=int((d.target_8_entry_state=="filled").sum()))
    return result


def select(records):
    """按前期表现冻结A/B/深度各家候选，回归误差与主动盈利门控分开。"""
    def prediction_rank(r):
        ratios = [r[f"metric{day}"]["rmse"]/r[f"metric{day}"]["constant_rmse"] for day in (17, 18)]
        quantile_ratio = np.mean([r[f"metric{day}"]["pinball"]/r[f"metric{day}"]["constant_pinball"] for day in (17, 18)])
        return np.mean(ratios)+.25*np.std(ratios)+.25*quantile_ratio, r["id"]
    families = {family: min([r for r in records if r["family"]==family], key=prediction_rank)["id"]
                for family in ("lgb", "cat", "neural")}
    passed = [r for r in records if r["gate"]]
    active = [r for r in records if r["selected17"]["trades"] > 0]
    candidate = max(active, key=lambda r: (r["stat18"]["utility"], r["selected17"]["utility"], r["id"])) if active else None
    approved = max(passed, key=lambda r: (min(r["selected17"]["utility"], r["stat18"]["utility"]), r["id"])) if passed else None
    return dict(family_predictions=families, overall_prediction=min(records, key=prediction_rank)["id"],
                candidate=candidate["id"] if candidate else None,
                policy=approved["id"] if approved else "cash", independent_unseen=False)
