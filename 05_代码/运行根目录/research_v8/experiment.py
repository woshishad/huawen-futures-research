"""第八版：固定研究预算，因果因子扩展及带真实成本的时间前推训练。"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from pathlib import Path
import sys
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from dataclasses import replace
import time

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research_v7"))
from common import DATES, META, Fees, Execution, digest, read, dump, current_eligible, backtest
from preprocess import weights, fitted_scale, transform
from scoring import statistics as base_statistics
from sc_features_v2 import spaced_sample
from audit import trade_checks, label_checks

DEST = ROOT / "output_v8"
HORIZONS = (5, 8, 10)
THRESHOLDS = (0., .5, 1.)


def statistics(trades, audit):
    """统一净收益减四分之一盯市回撤的选型准则；空仓胜率未定义。"""
    result = base_statistics(trades, audit)
    result["utility"] = result["net_cny"] - .25 * result["mtm_drawdown"]
    if result["trades"] == 0:
        result["win_rate"] = None
    return result


def expand(data):
    """42个因子只访问当前和同连续片段内的过去；不读取任何标签。"""
    result, dictionary, values = data.copy(), [], {}

    def add(name, value, definition):
        """同步保存因子值与中文定义。"""
        name = "v8_" + name
        values[name] = np.asarray(value, dtype=float)
        dictionary.append({"因子": name, "定义": definition})

    # 历史交易日内往返费用为2.8跳，滑点共2跳；该项仅是当前可知成本代理。
    cost = data.spread + 4.8
    for sec in (3, 10, 30):
        flow = data[f"signed_flow_{sec}s"]
        volume = data[f"volume_{sec}s"].clip(lower=1)
        momentum = data[f"momentum_{sec}s"]
        vol = data[f"realized_vol_{sec}s"].clip(lower=.1)
        add(f"flow_share_{sec}", flow / volume, f"过去{sec}秒带符号成交量/总成交量")
        add(f"flow_pressure_{sec}", flow / volume * data.imbalance_l1, f"过去{sec}秒成交方向与当前一档压力一致性")
        add(f"move_cost_{sec}", momentum / cost, f"过去{sec}秒价格变化相对当前成本")
        add(f"vol_cost_{sec}", vol / cost, f"过去{sec}秒波动相对当前成本")
        add(f"pressure_vol_{sec}", data.imbalance_l1 * vol / cost, f"当前压力乘过去{sec}秒波动/成本")
        add(f"oi_share_{sec}", data[f"oi_flow_{sec}s"] / volume, f"过去{sec}秒持仓变化相对成交量")
        add(f"flow_move_gap_{sec}", flow / volume - np.tanh(momentum / vol), f"过去{sec}秒成交压力与标准化价格反应差")
        add(f"depth_turnover_{sec}", np.log1p(volume) - data.depth_log, f"过去{sec}秒成交量相对当前五档深度的对数差")
    sources = ["imbalance_l1", "micro_offset", "signed_flow_1s", "momentum_1s", "spread", "oi_flow_1s"]
    for lag in (1, 3, 10):
        indexes = np.full(len(data), -1, dtype=np.int64)
        for _, group in data.groupby("context_id", sort=False):
            rows, ts = group.index.to_numpy(), group.ts_ns.to_numpy(np.int64)
            past = np.searchsorted(ts, ts - int(lag * 1e9), side="right") - 1
            valid = past >= 0
            indexes[rows[valid]] = rows[past[valid]]
        for source in sources:
            delta = data[source].to_numpy() - data[source].to_numpy()[np.maximum(indexes, 0)]
            delta[indexes < 0] = 0
            add(f"delta_{source}_{lag}", delta, f"当前{source}减同片段{lag}秒前最近可用值；历史不足置零")
    assert len(values) == 42 and np.isfinite(np.column_stack(list(values.values()))).all()
    return pd.concat([result, pd.DataFrame(values, index=result.index)], axis=1), dictionary


def configs():
    """8个基础方案，每个期限单独拟合，共24项；组合权重事先固定。"""
    specs = [("ridge_pool", "ridge", "pool"), ("lgb_base", "lgb", "base"), ("lgb_pool", "lgb", "pool"),
             ("lgb_select", "lgb", "select"), ("lgb_deep", "lgb_deep", "select"),
             ("cat_select", "cat", "select"), ("hurdle_select", "hurdle", "select"), ("extra_select", "extra", "select")]
    return [{"id": name, "kind": kind, "features": group, "horizon": h} for h in HORIZONS for name, kind, group in specs]


def select_features(data, features, h, limit=64):
    """仅在训练日稀疏取样，寻找方向与盈利尾部的稳定关联并去冗余。"""
    sample = spaced_sample(data, seconds=13)
    keep = [f for f in features if sample[f].std() > 1e-9]
    per_day = []
    for _, group in sample.groupby("trade_date", sort=True):
        y = group[[f"target_{h}_long", f"target_{h}_short"]].to_numpy()
        objectives = np.c_[(y[:, 0] - y[:, 1]) / 2, (y[:, 0] > 0).astype(float), (y[:, 1] > 0).astype(float)]
        x = group[keep].rank().to_numpy()
        y = pd.DataFrame(objectives).rank().to_numpy()
        x -= x.mean(0)
        y -= y.mean(0)
        denom = np.linalg.norm(x, axis=0)[:, None] * np.linalg.norm(y, axis=0)[None, :]
        per_day.append(np.divide(x.T @ y, denom, out=np.zeros((len(keep), 3)), where=denom > 1e-8))
    corr = np.stack(per_day)
    strength = np.maximum(abs(corr.mean(0)) - .5 * corr.std(0), 0).mean(1)
    ranked = sorted(range(len(keep)), key=lambda j: (-strength[j], keep[j]))
    correlation = sample[keep].corr(method="spearman").fillna(0).to_numpy()
    chosen = []
    for j in ranked:
        if all(abs(correlation[j, k]) < .97 for k in chosen):
            chosen.append(j)
        if len(chosen) >= limit:
            break
    return [keep[j] for j in chosen], {keep[j]: float(strength[j]) for j in range(len(keep))}


def estimator(kind, threads, classifier=False):
    """小规模正则化模型，无随机样本划分和留出日早停。"""
    if kind == "ridge":
        from sklearn.linear_model import Ridge
        return Ridge(alpha=10000.)
    if kind == "cat":
        from catboost import CatBoostRegressor
        return CatBoostRegressor(iterations=240, depth=4, learning_rate=.04, l2_leaf_reg=30,
                                loss_function="MultiRMSE", random_seed=2026, thread_count=threads,
                                verbose=False, allow_writing_files=False)
    if kind == "extra":
        from sklearn.ensemble import ExtraTreesRegressor
        return ExtraTreesRegressor(n_estimators=160, max_depth=10, min_samples_leaf=80, max_features=.7,
                                   random_state=2026, n_jobs=threads)
    from lightgbm import LGBMRegressor, LGBMClassifier
    cls = LGBMClassifier if classifier else LGBMRegressor
    return cls(n_estimators=220, num_leaves=31 if kind == "lgb_deep" else 7,
               max_depth=5 if kind == "lgb_deep" else 3, min_child_samples=150, reg_lambda=40,
               learning_rate=.035, n_jobs=threads, random_state=2026, deterministic=True,
               force_col_wise=True, verbosity=-1)


def fit(config, data, days, plan, threads):
    """训练集严格早于预测日；取消订单保留零标签，不人为提高盈利样本权重。"""
    h = config["horizon"]
    targets = [f"target_{h}_{side}" for side in ("long", "short")]
    d = data[data.trade_date.isin(days) & current_eligible(data) & data[targets].notna().all(axis=1)]
    assert len(d) > 500
    features = plan["base_features"] if config["features"] == "base" else plan["pool_features"]
    ranking = {}
    if config["features"] == "select":
        features, ranking = select_features(d, features, h)
    assert not any(f.startswith(("target_", "future_")) for f in features)
    scaler = fitted_scale(d, features)
    x, y, weight = transform(d, scaler), d[targets].to_numpy(), weights(d)
    kind, models = config["kind"], []
    if kind == "hurdle":
        # 直接估计P(净盈利)、盈利幅度和非盈利幅度，三者合成为期望净收益。
        for j in range(2):
            positive = y[:, j] > 0
            probability = estimator("lgb", threads, True).fit(x, positive.astype(int), sample_weight=weight) if len(np.unique(positive)) > 1 else float(positive[0])
            conditional = []
            for mask in (positive, ~positive):
                value = float(np.average(y[mask, j], weights=weight[mask])) if mask.any() else 0.
                conditional.append(estimator("lgb", threads).fit(x[mask], y[mask, j], sample_weight=weight[mask]) if mask.sum() >= 100 else value)
            models.append((probability, *conditional))
    elif kind in ("cat", "extra", "ridge"):
        models = estimator(kind, threads).fit(x, y, sample_weight=weight)
    else:
        models = [estimator(kind, threads).fit(x, y[:, j], sample_weight=weight) for j in range(2)]
    return {"config": config, "scaler": scaler, "models": models, "ranking": ranking,
            "training_dates": list(days), "training_rows": len(d), "training_last_ns": int(d.ts_ns.max()),
            "training_mean": np.average(y, axis=0, weights=weight)}


def predict(bundle, data):
    """仅读取白名单特征；概率列只诊断，期望净收益已经包含全部费用。"""
    x = transform(data, bundle["scaler"])
    models, kind = bundle["models"], bundle["config"]["kind"]
    result = data[META].copy().reset_index(drop=True)
    if kind == "hurdle":
        values = []
        for side, (classifier, win, loss) in zip(("long", "short"), models, strict=True):
            p = np.full(len(x), classifier) if isinstance(classifier, float) else classifier.predict_proba(x)[:, list(classifier.classes_).index(1)]
            gain = np.full(len(x), win) if isinstance(win, float) else np.maximum(win.predict(x), 0)
            pain = np.full(len(x), loss) if isinstance(loss, float) else np.minimum(loss.predict(x), 0)
            values.append(p * gain + (1-p) * pain)
            result[f"aux_probability_{side}"] = p
        values = np.column_stack(values)
    elif isinstance(models, list):
        values = np.column_stack([m.predict(x) for m in models])
    else:
        values = models.predict(x)
    assert np.isfinite(values).all()
    result[["pred_long", "pred_short"]] = values
    return result


def metric(scores, data, h, mean):
    """相隔13秒评价，报告常量基准、方向和罕见盈利识别，绝不将准确率当胜率。"""
    targets = [f"target_{h}_{side}" for side in ("long", "short")]
    d = spaced_sample(data[current_eligible(data) & data[targets].notna().all(axis=1)], seconds=13)
    p = scores.set_index("ts_ns").loc[d.ts_ns, ["pred_long", "pred_short"]].to_numpy()
    y = d[targets].to_numpy()
    rmse = np.sqrt(np.mean((p-y)**2))
    baseline = np.sqrt(np.mean((y-mean)**2))
    movement, guess = (y[:, 0]-y[:, 1])/2, (p[:, 0]-p[:, 1])/2
    cls = lambda v: np.where(v > .5, 1, np.where(v < -.5, -1, 0))
    a, b = cls(movement), cls(guess)
    from sklearn.metrics import average_precision_score
    return {"samples": len(d), "rmse": float(rmse), "rmse_ratio": float(rmse/baseline),
            "balanced_accuracy": float(np.mean([(a[a == c] == b[a == c]).mean() for c in (-1,0,1) if (a == c).any()])),
            "profit_base_rate": float((y > 0).mean()),
            "profit_average_precision": float(average_precision_score((y > 0).ravel(), p.ravel()))}


def simulate(scores, books, fees, execution, h, threshold=0., max_spread=3):
    """只用当前已知价差过滤；保留实际成交时的3跳价差限制不变。"""
    filtered = scores.copy()
    filtered.loc[filtered.spread > max_spread + 1e-6, ["pred_long", "pred_short"]] = -1e12
    return backtest(filtered, books, fees, h, threshold, execution)


def task(config, plan, phase, threads):
    """一个配置顺序拟合自身前推折，进程之间并行且独立保存产物。"""
    data = pd.read_parquet(DEST / "dataset.parquet")
    identifier = f"{config['id']}_{config['horizon']}"
    splits = [(DATES[:1], [DATES[1]]), (DATES[:2], [DATES[2]])] if phase == "search" else [(DATES[:3], DATES[3:])]
    records = []
    with threadpool_limits(limits=threads):
        for days, validation in splits:
            start = time.monotonic()
            assert max(days) < min(validation)
            bundle = fit(config, data, days, plan, threads)
            suffix = validation[0] if phase == "search" else "final"
            joblib.dump(bundle, DEST / "models" / f"{identifier}_{suffix}.joblib")
            scores = predict(bundle, data[data.trade_date.isin(validation)])
            scores.to_parquet(DEST / "predictions" / f"{identifier}_{suffix}.parquet", index=False)
            records.append({"training_dates": days, "validation_dates": validation, "training_rows": bundle["training_rows"],
                            "training_mean": bundle["training_mean"].tolist(), "features": bundle["scaler"]["features"],
                            "elapsed_seconds": time.monotonic()-start})
            print(f"{phase} {identifier} 完成 {days} → {validation}，因子{len(records[-1]['features'])}，{time.monotonic()-start:.1f}秒", flush=True)
    dump(DEST / "checkpoints" / f"{phase}_{identifier}.json", records)
    return identifier


def prepare():
    """先检查所有标签与因果前缀，再冻结实验设计和数据摘要。"""
    DEST.mkdir(exist_ok=True)
    if (DEST / "experiment_plan.json").exists():
        raise FileExistsError("第八版已有实验，请使用新的输出版本，不能覆盖旧结果。")
    p = read(ROOT / "output_v7/prepared.json")
    original = pd.read_parquet(ROOT / "output_v7/dataset.parquet")
    data, dictionary = expand(original)
    features = [r["因子"] for r in dictionary]
    for _, group in original.groupby("trade_date", sort=False):
        stop = group.index[len(group)//2]
        prefix, _ = expand(original.iloc[:stop+1])
        pd.testing.assert_frame_equal(data.loc[:stop, features], prefix[features])
    books = joblib.load(ROOT / p["books_path"])
    checks = label_checks(data, books, Fees(**p["fees"]), Execution(**p["execution"]))
    data.to_parquet(DEST / "dataset.parquet", index=False)
    pd.DataFrame(dictionary).to_csv(DEST / "新增因子字典.csv", index=False, encoding="utf-8-sig")
    stats = []
    for day, group in data.groupby("trade_date"):
        for h in HORIZONS:
            y = group.loc[current_eligible(group), [f"target_{h}_long", f"target_{h}_short"]].to_numpy()
            stats.append({"交易日": day, "期限秒": h, "决策数": len(group), "重复时间戳": int(group.ts_ns.duplicated().sum()),
                          "平均价差跳数": float(group.spread.mean()), "多空平均净跳数": float(np.nanmean(y)),
                          "任一侧可盈利比例": float((y.max(1) > 0).mean()), "单侧盈利比例": float((y > 0).mean())})
    pd.DataFrame(stats).to_csv(DEST / "数据形态与标签.csv", index=False, encoding="utf-8-sig")
    dump(DEST / "准备审计.json", {"status": "通过", "rows": len(data), "prefix_days": 7, "new_factors": 42,
                                    "pool_factors": 304, "label_checks": checks})
    return {"configs": configs(), "fees": p["fees"], "execution": p["execution"], "books_path": p["books_path"],
            "base_features": p["features"]["扩展262"], "pool_features": p["features"]["扩展262"] + features,
            "thresholds": list(THRESHOLDS), "spread_filters": [1,3], "selection_dates": DATES[1:3],
            "final_dates": DATES[3:], "training_dates_final": DATES[:3], "independent_unseen": False,
            "minimum_trades_per_selection_day": 10, "ensemble": ["lgb_select", "cat_select", "hurdle_select"],
            "input_sha256": {"output_v7/prepared.json": digest(ROOT / "output_v7/prepared.json"),
                             "output_v8/dataset.parquet": digest(DEST / "dataset.parquet")},
            "code_sha256": {str(p.relative_to(ROOT)): digest(p) for p in (ROOT / "research_v8").glob("*.py")}}


def search(plan, data, books, fees, execution):
    """16日选择交易门槛，17日选模型，18日及后三日均不参与选择。"""
    records, frozen = [], {}
    for h in HORIZONS:
        cache, means = {}, {}
        for c in [c for c in plan["configs"] if c["horizon"] == h]:
            name = c["id"]
            folds = read(DEST / "checkpoints" / f"search_{name}_{h}.json")
            means[name] = [np.array(f["training_mean"]) for f in folds]
            cache[name] = [pd.read_parquet(DEST / "predictions" / f"{name}_{h}_{day}.parquet") for day in DATES[1:3]]
        cache["fixed_mean"] = []
        for i in range(2):
            combined = cache[plan["ensemble"][0]][i][META].copy()
            combined[["pred_long", "pred_short"]] = np.mean([cache[m][i][["pred_long", "pred_short"]].to_numpy() for m in plan["ensemble"]], axis=0)
            cache["fixed_mean"].append(combined)
        means["fixed_mean"] = means[plan["ensemble"][0]]
        for name, scores in cache.items():
            metrics = [metric(s, data[data.trade_date == day], h, means[name][i]) for i, (s, day) in enumerate(zip(scores, DATES[1:3], strict=True))]
            grid = []
            for threshold in THRESHOLDS:
                for spread in (1,3):
                    t, a = simulate(scores[0], books, fees, execution, h, threshold, spread)
                    grid.append({"threshold": threshold, "max_spread": spread, **statistics(t,a)})
            # 有交易的候选用于诊断；没有达到最低证据量的候选不会通过交易门控。
            active = [g for g in grid if g["trades"] > 0 and g["unresolved_positions"] == 0]
            chosen = max(active or grid, key=lambda g: (g["utility"], -g["trades"], g["threshold"]))
            t, a = simulate(scores[1], books, fees, execution, h, chosen["threshold"], chosen["max_spread"])
            stat17 = statistics(t,a)
            gate = all(s["trades"] >= 10 and s["net_cny"] > 0 and s["unresolved_positions"] == 0 for s in (chosen, stat17))
            records.append({"id": name, "horizon": h, "metric16": metrics[0], "metric17": metrics[1],
                            "grid16": grid, "selected16": chosen, "stat17": stat17, "gate": gate})
        group = [r for r in records if r["horizon"] == h]
        forecast = min(group, key=lambda r: ((r["metric16"]["rmse_ratio"]+r["metric17"]["rmse_ratio"])/2, r["id"]))
        active = [r for r in group if r["selected16"]["trades"] > 0]
        candidate = max(active, key=lambda r: (r["stat17"]["utility"], r["selected16"]["utility"], r["id"])) if active else forecast
        qualified = [r for r in group if r["gate"]]
        approved = max(qualified, key=lambda r: r["stat17"]["utility"]) if qualified else None
        frozen[str(h)] = {"forecast": forecast["id"], "candidate": candidate["id"],
                          "candidate_threshold": candidate["selected16"]["threshold"], "candidate_spread": candidate["selected16"]["max_spread"],
                          "policy": approved["id"] if approved else "cash",
                          "policy_threshold": approved["selected16"]["threshold"] if approved else None,
                          "policy_spread": approved["selected16"]["max_spread"] if approved else None}
    dump(DEST / "search_evaluation.json", records)
    dump(DEST / "frozen_selection.json", frozen)
    pd.DataFrame([{"模型": r["id"], "周期秒": r["horizon"], "16日RMSE": r["metric16"]["rmse"],
        "17日RMSE": r["metric17"]["rmse"], "17日RMSE相对常量": r["metric17"]["rmse_ratio"],
        "17日平衡准确率": r["metric17"]["balanced_accuracy"], "16日笔数": r["selected16"]["trades"],
        "16日净收益": r["selected16"]["net_cny"], "17日笔数": r["stat17"]["trades"],
        "17日净收益": r["stat17"]["net_cny"], "通过门控": r["gate"]} for r in records]).to_csv(DEST / "前推比较.csv", index=False, encoding="utf-8-sig")
    return frozen


def evaluate_final(plan, frozen, data, books, fees, execution):
    """只评估冻结赢家及候选，保存逐笔记录，检查模型复载与真实成交恒等式。"""
    forecast_rows, trade_rows, checks = [], [], 0
    for h in HORIZONS:
        choice = frozen[str(h)]
        cache, means = {}, {}
        names = {choice["forecast"], choice["candidate"], choice["policy"]} - {"cash"}
        base_names = (names - {"fixed_mean"}) | (set(plan["ensemble"]) if "fixed_mean" in names else set())
        final_data = data[data.trade_date.isin(DATES[3:])]
        for name in sorted(base_names):
            bundle = joblib.load(DEST / "models" / f"{name}_{h}_final.joblib")
            scores = pd.read_parquet(DEST / "predictions" / f"{name}_{h}_final.parquet")
            pd.testing.assert_frame_equal(scores, predict(bundle, final_data), check_exact=False, atol=1e-10, rtol=1e-10)
            cache[name], means[name] = scores, bundle["training_mean"]
        if "fixed_mean" in names:
            scores = cache[plan["ensemble"][0]][META].copy()
            scores[["pred_long", "pred_short"]] = np.mean([cache[m][["pred_long", "pred_short"]].to_numpy() for m in plan["ensemble"]], axis=0)
            cache["fixed_mean"], means["fixed_mean"] = scores, means[plan["ensemble"][0]]
        for stage, days in (("检查18", DATES[3:4]), ("后三日", DATES[4:])):
            for name in names:
                s = cache[name][cache[name].trade_date.isin(days)]
                forecast_rows.append({"模型": name, "周期秒": h, "阶段": stage, "冻结预测赢家": name == choice["forecast"],
                                      **metric(s, data[data.trade_date.isin(days)], h, means[name])})
            for label, name, threshold, spread in (("候选诊断", choice["candidate"], choice["candidate_threshold"], choice["candidate_spread"]),
                                                  ("冻结策略", choice["policy"], choice["policy_threshold"], choice["policy_spread"])):
                if name == "cash":
                    trade_rows.append({"阶段": stage, "周期秒": h, "口径": label, "模型": name, "场景": "默认", "trades": 0,
                                       "net_cny": 0., "fee_cny": 0., "win_rate": None, "mtm_drawdown": 0., "unresolved_positions": 0})
                    continue
                scores = cache[name][cache[name].trade_date.isin(days)]
                for scenario, ex in (("默认", execution), ("500毫秒延迟", replace(execution, latency=.5)), ("每边2跳", replace(execution, slip_ticks=2))):
                    t, a = simulate(scores, books, fees, ex, h, threshold, spread)
                    checks += trade_checks(t, scores, books, fees, h, threshold, ex)
                    t.to_csv(DEST / "trades" / f"{stage}_{h}_{label}_{scenario}.csv", index=False, encoding="utf-8-sig")
                    dump(DEST / "trades" / f"{stage}_{h}_{label}_{scenario}.json", a)
                    trade_rows.append({"阶段": stage, "周期秒": h, "口径": label, "模型": name, "场景": scenario, **statistics(t,a)})
    pd.DataFrame(forecast_rows).to_csv(DEST / "预测结果.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(trade_rows).to_csv(DEST / "策略结果.csv", index=False, encoding="utf-8-sig")
    dump(DEST / "summary.json", {"completed": True, "model_training_performed": True, "independent_unseen": False,
         "base_configs": len(plan["configs"]), "fixed_ensembles": 3, "factor_pool": 304, "frozen": frozen,
         "trade_records_checked": checks, "account_fee_confirmed": fees.account_confirmed})
    print(pd.DataFrame(trade_rows).to_string(index=False), flush=True)


def main(args):
    """用户已授权自动启动；先冻结计划，再并行训练，不覆盖任何旧版产物。"""
    plan = prepare()
    plan["workers"], plan["threads"] = args.workers, args.threads
    dump(DEST / "experiment_plan.json", plan)
    for folder in ("models", "predictions", "checkpoints", "trades"):
        (DEST / folder).mkdir(exist_ok=True)
    data = pd.read_parquet(DEST / "dataset.parquet")
    books = joblib.load(ROOT / plan["books_path"])
    fees, execution = Fees(**plan["fees"]), Execution(**plan["execution"])
    def execute(configurations, phase):
        """总线程预算由调用入口控制，完成一项即保存检查点。"""
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            tasks = [pool.submit(task, config, plan, phase, args.threads) for config in configurations]
            for i, future in enumerate(as_completed(tasks), 1):
                print(f"{phase} {i}/{len(tasks)} {future.result()}", flush=True)
    execute(plan["configs"], "search")
    frozen = search(plan, data, books, fees, execution)
    selected = []
    for h in HORIZONS:
        choice = frozen[str(h)]
        names = {choice["forecast"], choice["candidate"], choice["policy"]} - {"cash"}
        if "fixed_mean" in names:
            names.update(plan["ensemble"])
        selected.extend(c for c in plan["configs"] if c["horizon"] == h and c["id"] in names)
    execute(selected, "final")
    with threadpool_limits(limits=args.threads):
        evaluate_final(plan, frozen, data, books, fees, execution)
    dump(DEST / "output_manifest.json", {str(p.relative_to(DEST)): digest(p) for p in DEST.rglob("*") if p.is_file() and p.name != "output_manifest.json"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="第八版固定预算前推训练")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    arguments = parser.parse_args()
    if min(arguments.workers, arguments.threads) < 1 or arguments.workers * arguments.threads > (os.cpu_count() or 1):
        raise ValueError("并行参数超出CPU预算。")
    main(arguments)
