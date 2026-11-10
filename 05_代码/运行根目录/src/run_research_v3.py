"""第三版实验：预先固定因子/模型范围，按前推预测指标选型并独立检验交易。"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import hashlib
import json
import time
import warnings
from importlib.metadata import version
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss, confusion_matrix
from threadpoolctl import threadpool_limits

from sc_data_research import ROOT, prepare_stream, read_raw, md_table, chinese_plot_style
from sc_features_v2 import add_labels, quote_lookup, spaced_sample, FEATURE_INFO
from sc_features_v3 import make_extended_decisions, EXTRA_INFO
from sc_models_v2 import factor_diagnostics
from sc_models_v3 import (SPECS, ENSEMBLE_NAME, ENSEMBLE_MEMBERS, CLASSES,
                          fit_model, predict_balanced, natural_probabilities, scored_frame)
from sc_backtest_v2 import simulate, summarize, select_threshold

OUT = ROOT/"output_v3"
THRESHOLDS = [.1, .2, .3, .4, .5, .6]


def dump(path, data):
    """保存标准JSON，禁止无穷值和NaN进入报告。"""
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str, allow_nan=False), encoding="utf-8")


def csv(frame, filename):
    """用带BOM的UTF-8保存中文CSV，便于表格软件打开。"""
    frame.to_csv(OUT/filename, index=False, encoding="utf-8-sig")


def sampled_metrics(data, p, prior):
    """同一决策流上相隔至少10秒评价，未标记行仍保留供回测。"""
    sampled = spaced_sample(data[data.y8.notna()])
    index = data.index.get_indexer(sampled.index)
    y = sampled.y8.to_numpy(int)
    probability = p[index]
    prediction = CLASSES[probability.argmax(1)]
    matrix = confusion_matrix(y, prediction, labels=CLASSES)
    recall = np.diag(matrix)/np.maximum(matrix.sum(1), 1)
    return {"samples": len(y), "balanced_accuracy": float(recall.mean()),
            "macro_f1": f1_score(y, prediction, average="macro", labels=CLASSES, zero_division=0),
            "accuracy": float((prediction==y).mean()),
            "natural_logloss": log_loss(y, natural_probabilities(probability, prior), labels=CLASSES),
            "down_recall": float(recall[0]), "flat_recall": float(recall[1]), "up_recall": float(recall[2])}


def fit_stage(data, train_dates, eval_dates, base, names, info, stage):
    """每个阶段的模型仅训练于评估日期之前；不调用随机样本切分。"""
    train = data[data.trade_date.isin(train_dates)]
    target = data[data.trade_date.isin(eval_dates)]
    bundles, probabilities, rows = {}, {}, []
    for spec in SPECS:
        start = time.time()
        name = spec["name"]
        bundle = fit_model(spec, train, base, names, info)
        p = predict_balanced(bundle, target)
        bundles[name], probabilities[name] = bundle, p
        rows.append({"stage": stage, "model": name, "train_rows": bundle["train_rows"],
                     "features": len(bundle["features"]), **sampled_metrics(target, p, bundle["priors"])})
        print(f"{stage} | {name}: 平衡准确率 {rows[-1]['balanced_accuracy']:.4%}，耗时{time.time()-start:.1f}秒", flush=True)
    probabilities[ENSEMBLE_NAME] = np.mean([probabilities[n] for n in ENSEMBLE_MEMBERS], axis=0)
    prior = bundles[ENSEMBLE_MEMBERS[0]]["priors"]
    rows.append({"stage": stage, "model": ENSEMBLE_NAME, "train_rows": len(train[train.y8.notna()]),
                 "features": len(names), **sampled_metrics(target, probabilities[ENSEMBLE_NAME], prior)})
    return target, bundles, probabilities, rows


def get_prediction(name, bundles, data):
    """固定集成采用预先指定的等权平均，不根据后续表现选成员或权重。"""
    if name == ENSEMBLE_NAME:
        return np.mean([predict_balanced(bundles[n], data) for n in ENSEMBLE_MEMBERS], axis=0)
    return predict_balanced(bundles[name], data)


def get_prior(name, bundles):
    """集成成员的训练口径相同，因此可复用同一个训练先验。"""
    return bundles[ENSEMBLE_MEMBERS[0] if name == ENSEMBLE_NAME else name]["priors"]


def save_prediction(data, p, name, stage):
    """保存全部决策的分数，缺失未来标签不删行。"""
    d = scored_frame(data, p)
    d[["ts_ns", "trade_date", "session_id", "session_name", "y8", "class_prediction",
       "p_down", "p_flat", "p_up", "long_score", "short_score"]].to_parquet(OUT/"predictions"/f"{stage}_{name}.parquet", index=False)
    return d


def paired_interval(data, candidate_p, baseline_p):
    """按五分钟块重采样预测差，仅表述当前三日内的条件波动。"""
    d = spaced_sample(data[data.y8.notna()])
    idx = data.index.get_indexer(d.index)
    y = d.y8.to_numpy(int)
    counts = pd.Series(y).value_counts()
    weight = np.array([1/(3*counts[v]) for v in y])
    difference = ((CLASSES[candidate_p[idx].argmax(1)]==y).astype(float)-
                  (CLASSES[baseline_p[idx].argmax(1)]==y).astype(float))*weight
    blocks = pd.DataFrame({"session": d.session_id.to_numpy(), "block": d.ts_ns.to_numpy()//int(300e9), "diff": difference})
    values = blocks.groupby(["session", "block"])["diff"].sum().to_numpy()
    rng = np.random.default_rng(2026)
    draws = rng.choice(values, (2000, len(values)), replace=True).sum(1)
    return {"difference": float(difference.sum()), "conditional_95_interval": np.quantile(draws, [.025, .975]).tolist(),
            "blocks": len(values), "limitation": "固定策略在已见三日内的条件块区间，未计模型选择和跨日漂移，非独立泛化检验"}


def group_importance(data, bundles, selected, info):
    """在18日按时段内循环平移因子组，诊断依赖性；不用于重新选型。

    平移保留组内结构但打乱与当前标签的对齐，属于事后解释，不是可交易特征。
    """
    d = spaced_sample(data[data.y8.notna()]).copy()
    prior = get_prior(selected, bundles)
    baseline = sampled_metrics(d, get_prediction(selected, bundles, d), prior)["balanced_accuracy"]
    groups = {}
    for feature, entry in info.items():
        groups.setdefault(entry["类别"], []).append(feature)
    rows = []
    for group, columns in groups.items():
        moved = d.copy()
        for _, part in d.groupby("session_id", sort=False):
            offset = max(1, len(part)//3)
            moved.loc[part.index, columns] = np.roll(part[columns].to_numpy(), offset, axis=0)
        altered = sampled_metrics(moved, get_prediction(selected, bundles, moved), prior)["balanced_accuracy"]
        rows.append({"因子组": group, "因子数": len(columns), "原平衡准确率": baseline,
                     "平移后平衡准确率": altered, "准确率下降": baseline-altered})
    return pd.DataFrame(rows).sort_values("准确率下降", ascending=False)


def generate_report(summary, comparisons, ranking, trades, factor_table, importance, regimes, confidence):
    """如实输出全部尝试，分开解释预测进步和可交易性。"""
    view = comparisons[comparisons.stage=="后三日回溯"].copy()
    view = view[["model", "samples", "balanced_accuracy", "macro_f1", "down_recall", "flat_recall", "up_recall", "natural_logloss"]]
    view.columns = ["模型", "样本数", "平衡准确率", "宏F1", "下跌召回", "中性召回", "上涨召回", "先验还原对数损失"]
    rank = ranking[["model", "mean", "std", "selection_score"]].copy()
    rank.columns = ["模型", "两折平均平衡准确率", "折间标准差", "冻结选择分数"]
    chosen = summary["selected_model"]
    baseline = summary["baseline_retrospective"]
    result = summary["selected_retrospective"]
    tv = trades[["model", "stage", "threshold", "trades", "net_cny", "avg_ticks", "mtm_drawdown", "unresolved_positions"]].copy()
    tv.columns = ["模型", "阶段", "阈值", "笔数", "净收益元", "单笔净跳", "盯市回撤元", "未平仓"]
    ft = factor_table[factor_table.feature.isin(EXTRA_INFO)].head(15)[["feature", "mean", "std", "same_sign_days"]].copy()
    ft.columns = ["新增因子", "训练平均秩相关", "日间标准差", "同号天数"]
    diff = (result["balanced_accuracy"]-baseline["balanced_accuracy"])*100
    text = f"""# 因子扩展与预测模型改进（三版）

## 结论

按照06-16、06-17两折前推分数冻结的预测候选是 **{chosen}**。
后三日回溯的平衡准确率为 **{result['balanced_accuracy']:.2%}**，
原口径61因子直方图基线为 **{baseline['balanced_accuracy']:.2%}**，差 **{diff:+.2f}个百分点**。
候选宏F1为 {result['macro_f1']:.2%}；交易研究门控为 **{summary['decision']}**。
这里的候选不是根据后三日排名选出的，预测提升也不自动等于扣费盈利。

本轮仍只有已研究过的7日数据，所有结果属于回溯研发，不能声称全新独立样本外。
本轮模型和因子目录在训练前冻结，后三日结果没有参与本次参数和模型选择。

## 从数据提出假设

前三日中性标签占比随价差和时段变化：一跳价差约42.3%，两跳价差约49.9%；
夜盘约47.7%，早盘一约38.4%。这支持把“是否会动”和“向哪边动”分开研究。
二版分类训练额外要求双向可成交标签完整，本轮分类仅要求8秒方向标签完整；
保留原口径基线及61因子同样本修正对照，避免把增加训练样本误称为因子贡献。

## 因子扩展路径

总因子 **{summary['feature_count']}**，其中保留61项，新增 **{summary['feature_count']-61}** 项。
因子定义见 `output_v3/因子字典.csv`。

| 新方向 | 实现 | 经济或统计含义 |
| --- | --- | --- |
| 深度形态 | 档位量比、深度熵、近远压力、按价格距离汇总深度 | 区分同样不平衡下的深度结构 |
| 流动性变化 | 最优同价位补量/减量、价格对齐共有档位流 | 减少换档造成的虚假撤单，观察压力更新 |
| 报价寿命 | 距上次价格变化/新增成交的时间、采样间隔 | 判断当前价格状态的持续性 |
| 价格路径 | 静止比例、反转比例、路径效率、波动标准化动量 | 分离持续趋势、来回波动与不动状态 |
| 压力历史 | 多尺度压力均值/方差、当前相对历史偏离 | 区分持续压力与瞬间压力 |
| 事件时间 | 最近2/5/10/20条快照变动、跨度和压力 | 将行情活跃度与钟表时间结合 |
| 成交冲击 | 成交量不平衡代理、单位量价格冲击、增减仓强度 | 观察成交、盘口、持仓是否相互支持 |
| 条件交互与时段 | 压力/价差、压力/波动、报价年龄交互、时段进度 | 让相同压力在不同流动性下有不同作用 |

60秒窗口允许使用已经积累的历史，并带实际可用秒数；不因此删除原有30秒预热后的决策点。
全部窗口遇到异常或超过5秒间隔后重置。新增因子与二版决策时点、标签保持一致。
快照补撤量和方向量都只是代理，不是真实逐笔委托，不把代理流量命名为真实VPIN。

新增因子在前三日的解释性秩相关如下，仅按真实间隔至少10秒采样；不按后三日筛因子：

{md_table(ft)}

## 模型与选择规则

比较15个单模型配置加1个预先指定的四模型等权集成。包括：原口径基线、样本修正、同参数61因子基线、
直方图提升、两种树规模的LightGBM、CatBoost、极端随机树、两阶段分类、序数分类、
样条逻辑回归、训练日近期加权、训练内48因子筛选，以及两个因子组消融。
原口径与分类样本修正两个直方图配置保持样本等权、120轮不变；其余配置默认训练日等权。
61因子LightGBM与176因子浅树配置使用完全相同的样本、权重和参数，专门隔离扩展因子的贡献。
所有模型为线性或浅树方法，无深度学习。筛选、截尾、标准化、样条结点、样本权重只拟合训练日。
类别平衡分数只用于方向决策；对数损失用训练先验还原后的概率计算，仍不能声称完成独立概率校准。

1. 06-15训练，06-16前推；06-15/16训练，06-17前推。
2. 以两折平均平衡准确率减0.25倍折间标准差选模型，所有模型同一评价样本。
3. 先冻结候选，再用06-15至17训练，06-18做后续检查和交易阈值校准。
4. 冻结模型与阈值后评估06-22至24；中间不增补模型或调整搜索网格。
5. 交易放行还要求06-17固定前日阈值、06-18校准期都至少30笔、净收益正且无未平仓。

{md_table(rank)}

## 预测结果

{md_table(view)}

![预测比较](output_v3/预测与因子比较.png)

按日期、时段和价差分层的完整结果见 `分层预测诊断.csv`；置信度筛选只用18日分位点确定阈值，
并报告覆盖率，不能用少量容易样本替代全样本指标：

{md_table(confidence)}

候选相对原基线的五分钟配对块条件区间：{summary['paired_interval']['conditional_95_interval']}。
这是固定策略在已见三日内的波动，未计入模型搜索与跨日漂移，不是独立泛化显著性检验。

## 因子消融与依赖

同参数LightGBM的“去流动性变化”和“去路径寿命”配置已包含在完整结果表中。
不能通过比较不同算法的高低来直接归因某一因子组。
下表是候选在18日将同组因子在各时段内循环平移后的性能变化，仅用于解释，不反馈选择：

{md_table(importance.head(12))}

## 交易核对

沿用第二版撮合器：买入卖一、卖出买一；100毫秒后下一有效报价成交；
入场等待超过2秒取消、入场时重新检查价差；信号8秒后退出并计延迟。
最小跳动0.1元、乘数1000、每边手续费20元，每次1手且不重叠持仓。
缺少未来标签不删除决策；超时退出仍计账，无后续报价则标记未平仓并禁止放行。

{md_table(tv)}

实际门控后三日交易 {summary['gated_trading']['trades']} 笔，净收益 {summary['gated_trading']['net_cny']:,.0f} 元。
全部模型诊断交易在 `交易比较.csv`；预测候选不以后三日收益替换成另一模型。

## 风险与后续

- 增加因子和尝试16个配置会增加选择偏差；当前两折、7个已见日仍然太少。
- 方向标签由中间价定义，中间价不参与实际成交；正确预测一跳未必覆盖买卖价差和手续费。
- 快照无法恢复真实队列、撤单、市价单顺序与冲击，下一快照可成交是简化假设。
- 需要更多未见交易日，冻结方案后按周或月前推，进一步检查状态漂移、概率校准与实际手续费。
- 新旧结果均保留；没有把零交易、少交易或单个日期的改善包装成稳定盈利。

## 复现和产物

`/home/pc/miniconda3/envs/quant-research-wsl/bin/python src/run_research_v3.py`

`/home/pc/miniconda3/envs/quant-research-wsl/bin/python src/audit_v3.py`

源码：`sc_features_v3.py`、`sc_models_v3.py`、`run_research_v3.py`，均有中文注释。
产物位于 `output_v3/`，包含训练前计划、冻结选择、全部前推和回溯比较、训练因子诊断、
分组扰动、分层结果、模型、预测、逐笔成交及自动审计结果。原 `output_v2/` 保持不变。
"""
    (ROOT/"因子扩展与预测改进报告.md").write_text(text, encoding="utf-8")


def main():
    """完成预测导向的第三版研究，所有选择均在读取后三日指标之前落盘。"""
    start = time.time()
    OUT.mkdir(exist_ok=True)
    for name in ["models", "predictions", "trades"]:
        (OUT/name).mkdir(exist_ok=True)
    stream = prepare_stream(read_raw())
    decisions, base, names = make_extended_decisions(stream)
    books = quote_lookup(stream)
    data = add_labels(decisions, books)
    info = {**FEATURE_INFO, **EXTRA_INFO}
    dates = sorted(data.trade_date.unique())
    if dates != ["2026-06-15", "2026-06-16", "2026-06-17", "2026-06-18", "2026-06-22", "2026-06-23", "2026-06-24"]:
        raise ValueError("数据日期变更，需重新制定前推方案。")
    plan = {"specs": SPECS, "ensemble_members": ENSEMBLE_MEMBERS, "features": names,
            "model_selection_dates": dates[1:3], "post_selection_validation": dates[3],
            "retrospective_dates": dates[4:], "selection_rule": "两折平衡准确率均值-0.25*总体标准差",
            "thresholds": THRESHOLDS, "data_boundary": "7天均已见过，仅为回溯研发",
            "protocol_revision": "首次前推运行到06-17时发现缺少同参数61因子对照，暂停后补齐基线并重新运行；此前未评估18日或后三日",
            "package_versions": {p: version(p) for p in ["numpy", "pandas", "scikit-learn", "lightgbm", "catboost", "joblib"]},
            "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT/"sc(1)").glob("*.parquet"))},
            "prior_output_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in [ROOT/"output_v2/summary.json", ROOT/"output_v2/模型比较.csv", ROOT/"output_v2/research_dataset.parquet"]},
            "code_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT/"src").glob("*.py"))}}
    dump(OUT/"experiment_plan.json", plan)
    csv(pd.DataFrame(info.values()), "因子字典.csv")
    data.to_parquet(OUT/"research_dataset.parquet", index=False)
    print(f"计划已冻结：{len(names)}个因子，{len(SPECS)+1}个配置，{len(data):,}个同覆盖决策点。", flush=True)
    rows, stage_scores = [], {}
    for end, stage in [(1, "前推16"), (2, "前推17")]:
        target, _, ps, stage_rows = fit_stage(data, dates[:end], [dates[end]], base, names, info, stage)
        rows.extend(stage_rows)
        stage_scores[stage] = {name: save_prediction(target, p, name, stage) for name, p in ps.items()}
        csv(pd.DataFrame(rows), "前推搜索过程.csv")
    preliminary = pd.DataFrame(rows)
    ranking = preliminary.groupby("model").balanced_accuracy.agg(mean="mean", std=lambda s: s.std(ddof=0)).reset_index()
    ranking["selection_score"] = ranking["mean"]-.25*ranking["std"]
    ranking = ranking.sort_values(["selection_score", "model"], ascending=[False, True]).reset_index(drop=True)
    selected = ranking.model.iloc[0]
    dump(OUT/"frozen_model_selection.json", {"selected": selected, "ranking": ranking.to_dict("records"),
            "selected_using": dates[1:3], "not_used": dates[3:]})
    csv(ranking, "前推模型选择.csv")
    print(f"候选已冻结：{selected}。现在开始18日检查，之后不更换候选。", flush=True)
    val, bundles, val_ps, val_rows = fit_stage(data, dates[:3], [dates[3]], base, names, info, "后验检查18")
    rows.extend(val_rows)
    for name, bundle in bundles.items():
        joblib.dump(bundle, OUT/"models"/f"{name}.joblib")
    thresholds, gates, trade_rows, grids = {}, {}, [], []
    for name in val_ps:
        early_threshold, _, early_grid = select_threshold(stage_scores["前推16"][name], books, THRESHOLDS)
        t17, a17 = simulate(stage_scores["前推17"][name], books, early_threshold)
        r17 = summarize(t17, a17)
        sv = save_prediction(val, val_ps[name], name, "后验检查18")
        threshold, passed, grid = select_threshold(sv, books, THRESHOLDS)
        tv, av = simulate(sv, books, threshold)
        thresholds[name] = threshold
        gates[name] = bool(passed and r17["trades"]>=30 and r17["net_cny"]>0 and r17["unresolved_positions"]==0)
        grids.extend([early_grid.assign(model=name, stage="校准16"), grid.assign(model=name, stage="校准18")])
        for stage, t, a, th in [("前推17", t17, a17, early_threshold), ("后验检查18", tv, av, threshold)]:
            csv(t, f"trades/{stage}_{name}.csv")
            trade_rows.append({"model": name, "stage": stage, "threshold": th, **summarize(t, a)})
    dump(OUT/"frozen_trading_selection.json", {"selected": selected, "thresholds": thresholds, "gates": gates})
    csv(pd.concat(grids, ignore_index=True), "全部交易阈值搜索.csv")
    retro = data[data.trade_date.isin(dates[4:])]
    retro_ps, retro_scores, retro_trades = {}, {}, {}
    for name in val_ps:
        p = get_prediction(name, bundles, retro)
        retro_ps[name] = p
        scored = save_prediction(retro, p, name, "后三日回溯")
        retro_scores[name] = scored
        prior = get_prior(name, bundles)
        rows.append({"stage": "后三日回溯", "model": name, **sampled_metrics(retro, p, prior)})
        for date, group in retro.groupby("trade_date"):
            ix = retro.index.get_indexer(group.index)
            rows.append({"stage": date, "model": name, **sampled_metrics(group, p[ix], prior)})
        t, a = simulate(scored, books, thresholds[name])
        retro_trades[name] = (t, a)
        trade_rows.append({"model": name, "stage": "后三日回溯", "threshold": thresholds[name], **summarize(t, a)})
        csv(t, f"trades/后三日回溯_{name}.csv")
    comparison, trading = pd.DataFrame(rows), pd.DataFrame(trade_rows)
    csv(comparison, "预测模型比较.csv")
    csv(trading, "交易比较.csv")
    gated, ga = simulate(retro_scores[selected], books, thresholds[selected], enabled=gates[selected])
    csv(gated, "trades/实际门控.csv")
    # 因子和误差诊断只解释结果，不再反馈搜索或替换冻结的候选。
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        factor_days, factors = factor_diagnostics(data[data.trade_date.isin(dates[:3])], names)
    csv(factor_days, "因子逐日秩相关.csv")
    csv(factors, "因子训练稳定性.csv")
    importance = group_importance(val, bundles, selected, info)
    csv(importance, "因子组条件扰动.csv")
    regime_rows = []
    for name in ["二版直方图原口径", selected]:
        for stage, target, p in [("后验检查18", val, val_ps[name]), ("后三日回溯", retro, retro_ps[name])]:
            d = spaced_sample(target[target.y8.notna()]).copy()
            indices = target.index.get_indexer(d.index)
            p = p[indices]
            d["spread_group"] = pd.cut(d.spread, [0, 1.1, 2.1, 3.1, np.inf]).astype(str)
            for field in ("trade_date", "session_name", "spread_group"):
                for group, subset in d.groupby(field):
                    ix = d.index.get_indexer(subset.index)
                    regime_rows.append({"model": name, "stage": stage, "dimension": field, "group": group,
                                        **sampled_metrics(subset, p[ix], get_prior(name, bundles))})
    regimes = pd.DataFrame(regime_rows)
    csv(regimes, "分层预测诊断.csv")
    # 置信分位只从18日确定，后三日仅应用冻结的筛选条件并报告覆盖率。
    v = spaced_sample(val[val.y8.notna()])
    r = spaced_sample(retro[retro.y8.notna()])
    vp = val_ps[selected][val.index.get_indexer(v.index)]
    rp = retro_ps[selected][retro.index.get_indexer(r.index)]
    confidence_rows = []
    for quantile in (0, .5, .75, .9):
        threshold = float(np.quantile(vp.max(1), quantile)) if quantile else 0.
        keep = rp.max(1)>=threshold
        prediction = CLASSES[rp[keep].argmax(1)]
        confidence_rows.append({"18日置信分位": quantile, "冻结分数门槛": threshold, "后三日覆盖率": float(keep.mean()),
                                "样本数": int(keep.sum()), "准确率": float((prediction==r.y8.to_numpy()[keep]).mean()),
                                "平衡准确率": balanced_accuracy_score(r.y8.to_numpy()[keep], prediction)})
    confidence = pd.DataFrame(confidence_rows)
    csv(confidence, "置信度覆盖诊断.csv")
    baseline_name = "二版直方图原口径"
    result = comparison[(comparison.model==selected)&(comparison.stage=="后三日回溯")].iloc[0]
    baseline = comparison[(comparison.model==baseline_name)&(comparison.stage=="后三日回溯")].iloc[0]
    summary = {"feature_count": len(names), "model_count": len(SPECS)+1, "selected_model": selected,
               "selection_dates": dates[1:3], "selected_retrospective": sampled_metrics(retro, retro_ps[selected], get_prior(selected, bundles)),
               "baseline_retrospective": sampled_metrics(retro, retro_ps[baseline_name], get_prior(baseline_name, bundles)),
               "decision": "研究门控通过，仍需新数据验证" if gates[selected] else "不交易",
               "selected_trading": summarize(*retro_trades[selected]), "gated_trading": summarize(gated, ga),
               "paired_interval": paired_interval(retro, retro_ps[selected], retro_ps[baseline_name]),
               "boundary": "已见7日上的回溯改进，不是独立样本外", "elapsed_seconds": time.time()-start}
    dump(OUT/"summary.json", summary)
    chinese_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    view = comparison[comparison.stage=="后三日回溯"].sort_values("balanced_accuracy")
    axes[0].barh(view.model, view.balanced_accuracy*100, color=["#bb4430" if n==selected else "#287c8e" for n in view.model])
    axes[0].set(xlabel="平衡准确率（%）", title="后三日回溯：红色为此前冻结的候选")
    iv = importance.head(10).iloc[::-1]
    axes[1].barh(iv.因子组, iv.准确率下降*100, color="#438b53")
    axes[1].set(xlabel="组内错位后准确率下降（百分点）", title="18日候选因子依赖诊断")
    fig.tight_layout()
    fig.savefig(OUT/"预测与因子比较.png", dpi=150)
    plt.close(fig)
    report_trades = trading[trading.model.isin([baseline_name, selected])]
    generate_report(summary, comparison, ranking, report_trades, factors, importance, regimes, confidence)
    print(comparison[comparison.stage.isin(["后验检查18", "后三日回溯"])][["stage", "model", "balanced_accuracy", "macro_f1"]].to_string(index=False), flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str), flush=True)
    print(f"完成：{ROOT/'因子扩展与预测改进报告.md'}，总耗时{time.time()-start:.1f}秒", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
