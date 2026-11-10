"""第四版完整研究：拓展因子池、限定组合搜索、冻结后复核与报告。"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import hashlib
import json
import time
from importlib.metadata import version
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits

from sc_data_research import ROOT, read_raw, prepare_stream, md_table, chinese_plot_style
from sc_features_v2 import add_labels, quote_lookup
from sc_features_v4 import make_combination_decisions, NEW_INFO
from sc_factor_search_v4 import (CombinationSearch, MODEL_SPEC, CORE, build_packs,
                                 gain_redundancy_selection, candidate_key)
from sc_models_v3 import fit_model, predict_balanced, scored_frame
from sc_backtest_v2 import simulate, summarize, select_threshold
from run_research_v3 import sampled_metrics, paired_interval

OUT = ROOT/"output_v4"
DATES = ["2026-06-15", "2026-06-16", "2026-06-17", "2026-06-18", "2026-06-22", "2026-06-23", "2026-06-24"]
THRESHOLDS = [.1, .2, .3, .4, .5, .6]


def dump(filename, value):
    """保存中文JSON，禁止非标准浮点值。"""
    (OUT/filename).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def csv(filename, frame):
    """统一中文CSV编码。"""
    frame.to_csv(OUT/filename, index=False, encoding="utf-8-sig")


def prior_hashes():
    """保留第三版关键模型及结果的哈希，证明本轮没有覆盖旧实验。"""
    files = [ROOT/"output_v3/summary.json", ROOT/"output_v3/research_dataset.parquet",
             ROOT/"output_v3/预测模型比较.csv", ROOT/"output_v3/因子字典.csv",
             ROOT/"output_v3/predictions/后三日回溯_固定四模型概率集成.parquet"]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def final_features(candidate, train, reference):
    """若是训练内筛选规则，最终列表只能从最终训练日拟合，不读18日。"""
    if candidate["selection_count"] is None:
        return candidate["pool"]
    return gain_redundancy_selection(train, candidate["pool"], candidate["selection_count"], reference)


def save_scores(stage, identifier, data, p):
    """保存完整决策概率并返回可供独立报价流撮合的信号。"""
    scores = scored_frame(data, p)
    columns = ["ts_ns", "trade_date", "session_id", "session_name", "y8", "class_prediction",
               "p_down", "p_flat", "p_up", "long_score", "short_score"]
    scores[columns].to_parquet(OUT/"predictions"/f"{stage}_{identifier}.parquet", index=False)
    return scores


def group_increment(search, packs, all_features):
    """提取已搜索的配对分数，增量是依赖背景组合的，不宣称可相加。"""
    rows = []
    core = search.results[candidate_key([f for f in all_features if f in CORE])]
    full = search.results[candidate_key(all_features)]
    for name, pack in packs.items():
        add_key = candidate_key([f for f in all_features if f in CORE+pack])
        remove_key = candidate_key([f for f in all_features if f not in pack])
        added, removed = search.results.get(add_key), search.results.get(remove_key)
        rows.append({"因子组": name, "组内因子数": len(pack),
                     "核心基础加入后的分数变化": added["score"]-core["score"] if added else np.nan,
                     "全池删除后的分数变化": removed["score"]-full["score"] if removed else np.nan})
    return pd.DataFrame(rows)


def report(summary, ranking, comparisons, trade_table, selected_factors, group_counts, increments):
    """写出可追溯的最佳组合、精简备选、全部比较和未解决风险。"""
    select = summary["selected"]
    compact = summary["compact"]
    view = comparisons[["role", "stage", "features", "samples", "balanced_accuracy", "macro_f1"]].copy()
    view.columns = ["组合角色", "阶段", "因子数", "样本数", "平衡准确率", "宏F1"]
    ranking = ranking.head(12)[["candidate_id", "mean_feature_count", "mean", "std", "score"]].copy()
    ranking.columns = ["组合编号", "折内平均因子数", "平均平衡准确率", "折间标准差", "稳定性分数"]
    trade = trade_table[["role", "stage", "threshold", "trades", "net_cny", "avg_ticks", "mtm_drawdown"]].copy()
    trade.columns = ["组合角色", "阶段", "阈值", "笔数", "净收益元", "单笔净跳", "盯市回撤元"]
    top = selected_factors.sort_values("训练树增益", ascending=False).head(18)
    days = comparisons[(comparisons.candidate_id==select["candidate_id"]) & comparisons.stage.isin(DATES[4:])]
    text = f"""# 因子组合搜索与增量研究（四版）

## 结论与最佳组合

本轮因子池从176扩展到 **{summary['feature_count']}项**，新增 **{summary['new_feature_count']}项**。
固定LightGBM参数、相同训练与评价样本，实际搜索 **{summary['searched_candidates']}个不同组合**。
按06-16/17前推稳定性分数最高冻结的组合编号为 **{select['candidate_id']}**，
最终包含 **{select['feature_count']}个因子**；策略描述：**{select['label']}**。
两折平均平衡准确率 {select['search_mean']:.2%}，稳定性分数 {select['search_score']:.5f}。

近优精简组合编号 **{compact['candidate_id']}**，最终 **{compact['feature_count']}因子**。
精简标准预先固定为稳定性分数距离最高分不超过0.001，也就是0.10个百分点。
最终推荐沿用前推最高分组合，不根据18日或后三日收益、准确率改换赢家。

“最佳”仅指本轮有限搜索空间、两折前推准则下的最高分，不是全局最优或新数据泛化保证。
7日均已被前几轮研究过，扩大搜索会增加选择偏差，不能反复调参后把后三日叫作独立样本外。

## 拓展方向与组合方法

| 新方向 | 定义 | 注意事项 |
| --- | --- | --- |
| 扫单曲线 | 3/5/10/20手的五档显示成本、覆盖率、两侧不对称 | 只是当前盘口特征，不是假设真实订单已经成交 |
| 连续衰减 | 1/3/10/30秒半衰期压力、微价格、创新项 | 按真实时间递推，断流后重置 |
| 成交量时钟 | 最近约10/30/100手的变动、压力、跨度与方向量 | 历史不足时带覆盖率，不从未来补齐 |
| 成交吸收 | 有成交但价格不动、成交方向与价变冲突、前压力对已发生价变的响应 | 快照代理，不当作真实逐笔成交归因 |
| 压力持续 | 买卖压力占比、翻转率、压力信噪比、历史百分位 | 只在当前及过去窗口计算 |

保留原28项核心因子，将其余因子划为10个互斥组。
先比较61/176/全池/核心四个基线，再最多4轮前向加组、2轮后向删组，
最后比较训练树增益排序与相关性去冗余的32/48/64/96/128规模。
训练内去冗余仅使用对应训练日，Spearman绝对相关>=0.95时不重复加入；
价差、压力、波动和一档深度为固定锚点。每个折可得到不同列表，最终只用15至17日生成冻结列表。
不同特征列表才计为新组合，重复组合复用缓存。预先设定最大72个不同配置。

模型固定：180轮、7叶、深度3、学习率0.035、叶最少300样本、L2为20、列采样0.85；
每天等权后平衡类别，截尾与标准化只拟合训练日。列采样随机种子固定，不随机切分样本。
监督筛选规则还会在训练内部拟合一个全池树，因此比较的是完整筛选流程，不隐瞒这一额外拟合。

## 时间验证边界

1. 15日训练、16日验证；15/16日训练、17日验证。
2. 搜索器只接收截至17日的数据，选分为两折平衡准确率均值减0.25倍折间标准差。
3. 先写入 `frozen_combination.json`，再用15至17日训练最终模型；18日只作冻结后的检查和交易校准。
4. 写入冻结交易阈值后才评估22/23/24日；不根据这些日期重新选组合。
5. 同一组相隔至少10秒的样本用于全部指标；缺失标签不删除完整回测决策。

## 搜索结果与精确因子清单

{md_table(ranking)}

完整排名见 `output_v4/组合验证排行榜.csv`，每折因子列表见 `search_candidates.json`，
逐步搜索轨迹见 `搜索路径.csv`，最终可直接复用的变量名列表见 `最佳因子组合.json`。

最佳组合分组构成：

{md_table(group_counts)}

以下按最终训练模型的增益排序，仅用于解释，不能认为单个高增益因子独立产生同样收益：

{md_table(top)}

## 冻结后的预测结果

{md_table(view)}

第三版冻结四模型集成作为历史参考一并展示；不同模型的差异不能全部归因于因子。
同参数的176因子和全池对照才适合判断组合筛选的增量贡献。
本轮冻结最高分组合与176因子基线的后三日差值为
{summary['selected_vs_176']['difference']*100:+.3f}个百分点；五分钟配对块条件区间为
[{summary['selected_vs_176']['conditional_95_interval'][0]*100:.3f}, {summary['selected_vs_176']['conditional_95_interval'][1]*100:.3f}]个百分点。
该区间未纳入模型选择、搜索次数和跨日漂移，不是独立统计显著性证明。

![组合搜索](output_v4/组合搜索与表现.png)

## 因子组增量与冗余

{md_table(increments)}

“核心加入”与“全池删除”的背景不同，增量不可相加。某一组在一种背景有效、另一种背景无效，
说明存在冗余或交互。不会仅凭单因子相关高就强制加入所有组合。

## 交易检查

仍使用实际bid/ask而非中间价成交，每手1000桶、最小跳动0.1元、每边20元手续费；
信号后100毫秒下一有效报价入场，8秒后发退出指令并计延迟；单手、不重叠、入场2秒超时。
手续费仍是账户待核实的研究假设。交易门槛还要求17日前日固定阈值和18日均至少30笔且净盈利。

{md_table(trade)}

本轮实际门控为 **{summary['decision']}**，门控后三日 {summary['gated_trading']['trades']}笔，
净收益 {summary['gated_trading']['net_cny']:,.0f}元。诊断收益为每次1手累计金额，不是本金回报率。
预测分数与可交易性单独判断，不把少交易的低亏损解释为盈利优势。

## 局限与下一步

- 当前最需要未见交易日扩大验证；两折搜索数十个组合存在明显选择风险。
- 部分衰减、微价格和压力百分位高度相关，组合规模不是质量指标。
- 快照不能准确恢复排队、撤单、真实成交方向和冲击，新增因子均保留代理含义。
- 组合与市场状态存在依赖；应在新数据上前推稳定性和组增量，不继续按后三日结果定向优化。
- 最终模型、精确因子名、预处理、搜索轨迹和逐笔成交均已保存；第三版产物未被覆盖。

## 复现

`/home/pc/miniconda3/envs/quant-research-wsl/bin/python src/run_research_v4.py`

`/home/pc/miniconda3/envs/quant-research-wsl/bin/python src/audit_v4.py`

入口：`sc_features_v4.py`扩展因子，`sc_factor_search_v4.py`选择组合，
`run_research_v4.py`冻结训练并生成报告，`audit_v4.py`独立复核。
"""
    (ROOT/"因子组合搜索报告.md").write_text(text, encoding="utf-8")


def main():
    """完整流程保留旧产物，搜索、冻结、评估分阶段执行。"""
    start = time.time()
    OUT.mkdir(exist_ok=True)
    for directory in ["models", "predictions", "trades"]:
        (OUT/directory).mkdir(exist_ok=True)
    old_hash = prior_hashes()
    stream = prepare_stream(read_raw())
    decisions, old61, old176, names, info = make_combination_decisions(stream)
    books = quote_lookup(stream)
    data = add_labels(decisions, books)
    if sorted(data.trade_date.unique())!=DATES:
        raise ValueError("日期已变更，必须重新显式制定实验方案。")
    packs = build_packs(names, info)
    plan = {"features": names, "core": CORE, "packs": packs, "model": MODEL_SPEC,
            "search_dates": DATES[:3], "search_validation_dates": DATES[1:3],
            "check_date": DATES[3], "retrospective_dates": DATES[4:], "max_candidates": 72,
            "forward_rounds": 4, "backward_rounds": 2, "redundancy_sizes": [32, 48, 64, 96, 128],
            "score_rule": "两折平衡准确率均值-0.25*总体标准差", "compact_tolerance": .001,
            "thresholds": THRESHOLDS, "boundary": "所有7日已见，回溯组合搜索不是独立样本外",
            "prior_output_sha256": old_hash,
            "package_versions": {p: version(p) for p in ["numpy", "pandas", "lightgbm", "scikit-learn", "joblib"]},
            "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT/"sc(1)").glob("*.parquet"))},
            "code_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT/"src").glob("*.py"))}}
    dump("experiment_plan.json", plan)
    csv("因子字典.csv", pd.DataFrame(info.values()))
    data.to_parquet(OUT/"research_dataset.parquet", index=False)
    print(f"方案冻结：{len(names)}因子、10个增量组、{len(data):,}个同覆盖决策，最多72个组合。", flush=True)
    search = CombinationSearch(data[data.trade_date.isin(DATES[:3])].copy(), names, info, OUT)
    best, compact = search.run(old61, old176, packs)
    selected = best["candidate_id"]
    compact_id = compact["candidate_id"]
    # 先冻结组合规则；之后任何指标都不能改变最佳与精简的身份。
    roles = {"验证最高分组合": selected, "近优精简组合": compact_id,
             "全部264因子": candidate_key(names), "第三版176因子": candidate_key(old176),
             "第二版61因子": candidate_key(old61)}
    frozen = {"best": best, "compact": compact, "roles": roles,
              "searched_candidates": len(search.results), "selected_using": DATES[1:3], "not_used": DATES[3:]}
    dump("frozen_combination.json", frozen)
    print(f"组合冻结：最高分{selected}，精简{compact_id}。现在开始18日检查。", flush=True)
    train = data[data.trade_date.isin(DATES[:3])]
    val = data[data.trade_date==DATES[3]]
    final_all = fit_model(MODEL_SPEC, train, names, names, info)
    bundles, thresholds, gates, probabilities, comparison_rows, trade_rows, grids = {}, {}, {}, {}, [], [], []
    feature_rows = []
    for identifier in dict.fromkeys(roles.values()):
        candidate = search.results[identifier]
        role = "、".join(r for r, v in roles.items() if v==identifier)
        used = final_features(candidate, train, final_all)
        bundle = final_all if used==names else fit_model(MODEL_SPEC, train, used, used, info)
        bundles[identifier] = bundle
        joblib.dump(bundle, OUT/"models"/f"{identifier}.joblib")
        p = predict_balanced(bundle, val)
        sv = save_scores("检查18", identifier, val, p)
        probabilities[identifier] = p
        comparison_rows.append({"candidate_id": identifier, "role": role, "stage": "检查18", "features": len(used),
                                **sampled_metrics(val, p, bundle["priors"])})
        threshold, passed, grid = select_threshold(sv, books, THRESHOLDS)
        grids.append(grid.assign(candidate_id=identifier, stage="校准18"))
        thresholds[identifier] = threshold
        # 17日交易检查沿用16日选阈值；因子列表采用当折训练所得而非最终训练列表。
        early_scores = []
        for fold in candidate["folds"]:
            t = data[data.trade_date.isin(fold["training_dates"])]
            v = data[data.trade_date==fold["validation_date"]]
            b = fit_model(MODEL_SPEC, t, fold["features"], fold["features"], info)
            early_scores.append(save_scores(f"前推{fold['validation_date'][-2:]}", identifier, v, predict_balanced(b, v)))
        early_threshold, _, grid16 = select_threshold(early_scores[0], books, THRESHOLDS)
        grids.append(grid16.assign(candidate_id=identifier, stage="校准16"))
        tr17, au17 = simulate(early_scores[1], books, early_threshold)
        rv17 = summarize(tr17, au17)
        gates[identifier] = bool(passed and rv17["trades"]>=30 and rv17["net_cny"]>0 and rv17["unresolved_positions"]==0)
        tr18, au18 = simulate(sv, books, threshold)
        for stage, tr, au, th in [("前推17", tr17, au17, early_threshold), ("检查18", tr18, au18, threshold)]:
            csv(f"trades/{stage}_{identifier}.csv", tr)
            trade_rows.append({"candidate_id": identifier, "role": role, "stage": stage, "threshold": th, **summarize(tr, au)})
        gain = bundle["model"].booster_.feature_importance(importance_type="gain")
        for name, value in zip(used, gain):
            feature_rows.append({"组合编号": identifier, "因子": name, "类别": info[name]["类别"],
                                 "定义": info[name]["定义"], "训练树增益": float(value)})
    dump("frozen_trading_selection.json", {"selected": selected, "thresholds": thresholds, "gates": gates})
    dump("最佳因子组合.json", {"candidate_id": selected, "features": bundles[selected]["features"],
                            "model_file": f"models/{selected}.joblib", "model_spec": MODEL_SPEC,
                            "training_dates": DATES[:3], "selection_dates": DATES[1:3],
                            "compact_id": compact_id, "compact_features": bundles[compact_id]["features"]})
    csv("全部交易阈值.csv", pd.concat(grids, ignore_index=True))
    factors = pd.DataFrame(feature_rows)
    csv("候选因子清单.csv", factors)
    selected_factors = factors[factors.组合编号==selected].drop(columns="组合编号").copy()
    csv("最佳组合因子.csv", selected_factors)
    csv("精简组合因子.csv", factors[factors.组合编号==compact_id].drop(columns="组合编号"))
    retro = data[data.trade_date.isin(DATES[4:])]
    retro_probabilities, trade_results = {}, {}
    for identifier, bundle in bundles.items():
        role = "、".join(r for r, v in roles.items() if v==identifier)
        p = predict_balanced(bundle, retro)
        retro_probabilities[identifier] = p
        sr = save_scores("后三日回溯", identifier, retro, p)
        comparison_rows.append({"candidate_id": identifier, "role": role, "stage": "后三日回溯", "features": len(bundle["features"]),
                                **sampled_metrics(retro, p, bundle["priors"])})
        for date, group in retro.groupby("trade_date"):
            ix = retro.index.get_indexer(group.index)
            comparison_rows.append({"candidate_id": identifier, "role": role, "stage": date, "features": len(bundle["features"]),
                                    **sampled_metrics(group, p[ix], bundle["priors"])})
        tr, au = simulate(sr, books, thresholds[identifier])
        trade_results[identifier] = (tr, au)
        csv(f"trades/后三日回溯_{identifier}.csv", tr)
        trade_rows.append({"candidate_id": identifier, "role": role, "stage": "后三日回溯", "threshold": thresholds[identifier], **summarize(tr, au)})
    # 历史集成结果仅为参考，不能重新当作本轮同参数因子选择的候选。
    previous = pd.read_csv(ROOT/"output_v3/预测模型比较.csv")
    old = previous[(previous.model=="固定四模型概率集成") & previous.stage.isin(["后验检查18", "后三日回溯"])]
    for row in old.to_dict("records"):
        comparison_rows.append({"candidate_id": "v3_ensemble", "role": "第三版冻结集成参考", "stage": "检查18" if row["stage"]=="后验检查18" else row["stage"],
                                "features": 176, **{k: row[k] for k in ["samples", "balanced_accuracy", "macro_f1", "accuracy", "natural_logloss", "down_recall", "flat_recall", "up_recall"]}})
    comparison, trading = pd.DataFrame(comparison_rows), pd.DataFrame(trade_rows)
    csv("冻结组合预测比较.csv", comparison)
    csv("冻结组合交易比较.csv", trading)
    gated, audit = simulate(scored_frame(retro, retro_probabilities[selected]), books, thresholds[selected], enabled=gates[selected])
    csv("trades/实际门控.csv", gated)
    intervals = paired_interval(retro, retro_probabilities[selected], retro_probabilities[roles["第三版176因子"]])
    selected_result = sampled_metrics(retro, retro_probabilities[selected], bundles[selected]["priors"])
    summary = {"feature_count": len(names), "new_feature_count": len(NEW_INFO), "searched_candidates": len(search.results),
               "selected": {"candidate_id": selected, "label": best["label"], "feature_count": len(bundles[selected]["features"]),
                            "search_mean": best["mean"], "search_score": best["score"], "retrospective": selected_result},
               "compact": {"candidate_id": compact_id, "label": compact["label"], "feature_count": len(bundles[compact_id]["features"]),
                           "search_mean": compact["mean"], "search_score": compact["score"]},
               "selected_vs_176": intervals, "selected_trading": summarize(*trade_results[selected]),
               "gated_trading": summarize(gated, audit), "decision": "研究门控通过，仍需未见数据验证" if gates[selected] else "不交易",
               "boundary": "已见7日的回溯组合搜索，非全局最优也非独立样本外", "elapsed_seconds": time.time()-start}
    dump("summary.json", summary)
    increments = group_increment(search, packs, names)
    csv("因子组配对增量.csv", increments)
    group_counts = selected_factors.groupby("类别").size().rename("因子数").reset_index()
    ranking = pd.read_csv(OUT/"组合验证排行榜.csv")
    # 不改模型地展示分数与复杂度前沿，辅助识别多因子是否真正有收益。
    chinese_plot_style()
    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    ax[0].scatter(ranking.mean_feature_count, ranking.score*100, color="#287c8e", s=24)
    for identifier, label, color in [(selected, "前推最高分", "#b84531"), (compact_id, "近优精简", "#498d54")]:
        r = ranking[ranking.candidate_id==identifier].iloc[0]
        ax[0].scatter([r.mean_feature_count], [r.score*100], color=color, s=80, label=label)
    ax[0].set(xlabel="折内平均因子数", ylabel="前推稳定性分数（%）", title="固定模型：因子数量与组合效果")
    ax[0].legend()
    v = comparison[comparison.stage=="后三日回溯"]
    ax[1].barh(v.role, v.balanced_accuracy*100, color="#287c8e")
    ax[1].set(xlabel="平衡准确率（%）", title="冻结组合的后三日回溯")
    fig.tight_layout()
    fig.savefig(OUT/"组合搜索与表现.png", dpi=150)
    plt.close(fig)
    report(summary, ranking, comparison, trading, selected_factors, group_counts, increments)
    print(comparison[comparison.stage.isin(["检查18", "后三日回溯"])][["role", "stage", "features", "balanced_accuracy", "macro_f1"]].to_string(index=False), flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"完成：因子组合搜索报告.md；总耗时{time.time()-start:.1f}秒。", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
