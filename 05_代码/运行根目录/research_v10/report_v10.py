"""把冻结实验和已审计结果整理成中文决策报告，不重新选模型或调整规则。"""

import joblib
from common_v10 import *
from benchmarks import holding
from policy_v10 import aligned, calibrated
from sklearn.metrics import average_precision_score


def markdown(frame):
    """小数与缺失值明确显示，空仓胜率不能写成零。"""
    lines = ["| "+" | ".join(frame.columns)+" |", "| "+" | ".join(["---"]*len(frame.columns))+" |"]
    for values in frame.itertuples(index=False, name=None):
        row = ["未定义" if pd.isna(v) else f"{v:.4f}" if isinstance(v, (float, np.floating)) else str(v) for v in values]
        lines.append("| "+" | ".join(row)+" |")
    return "\n".join(lines)


def run():
    """报告只解释已完成结果，表格与原始CSV共同保留。"""
    plan = read(OUT/"experiment_plan.json")
    summary = read(OUT/"summary.json")
    audit = read(OUT/"独立审计.json")
    frozen = read(OUT/"frozen_selection.json")
    records = read(OUT/"search_evaluation.json")
    forecasts = pd.read_csv(OUT/"预测结果.csv")
    strategies = pd.read_csv(OUT/"策略结果.csv")
    data = pd.read_parquet(ROOT/plan["dataset_path"])
    books = joblib.load(ROOT/plan["books_path"])
    fees, ex = Fees(**plan["fees"]), Execution(**plan["execution"])
    benchmark = holding(data, books, fees, DATES[4:], ex)
    dump(OUT/"持有基准.json", benchmark)
    rows = []
    for record in records:
        name = record["id"]
        rows.append(dict(模型=name, 家族=record["family"],
            选型平均RMSE=np.mean([record[f"metric{day}"]["rmse"] for day in (17, 18)]),
            选型平均分位数损失=np.mean([record[f"metric{day}"]["pinball"] for day in (17, 18)]),
            选型17日笔数=record["selected17"]["trades"], 选型17日净收益=record["selected17"]["net_cny"],
            核验18日笔数=record["stat18"]["trades"], 核验18日净收益=record["stat18"]["net_cny"],
            本家族冻结候选=frozen["family_predictions"][record["family"]]==name, 通过主动门控=record["gate"]))
    selection_table = pd.DataFrame(rows)
    selection_table.to_csv(OUT/"前推选型对照.csv", index=False, encoding="utf-8-sig")
    final = forecasts[(forecasts["阶段"]=="后三日")&(forecasts["口径"]=="历史校准")].copy()
    final["相对常量RMSE改善百分比"] = (1-final.rmse/final.constant_rmse)*100
    final["相对常量分位数损失改善百分比"] = (1-final.pinball/final.constant_pinball)*100
    columns = ["模型", "rmse", "相对常量RMSE改善百分比", "pinball", "相对常量分位数损失改善百分比", "positive_predictions", "tail_samples", "tail_mean_net"]
    overview = final[columns].rename(columns={"rmse":"净收益RMSE跳", "pinball":"分位数损失", "positive_predictions":"正净收益预测锚点",
                                             "tail_samples":"历史高分门槛样本数", "tail_mean_net":"高分样本平均净跳数"})
    overview.to_csv(OUT/"模型决策对照.csv", index=False, encoding="utf-8-sig")
    coverage = final[["模型", "coverage_q10", "coverage_q50", "coverage_q90", "quantile_crossed", "profit_ap", "profit_base_rate"]]
    coverage.to_csv(OUT/"分位数与盈利排序诊断.csv", index=False, encoding="utf-8-sig")
    # 排序指标对单个罕见盈利的敏感性，仅作事后解释，不改选型或交易规则。
    ranked_scores = pd.read_parquet(OUT/"predictions/cat96_final.parquet")
    ranked_scores, ranked_data = aligned(ranked_scores, data)
    ranked_mean, _ = calibrated(ranked_scores, read(OUT/"calibration/cat96.json")["final"])
    ranked_y = target(ranked_data).ravel()
    rank = np.argsort(-ranked_mean.ravel(), kind="stable")
    positives = ranked_y > 0
    sensitivity = dict(model="cat96", samples=len(rank), positive_samples=int(positives.sum()),
                       ap=float(average_precision_score(positives, ranked_mean.ravel())),
                       ap_without_top_one=float(average_precision_score(positives[rank[1:]], ranked_mean.ravel()[rank[1:]])),
                       diagnostic_only=True,
                       groups=[dict(top=k, profits=int(positives[rank[:k]].sum()), mean_net_ticks=float(ranked_y[rank[:k]].mean()))
                               for k in (1, 5, 10, 20, 50, 100)])
    dump(OUT/"排序单样本敏感性.json", sensitivity)
    raw = forecasts[(forecasts["阶段"]=="后三日")&(forecasts["口径"]=="原始")].set_index("模型")
    calibration = final[["模型", "rmse", "pinball"]].set_index("模型").join(raw[["rmse", "pinball"]], lsuffix="_校准", rsuffix="_原始").reset_index()
    calibration.to_csv(OUT/"校准前后对照.csv", index=False, encoding="utf-8-sig")
    old = pd.read_csv(ROOT/"output_v9/预测结果.csv")
    previous = old[(old["模型"]=="lgb_pool")&(old["期限秒"]==8)&(old["阶段"]=="后三日")].iloc[0]
    comparison = pd.DataFrame([dict(模型="第九版lgb_pool", 原始净收益RMSE跳=previous.rmse),
                               dict(模型="第十版lgb_pool", 原始净收益RMSE跳=raw.loc["lgb_pool", "rmse"])])
    comparison.to_csv(OUT/"旧版基线比较.csv", index=False, encoding="utf-8-sig")
    result = strategies[strategies["场景"]=="默认"][["模型", "规则", "trades", "net_cny", "win_rate", "mtm_drawdown"]].rename(
        columns={"trades":"笔数", "net_cny":"净收益元", "win_rate":"净交易胜率", "mtm_drawdown":"盯市回撤元"})
    grid = [dict(模型=r["id"], 规则=g["policy"]["id"], 笔数=g["trades"], 净收益元=g["net_cny"])
            for r in records for g in r["grid17"]]
    grid = pd.DataFrame(grid)
    grid.to_csv(OUT/"选型17日策略网格.csv", index=False, encoding="utf-8-sig")
    risk_rows = []
    for name in final["模型"]:
        t = pd.read_csv(OUT/"trades"/f"{name}_默认.csv")
        for trade in t.itertuples():
            qt, bid, ask, _, _ = book_arrays(books[trade.session_id])
            e, x = np.searchsorted(qt, [trade.entry_ns, trade.exit_ns])
            move = trade.direction*((bid[x]+ask[x])-(bid[e]+ask[e]))/2
            spread = ((ask[x]-bid[x])+(ask[e]-bid[e]))/2
            assert np.isclose(trade.net_cny/TICK_VALUE, move-spread-2*ex.slip_ticks-trade.fee_cny/TICK_VALUE)
            risk_rows.append(dict(模型=name, 决策纳秒=trade.decision_ns, 方向=trade.direction,
                                  持仓有利移动跳=move, 价差跳=spread, 滑点跳=2*ex.slip_ticks,
                                  费用跳=trade.fee_cny/TICK_VALUE, 净收益元=trade.net_cny))
    pd.DataFrame(risk_rows, columns=["模型", "决策纳秒", "方向", "持仓有利移动跳", "价差跳", "滑点跳", "费用跳", "净收益元"]).to_csv(
        OUT/"逐笔成本归因.csv", index=False, encoding="utf-8-sig")
    task_rows = []
    for path in (OUT/"checkpoints").glob("*.json"):
        record = read(path)
        task_rows.append(dict(任务=record["stem"], 耗时秒=record["elapsed"], 因子数=record["features"]))
    pd.DataFrame(task_rows).to_csv(OUT/"训练任务耗时.csv", index=False, encoding="utf-8-sig")
    family_rows = []
    for family, name in frozen["family_predictions"].items():
        r = final[final["模型"]==name].iloc[0]
        family_rows.append(dict(家族=family, 提前选定模型=name, 净收益RMSE跳=r.rmse,
                                分位数损失=r.pinball, 高分信号平均净跳数=r.tail_mean_net))
    families = pd.DataFrame(family_rows)
    policy_text = "主动策略门控均未通过，正式策略为空仓，收益0元，胜率未定义。" if frozen["policy"]=="cash" else f"正式冻结策略为{frozen['policy']}，表现见回测表。"
    execution_check = ("全部策略网格与最终回测复算一致；本轮无实际成交，多空成交分支由合成测试覆盖"
                       if audit["trades_checked_including_repeated_policies"]==0 else
                       f"{audit['trades_checked_including_repeated_policies']}条含重复规则的逐笔交易核验")
    report = f"""# 第十版：8秒净收益的LightGBM、CatBoost与小型深度模型对照

用户选择A/B对照并加入深度模型，本轮已完成11个方案×3折前推+最终重训，共44份模型。因子池不扩充、不重新搜索，目标集中为8秒双向净收益均值和10%/50%/90%分位数。{policy_text}

全部7日此前已反复研究，以下为回溯时间前推结果，`independent_unseen=false`。即使某个最终指标更好，也不把最后三日重新作为选型集。

## 实现路径与运行结果

| 步骤 | 路径 | 结果 |
| --- | --- | --- |
| 冻结实验与并行 | `research_v10/run_v10.py` | 11方案、12固定规则；CPU/GPU并行、每折独立进程、完整检查点恢复 |
| 主标签与既有因子 | `common_v10.py`、`output_v10/experiment_plan.json` | 继承147165行、400名义因子；8秒双向净收益原标签不变 |
| A/B均值及分位数模型 | `models_v10.py` | 4个LightGBM方案、3个CatBoost方案；全池及既有96因子对照 |
| 深度收益模型 | `net_v10.py` | MLP、TCN8、TCN32、GRU32；同当前全池因子，时序额外输入16项已有盘口序列 |
| 校准与回测 | `policy_v10.py` | 历史前推均值偏差、分位数残差修正；正净收益及下行分位数门槛 |
| 独立复核 | `audit_v10.py` | {audit['models_reproduced']}模型/预测复现；{execution_check} |
| 边界测试 | `test_v10.py` | 9项通过；覆盖未来剧变不影响历史拟合、纳秒报价、多空方向、风险过滤、因果卷积、实际退出隔离 |

使用`/home/pc/miniconda3/envs/quant-research-wsl/bin/python`。可见20逻辑CPU、约16GB系统内存、RTX 5060 Ti 16GB显存。固定3个CPU任务×5线程与1个GPU任务（CPU辅助2线程），BLAS单线程；不是每个任务都开满20线程。网络输入常驻GPU，批量1024，最多16轮，顺序早停后按选定轮数重训。正式保存预测统一CPU推理。任务日志见`output_v10/logs/`，总日志`train_v10.log`，耗时见`训练任务耗时.csv`。小网络及数据预处理不保证GPU使用率持续100%，并行收益不能凭利用率推断成具体倍数。

## 标签、因子与时间边界

主标签分别为做多/做空净跳数：决策t后100毫秒第一条合格报价入场，t+8秒+100毫秒第一条报价退出；实际持仓时间可因快照间隔而变化。按bid/ask成交，每边额外1跳滑点；0.1元/桶×1000桶=100元/跳。数据期交易所开仓40元、平今240元，日内往返280元。账户加收未知，当前手续费是交易所下界；滑点与延迟仍是研究假设。2秒未能入场则取消、标签为零；未能退出不能记零。{audit['labels']['label_values']}个继承标签值（包括5/8/10秒，8秒本身294330个）已按原始执行报价独立重算，未知退出{audit['labels']['unresolved_labels']}。

本轮不是凭空发明一个更容易盈利的标签，而是将研究与网络损失集中到已有8秒净收益上；不再联合优化5/10/30/60秒。树模型本来各期限单独分类或回归，因此不能把仅删去其他输出称为必然提升。

全池主方案名义400项，最终训练去常量后398项；A/B各保留96项对照。96名单直接复用第九版对应历史折，最终名单只用于15～18日训练和22～24日预测。内部早停的网络只用全池，去常量、缩放与裁剪仅由内部拟合段确定。TCN8历史为当前至7秒前，TCN32/GRU32为当前至31秒前，每秒asof取已到达值，断流重置且加入缺失/年龄。

15日训练预测16日，15～16预测17日，15～17预测18日。16日前推残差校准17日；16+17校准18日；16～18校准最后三日。17日选规则、18日核验并选模型，最终15～18重训。内部80/20顺序早停，实际标签退出与至少10秒保守间隔均早于内部验证起点。没有随机高频样本切分。

## 模型机制与这轮改进

LightGBM对收益均值用平方误差，分别对10/50/90分位数用分位数损失；CatBoost使用同一目标，分位数采用MultiQuantile。树模型分位数交叉时固定排序重排。两者都保留均值，不把乐观分位数当预期收益。网络使用均值平方误差+三分位数损失，并通过中位数加/减正间距保证有序输出。TCN扫描因果历史局部模式，GRU通过门控隐藏状态保留顺序信息，MLP是同当前因子的截面对照。

历史前推残差对均值加偏差修正，对分位数加对应残差分位数。校准只读更早日，但不保证下一日覆盖率。两侧均值总和若为正，作等量下移投影，使其满足同一市场成本下不能双侧同时正期望的约束；方向差不变。收益标签不裁尾、不人为放大利润稀有类别权重。

## 前期选型与最后三日对照

选型分数为17/18日平均“模型RMSE/训练均值常量RMSE”，加0.25倍跨日标准差，再加0.25倍平均“模型分位数损失/训练分位数常量损失”。它用于预测模型比较；正式交易另要求两日各至少5笔、各自净盈利、无未平仓。高分信号真实净收益和盈利排序另报，没有用收益误差较低替代交易有效性。

{markdown(selection_table)}

提前冻结的各家族候选如下，整体预测候选为`{frozen['overall_prediction']}`：

{markdown(families)}

所有11个方案的最后三日结果公开如下，仅作对照，不根据该表追选新赢家。RMSE和分位数损失越低越好；“相对常量改善”正数才代表优于该模型训练期确定的常量基准。

{markdown(overview)}

“历史高分门槛”是由更早前推预测的最佳侧净收益99%分位确定，然后应用于评价日；不是用最终标签挑最好1%。这些是稀疏11秒锚点的反事实标签统计，不执行持仓占用、每日停开等约束，不能累加为交易收益。取消订单仍包含在内，锚点仍可能相关。

分位数覆盖与盈利排序：

{markdown(coverage)}

理想分位数覆盖近似10%/50%/90%，但标签离散、取消为零导致并列，覆盖不要求精确等于名义值。AP应与本行盈利基准率比较；高AP、窄区间或较低RMSE单独都不能证明盈利。原始与历史校准效果见`校准前后对照.csv`。

一个具体例子：96因子CatBoost的盈利AP为{sensitivity['ap']*100:.4f}%，看似明显超过基准，但在{sensitivity['samples']}个双向稀疏样本中仅{sensitivity['positive_samples']}个净盈利；排序第一条恰好盈利。事后去掉这一个最高分样本，AP降至{sensitivity['ap_without_top_one']*100:.4f}%。前5条中仅1条盈利，平均净收益-4.44跳。该删点检查只用于展示脆弱性，不是修改评价集、建立新阈值或重新选模型；详细数值见`排序单样本敏感性.json`。

旧版同8秒锚点原始回归基线比较：

{markdown(comparison)}

旧版最终树回归使用共同60秒可开仓边界，新版使用8秒的20秒收盘边界，训练行存在小差异；原始均值比较还包含回归实现差异，不能将变化全部归因于分位数辅助目标。树模型均值和分位数分别拟合，新增分位数不会自动改善均值。

## 策略与实际回测

12条规则为预测净收益>0/0.5/1跳×是否要求预测10%分位数>-10跳×当前价差最多1/3跳。各侧先过滤收益与下行风险，再选净收益较高侧；不设3秒持续性，不用方向置信度替代盈利预期。净收益标签已扣费，不重复从预测减手续费。固定8秒退出，一次最多一手，冷却2秒，每日最多30笔，盯市亏损触及2000元停止新增但不会保证绝对损失不超2000元。收盘前20秒不新开仓。

17日共{len(grid)}条模型/规则组合，其中{int((grid['笔数']>0).sum())}条发生交易、{int((grid['净收益元']>0).sum())}条净盈利。各模型先在17日按净收益减0.25倍回撤选规则，18日核验，同规则评价最后三日。如果所有规则均零交易，保存的规则只是预先约定的确定性平局处理，不代表已找到最优交易阈值。正式策略状态：{policy_text}

{markdown(result)}

表中各模型独立回测，结果不能相加；这些是候选规则，不能把未通过前期门控的候选称为正式策略。空仓净胜率未定义。相同后三日期间持有一手净收益{benchmark['net_cny']:.0f}元，完全不操作0元；未指定账户本金/保证金，不编造收益率。逐日结果与500ms延迟/每边2跳压力结果另见CSV。压力改变成交时点、停开时间及笔数，总损失可能不单调，不能解释为滑点越大越好。

## 决策边界与下一步

本轮建议保留LightGBM全池均值+分位数作为主基线，CatBoost较深版本作为对照。最后三日CatBoost均值误差略低，LightGBM在提前选定的三家候选中分位数损失更低、高分信号标签平均损失较少，两者不存在全面胜出关系。这些差异很小，尚不足以证明稳定统计优势。深度模型没有显示足以替换树模型的收益分布或策略优势，暂不继续扩大网络或窗口。96因子虽省算力，本轮均值误差也没有超过全池。

是否采用一个模型，应同时考察预测误差、收益高分区的真实表现、可交易覆盖、回测净收益和跨日稳定性。当前数据只覆盖7日且反复研究，样本相关、稀有利润和多重选型限制仍存在。本轮结果不支持通过降低真实费用、未来最优退出或挑选获利日期改善报告。若高分样本净收益仍负，继续提高置信度只可能减少交易，不能据此声称主动盈利。

改进应围绕已冻结目标做单项消融：先确认校准与收益分布是否优于均值基线，再考虑不同退出规则并同步重做标签。不要直接把固定8秒收益标签套用到另一种退出策略；也不要在本轮最后三日上反复追调门槛。

运行与复核：

```bash
cd '/mnt/e/量化/华闻期货'
/home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v10/test_v10.py
/home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v10/run_v10.py
/home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v10/audit_v10.py
/home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v10/report_v10.py
```

重跑训练入口会核对冻结源码、输入与完整检查点，不能在原目录改参数后混用旧结果。
"""
    (ROOT/"第十版模型对照与策略报告.md").write_text(report, encoding="utf-8")
    (OUT/"策略报告.md").write_text(report, encoding="utf-8")
    print(families.to_string(index=False), flush=True)
    print(result.to_string(index=False), flush=True)
    print("第十版中文报告已生成。", flush=True)


if __name__ == "__main__":
    run()
