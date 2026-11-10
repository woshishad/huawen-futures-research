"""交付完整因子序列的可检查示例、树模型配对结果和策略解释。"""

from common15 import *
from sequence15 import load_builder
from sc_data_research import chinese_plot_style, md_table
from run12 import score_metrics
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def input_example():
    """导出一个真实预测起点的全部历史因子，示例选择与未来盈亏无关。"""
    b = load_builder()
    candidates = np.flatnonzero(b.data.trade_date.eq(DATES[2]).to_numpy() & b.indices[120][3])
    row = int(candidates[len(candidates) // 2])
    first = int(b.indices[120][0][row])
    rows = np.arange(first, row + 1)
    example = pd.DataFrame(np.asarray(b.values[rows]), columns=FEATURES)
    example.insert(0, "距当前秒数", (b.times[row] - b.times[rows]) / 1e9)
    example.insert(0, "北京时间", pd.to_datetime(b.times[rows], utc=True).tz_convert("Asia/Shanghai").astype(str))
    example.insert(0, "ts_ns", b.times[rows])
    csv(OUT / "真实120秒全部438因子.csv", example)
    np.save(OUT / "真实120秒模型输入.npy", b.matrix([row], 120))
    schema = pd.DataFrame([dict(column=lag * len(CHANNELS) + i, lag=lag, field=field)
                           for lag in range(CAPACITY[120]) for i, field in enumerate(CHANNELS)])
    csv(OUT / "120秒展开列映射.csv", schema)
    # 热图仅为看清438因子沿时间的变化逐列缩放，不参与模型预处理。
    v = np.asarray(b.values[rows], dtype=float)
    lower, upper = np.min(v, axis=0), np.max(v, axis=0)
    colors = (v - lower) / np.maximum(upper - lower, 1e-12)
    chinese_plot_style()
    fig, ax = plt.subplots(figsize=(12.5, 6))
    ax.imshow(colors.T, origin="lower", aspect="auto", interpolation="nearest", cmap="viridis")
    ticks = np.unique(np.linspace(0, len(rows) - 1, 7).astype(int))
    ax.set_xticks(ticks, [f"{(b.times[rows[i]] - b.times[row]) / 1e9:.1f}" for i in ticks])
    ax.set(xlabel="相对预测时点的实际秒数（逐快照排列）", ylabel="完整438因子的编号（0至437）",
           title=f"真实输入：{len(rows)}条快照 × 438因子，每条均有完整向量")
    fig.text(.5, .015, "颜色为示例内逐因子缩放，仅用于画图；训练使用冻结因子原值", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .035, 1, 1))
    fig.savefig(OUT / "01_全因子时间矩阵.png", dpi=145)
    plt.close(fig)
    info = dict(decision_ns=int(b.times[row]), snapshots=len(rows), factors=438, real_shape=[len(rows), 438],
                padded_shape=[256, 441], flattened_shape=[1, 112896], first_ns=int(b.times[first]),
                historical_factor_values_preserved=True, visualization_scaling_used_in_training=False)
    dump(OUT / "输入示例.json", info)
    return info


def diagnostics(selection):
    """只做删日/删点敏感性与盈亏平衡解释，不重训或改交易条件。"""
    labels = load_labels()
    sensitivity, economic = [], []
    for name in selection["selected"]:
        s = pd.read_parquet(OUT / "adjusted" / f"{name}_final.parquet")
        lab = labels.set_index("ts_ns").loc[s.ts_ns]
        valid = eligible(s).to_numpy()
        good = (lab[["net_long", "net_short"]].to_numpy() > 0) & valid[:, None]
        ranking = np.where(good, s[["pred_long", "pred_short"]].to_numpy(), -np.inf).max(axis=1)
        peak = int(s.ts_ns.iloc[int(ranking.argmax())])
        cases = [("全部", np.ones(len(s), bool))]
        cases += [(f"去掉{day}", s.trade_date.ne(day).to_numpy()) for day in DATES[4:]]
        if np.isfinite(ranking).any():
            cases += [("去掉最高排名盈利点", s.ts_ns.ne(peak).to_numpy()),
                      ("去掉该点前后8秒", (abs(s.ts_ns - peak) > 8 * 10**9).to_numpy())]
        for case, keep in cases:
            m = score_metrics(s[keep], labels)
            sensitivity.append(dict(model=name, case=case, payoff_lift=m["payoff_ap"] / m["payoff_base"],
                                    event_ap=m["event_ap"], samples=m["samples"]))
        bundle = joblib.load(OUT / "models" / f"{name}_final.joblib")
        for side in SIDES:
            gain = bundle["components"][f"gain_{side}"]["constant"]
            loss = bundle["components"][f"loss_{side}"]["constant"]
            economic.append(dict(model=name, side=side, positive_training=bundle["counts"][side]["positive"],
                                 net_gain_ticks=gain, net_loss_ticks=loss, breakeven_probability=loss / (gain + loss),
                                 max_probability=float(s.loc[valid, f"p_{side}"].max())))
    csv(OUT / "敏感性诊断.csv", pd.DataFrame(sensitivity))
    csv(OUT / "经济门槛诊断.csv", pd.DataFrame(economic))
    return pd.DataFrame(sensitivity), pd.DataFrame(economic)


def main():
    """明确纠正上一轮输入定义，披露完整因子覆盖与计算预算变化。"""
    prepared = read(OUT / "prepared.json")
    selection = read(OUT / "frozen_selection.json")
    audit = read(OUT / "audit.json")
    early = pd.read_csv(OUT / "早期预测指标.csv")
    final = pd.read_csv(OUT / "最终预测指标.csv")
    strategy = pd.read_csv(OUT / "最终策略回测.csv")
    coverage = pd.read_csv(OUT / "完整因子窗口覆盖.csv")
    resources = pd.read_csv(OUT / "训练资源估算.csv")
    example = input_example()
    sensitivity, economic = diagnostics(selection)
    result = final[final.phase == "final"].copy()
    result["金额AP相对基准"] = result.payoff_ap / result.payoff_base
    pair = early.pivot(index="model", columns="phase", values="payoff_lift").reset_index()
    summary = dict(completed=True, factor_count=438, factors_at_every_snapshot=True, windows=[0, 60, 120],
                   dimensions=prepared["dimensions"], common_rows=prepared["common_rows"], model_folds=27,
                   selected=selection["selected"], production_policy=selection["production_policy"],
                   independent_unseen=False, results=json.loads(result.to_json(orient="records")),
                   backtests=json.loads(strategy.to_json(orient="records")), report="第十五版完整438因子历史序列报告.md")
    dump(OUT / "summary.json", summary)
    strategy["win_rate"] = strategy.win_rate.astype(object).where(strategy.win_rate.notna(), "无成交，不适用")
    report = f"""# 第十五版：每条历史快照的完整438因子序列

## 1. 对输入理解的纠正

用户要求的是预测时点t与其前60秒/120秒内**所有快照的全部因子**。第十四版只将32个原始行情字段沿历史展开，并额外附上当前438因子，未满足这一要求。本轮已独立纠正，旧结果保留但不能代表这次完整因子序列的效果。

本轮样本为X(t)=[F(t), F(t-1条), ..., F(窗口内最早快照)]，每个F均为该历史时点已经可计算的438因子。过去值直接取当时冻结的因子，不用当前值回填，不把一分钟因子均值冒充完整历史。

|输入|位置容量|每个位置内容|树输入总列数|
|---|---:|---|---:|
|当前完整因子基线|1|438因子+age/gap/present|441|
|完整60秒因子序列|128|438因子+age/gap/present|56,448|
|完整120秒因子序列|256|438因子+age/gap/present|112,896|

438指目前冻结使用的完整因子池，不是从未来结果临时选出的子集。价格、成交量、持仓、五档压力、盘口流、波动、历史统计和成本交互均包含。当前因子已经在lag0，不再仅在末尾追加一份当前向量。各时点原有长周期因子可使用更早的过去行情，这是因果输入，不是未来数据。

## 2. 看得到的真实输入

示例导出包含{example['snapshots']}个真实时点，每条438个因子；原始时间、北京时间和距当前秒数同时保留。其填充输入为256×441，展平1×112,896。

- `output_v15/真实120秒全部438因子.csv`：每行一个真实历史时点，逐列看全部因子。
- `output_v15/真实120秒模型输入.npy`：实际交给树模型的完整输入。
- `output_v15/120秒展开列映射.csv`：每列对应哪个lag、哪个因子。

![全部因子时间矩阵](output_v15/01_全因子时间矩阵.png)

图中逐因子颜色缩放只用于可视化，训练不使用该缩放。输入数值保留既有float32精度，不宣称原始字节无损。

## 3. 因果性和数据覆盖

按真实接收时间闭区间[t-W,t]选取全部行，不固定抽120/240条。历史因子未完全就绪、原始五档无效、断流超过5秒、计数回退或跨时段，窗口均中断。不会跨缺行拼接，不前填、不后填、不补零伪造真实历史；只有固定长度剩余空位为0且present=0。

相比只有原始行情的窗口，完整438因子还需要自身预热，因此相同评价域缩为{prepared['common_rows']:,}/{prepared['total_rows']:,}，覆盖{prepared['common_rows']/prepared['total_rows']:.2%}。所有模型和当前因子基线都在这个共同域比较。缺历史保持空仓，不能将覆盖外的机会悄悄算进预测。

{md_table(coverage)}

## 4. 训练和资源

四类树保持LightGBM、XGBoost、CatBoost、ExtraTrees，各比较当前、60秒、120秒；17日和18日前推共24折。每种窗口按早期金额AP相对基准均值减0.25标准差选一个候选，最后三日再训练3折，共27折。不随机切分，不把后三日用于早停/选参。

原有100轮浅提升树或120棵深度8的ExtraTrees参数复用第十四版。每个模型训练成交、做多盈利、做空盈利三个分类头，盈利/亏损幅度统一为训练历史条件均值；各交易日总训练权重相等。条件盈利头以非成交样本零权重训练，避免复制巨型子矩阵；树分箱可见全部训练期输入，绝不读取预测日输入拟合。

本轮每8秒桶取一个训练起点，**每个起点内部的60/120秒历史仍逐条保留438因子**。验证保持每条可用快照预测。采用磁盘映射和小批预测，一次只训练一个模型，模型内12线程。这是计算预算约束，不是缩减单次输入的因子或时间截面。

{md_table(resources)}

预测前向边界：15～16→17、15～17→18、15～18→22～24；实际训练标签退出与10秒隔离均早于预测起点。17日无历史校准，18日只使用17日前推，最后三日只使用17/18日前推校准。

与第十四版相比，输入表示、完整因子覆盖域、训练起点间隔均不同，因此不能直接将旧版分数差归因于某一个因素。本轮当前因子/长因子序列使用相同起点、标签和条件幅度，可作内部配对。

## 5. 早期与最终结果

金额AP/基准是排序指标，不是准确率或胜率。早期结果：

{md_table(pair)}

按早期冻结候选：{', '.join(selection['selected'])}。

{md_table(result[['model','samples','event_ap','payoff_ap','金额AP相对基准','max_net','positive_predictions']])}

本轮CatBoost在17日长窗口金额排序略高于当前因子，但18日低于当前因子；后三日同样没有改善：当前、60秒、120秒金额AP相对基准分别约3.20、1.61、1.26。完整因子输入已经实现，但不能由此宣称预测效果提升。该结论只适用于本轮模型、采样与这七日数据，不是对所有序列方法的否定。

后三日只评价早期选出的三组，不在读到最终收益后改选另一个算法。旧Cat和第十四版当前截面ExtraTrees仅按相同时间取子集作参考，并非同训练预算的严格消融。

## 6. 回测和经济含义

{md_table(strategy[['model','trades','net_cny','win_rate','mtm_drawdown','approved']])}

两个完整因子序列模型均无正净信号、无成交。当前因子CatBoost出现一个正信号，影子回测在2026-06-24 14:07:17做空，491.3卖出、491.7买回，毛损益-400元、手续费280元，净亏680元；预计净收益仅+0.1412跳。该方案早期未获批，正式执行仍为空仓，不能把这笔影子成交称为已上线策略。独立盘口复演已检查这笔成交，未发现买卖方向反写或费用错算。

正式策略门控为{selection['production_policy']}；未获批方案的成交只属诊断，零交易不能叫盈利策略。多ask开bid平、空bid开ask平，额外每边1跳；0.1元/桶×1000桶=100元/手。沿用数据期交易所开仓40元、平今240元，往返280元，账户加收未知，本轮未重新联网核费。

延迟100ms、2秒入场超时、价差≤3跳、收盘前20秒不新开、最多一手、冷却2秒、每日30笔，盯市亏2000后停新开。净止盈2/止损10跳触发后延迟成交，否则决策后8秒发平仓；不保证实际严格持仓8秒，不以mid成交。17日选择0/0.5/1跳门槛，18日必须也满足至少5笔且净收益正才能获批。

条件盈利概率的模型盈亏平衡门槛为loss/(gain+loss)，并非只要大于1/3即可覆盖交易成本：

{md_table(economic)}

## 7. 稳健性与限制

{md_table(sensitivity)}

删日/删最高排名盈利点仅为事后敏感性检查，不用于改写训练或策略。438×历史长度会形成大量相关列，而7天的独立行情仍然很少；增加重叠窗口不会创造新的独立样本。所有七日均反复研究，independent_unseen=false，不能宣称实盘或独立样本外优势。

本轮先完成用户指定的输入表示，并保持有限模型对照。后续应在相同全因子输入下比较正则强度、按时间分组的列采样及概率/收益校准，不因为最终表里某项最好就继续追逐同七日的偶然峰值。窗口更长是否有效，以配对和逐日稳定性为准，不能从输入信息更多直接推断收益更好。

## 8. 实现路径与核验

`research_v15/sequence15.py`负责完整因子窗口、缺行检查、磁盘矩阵；`model15.py`负责四类树；`run15.py`负责前推、历史选型和回测；`test15.py`专门验证每条438因子、当前值不广播、未来扰动、缺行及容量拒绝。

审计通过：历史窗口因子逐值核验{audit['full_factor_values_checked']:,}项，基础438因子源表逐值核验{audit['source_factor_values_checked']:,}项；27折输入维度/时间边界与预测抽检、全量校准、{audit['strategy_folds_checked']}组独立盘口策略复演通过。输出保存在output_v15，旧版只读。

复现命令：`/home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v15/run15.py`。已完成折按计划和文件哈希复用，不应在训练运行中重复启动。
"""
    (ROOT / summary["report"]).write_text(report, encoding="utf-8")
    print("完整438因子序列报告和真实输入示例已生成", flush=True)


if __name__ == "__main__":
    main()
