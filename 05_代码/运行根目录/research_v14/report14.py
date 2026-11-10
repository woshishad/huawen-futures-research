"""汇总完整历史序列的配对对照、交易结果和脆弱性，不追加参数搜索。"""

from common14 import *
from sequence14 import MatrixBuilder, CHANNELS, CAPACITY
from sc_data_research import chinese_plot_style, md_table
from run12 import score_metrics
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def diagnostics(selection):
    """事后删日/删点仅量化指标脆弱性，不能改写冻结模型或入场规则。"""
    labels = load_labels()
    records, importance, economic = [], [], []
    for name in selection["selected"]:
        s = pd.read_parquet(OUT / "adjusted" / f"{name}_final.parquet")
        lab = labels.set_index("ts_ns").loc[s.ts_ns]
        net = s[["pred_long", "pred_short"]].to_numpy()
        good = (lab[["net_long", "net_short"]].to_numpy() > 0) & eligible(s).to_numpy()[:, None]
        score = np.where(good, net, -np.inf).max(axis=1)
        peak_ns = int(s.ts_ns.iloc[int(score.argmax())])
        scenarios = [("全部", np.ones(len(s), bool))]
        scenarios += [(f"去掉{day}", s.trade_date.ne(day).to_numpy()) for day in DATES[4:]]
        if np.isfinite(score).any():
            scenarios += [("去掉最高排名盈利时点", s.ts_ns.ne(peak_ns).to_numpy()),
                          ("去掉该点前后8秒", (abs(s.ts_ns - peak_ns) > 8 * 10**9).to_numpy())]
        for description, keep in scenarios:
            m = score_metrics(s[keep], labels)
            records.append(dict(model=name, scenario=description, samples=m["samples"],
                                payoff_ap=m["payoff_ap"], payoff_lift=m["payoff_ap"] / m["payoff_base"],
                                event_ap=m["event_ap"], removed_peak_ns=peak_ns))
        b = joblib.load(OUT / "models" / f"{name}_final.joblib")
        allowed = eligible(s).to_numpy()
        for side in SIDES:
            gain = float(b["components"][f"gain_{side}"]["constant"])
            loss = float(b["components"][f"loss_{side}"]["constant"])
            p = s.loc[allowed, f"p_{side}"]
            economic.append(dict(model=name, side=side, gain_ticks=gain, loss_ticks=loss,
                                 breakeven_probability=loss / (gain + loss), max_probability=float(p.max()),
                                 max_conditional_net=float((p * gain - (1 - p) * loss).max()),
                                 historical_positive=b["counts"][side]["positive"]))
        names = np.asarray(b["feature_names"])[b["selected"]]
        for head in ("fill", "profit_long", "profit_short"):
            model = b["components"][head]
            if isinstance(model, dict):
                continue
            values = np.asarray(model.feature_importances_, float)
            values /= max(float(values.sum()), 1e-12)
            for column, value in zip(names, values):
                if not value:
                    continue
                if column.startswith("lag"):
                    lag = int(column.split("_", 1)[0][3:])
                    group = "当前原始快照" if lag == 0 else "前1至30条快照" if lag <= 30 else "前31至120条快照" if lag <= 120 else "前121条及更早快照"
                else:
                    group = "当前因子与锚点"
                importance.append(dict(model=name, head=head, feature=column, group=group, share=float(value)))
    csv(OUT / "删日与单点敏感性.csv", pd.DataFrame(records))
    csv(OUT / "序列列重要性.csv", pd.DataFrame(importance))
    aggregate = pd.DataFrame(importance).groupby(["model", "head", "group"]).share.sum().reset_index()
    csv(OUT / "历史位置重要性.csv", aggregate)
    csv(OUT / "盈利概率与经济门槛.csv", pd.DataFrame(economic))
    return pd.DataFrame(records), aggregate


def plots(early, final, selection):
    """一张配对结果图、一张真实120秒输入图，窗口内部不降采样。"""
    chinese_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for kind, group in early.groupby(early.model.str.split("_").str[0]):
        means = group.groupby("seconds").payoff_lift.mean()
        axes[0].plot([0, 1, 2], means.reindex([0, 60, 120]), marker="o", label=kind)
    axes[0].axhline(1, color="black", linestyle="--", linewidth=.8)
    axes[0].set(xticks=[0, 1, 2], xticklabels=["当前截面+因子", "完整60秒", "完整120秒"],
                ylabel="金额排序AP / 随机基准", title="17/18日配对对照均值（选型区）")
    axes[0].legend(fontsize=9)
    z = final[final.phase == "final"].copy()
    axes[1].barh(z.model, z.payoff_ap / z.payoff_base, color=["#287c8e", "#587f39", "#a04c63", "#777777"])
    axes[1].axvline(1, color="black", linestyle="--", linewidth=.8)
    axes[1].set(xlabel="金额排序AP / 随机基准", title="22至24日冻结候选（回溯评价）")
    fig.suptitle("输入窗口变长不自动意味着盈利；AP不是交易胜率", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / "01_窗口与树模型对照.png", dpi=155)
    plt.close(fig)
    data = load_data()
    stream = pd.read_parquet(OUT / "stream.parquet")
    b = MatrixBuilder(stream, data)
    rows = np.flatnonzero(data.trade_date.eq(DATES[2]).to_numpy() & b.indices[120][3])
    # 固定取该日可用时点的中间位置，不按未来收益挑漂亮的示例。
    row = int(rows[len(rows) // 2])
    t = int(data.ts_ns.iloc[row])
    begin, end, _, _ = b.indices[120]
    g = stream.iloc[begin[row]:end[row] + 1]
    seconds = (g.ts_ns.to_numpy() - t) / 1e9
    volume = g.trade_volume.diff().fillna(0)
    fig, axes = plt.subplots(3, 1, figsize=(13, 7.4), sharex=True)
    axes[0].plot(seconds, g.bid_price1, label="买一", color="#277d8e", linewidth=1)
    axes[0].plot(seconds, g.ask_price1, label="卖一", color="#b6506a", linewidth=1)
    axes[0].set(ylabel="元/桶", title="逐条买卖报价：全部保留，不压成分钟均价")
    axes[0].legend(loc="upper left")
    axes[1].bar(seconds, volume, width=.35, color="#647f3a")
    axes[1].set(ylabel="相邻快照新增成交手数")
    axes[2].plot(seconds, g.open_interest - g.open_interest.iloc[0], color="#75529a")
    axes[2].set(ylabel="相对首条持仓变化", xlabel="距离预测时点的秒数，0为当前")
    for ax in axes:
        ax.axvline(-60, color="#555555", linestyle="--", linewidth=.9)
        ax.set_xlim(-120, 0)
    timestamp = pd.Timestamp(t, unit="ns", tz="UTC").tz_convert("Asia/Shanghai")
    fig.suptitle(f"真实输入示例：{timestamp.strftime('%Y-%m-%d %H:%M:%S')}，120秒内{len(g)}条快照", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / "02_完整120秒输入示例.png", dpi=155)
    plt.close(fig)
    dump(OUT / "输入示例.json", dict(ts_ns=t, date_time=str(timestamp), snapshots=len(g),
                                     first_ns=int(g.ts_ns.iloc[0]), last_ns=int(g.ts_ns.iloc[-1]), future_rows=0))


def main():
    """报告如实保留覆盖损失、训练抽锚、均值幅度和重复研究限制。"""
    selection = read(OUT / "frozen_selection.json")
    early = pd.read_csv(OUT / "早期预测指标.csv")
    final = pd.read_csv(OUT / "最终预测指标.csv")
    backtest = pd.read_csv(OUT / "最终策略回测.csv")
    coverage = pd.read_csv(OUT / "完整窗口覆盖.csv")
    sensitivity, importance = diagnostics(selection)
    economic = pd.read_csv(OUT / "盈利概率与经济门槛.csv")
    plots(early, final, selection)
    rank = pd.DataFrame(selection["rank"])
    final_table = final[final.phase == "final"].copy()
    final_table["金额AP相对基准"] = final_table.payoff_ap / final_table.payoff_base
    paired = early.pivot(index="model", columns="phase", values="payoff_lift").reset_index()
    checkpoints = [read(p) for p in (OUT / "checkpoints").glob("*.json")]
    final_rows = [r for r in checkpoints if r["id"].endswith("_final")]
    counts = coverage[coverage.seconds == 120]
    complete_rows, total = int(counts.complete_rows.sum()), int(counts.decision_rows.sum())
    new_final = final_table[final_table.model != "v11_cat_reference"]
    best_retrospective = new_final.sort_values("金额AP相对基准", ascending=False).iloc[0]
    summary = dict(completed=True, models=["LightGBM", "XGBoost", "CatBoost", "ExtraTrees"],
                   windows=[0, 60, 120], early_model_folds=24, final_model_folds=3, input_dimensions={"0":479,"60":5178,"120":9914},
                   complete_rows=complete_rows, original_rows=total, coverage=complete_rows / total,
                   selected=selection["selected"], production_policy=selection["production_policy"],
                   any_approved=bool(backtest.approved.any()), independent_unseen=False,
                   final_results=json.loads(final_table.to_json(orient="records")),
                   backtests=json.loads(backtest.to_json(orient="records")),
                   report="第十四版完整历史快照与树模型对照报告.md")
    dump(OUT / "summary.json", summary)
    # 零成交胜率没有定义，报告明确说明，不把缺失值写成0%或非法JSON。
    backtest["win_rate"] = backtest.win_rate.astype(object).where(backtest.win_rate.notna(), "无成交，不适用")
    report = f"""# 第十四版完整历史快照与树模型对照

## 1. 本轮实际完成

已按要求让模型接收当前时点及此前完整60秒/120秒的逐条快照，完成LightGBM、XGBoost、CatBoost、ExtraTrees四类树的12组配对对照。17日、18日各一折，共24个早期模型折；每种窗口只按早期结果选一候选，再训练3个最后前推模型折，总27折。使用quant-research-wsl环境，最多两进程、各六线程；未改变旧版报告、模型和费用。

冻结候选：{', '.join(selection['selected'])}。交易资格：{selection['production_policy']}。候选没有资格时的回测属于诊断，不是部署收益；空仓零收益不是主动盈利策略。

所有七日都已反复研究，independent_unseen=false。后三区间不参与本轮数值选择，不等于它们重新变成独立未见数据。下面的所有“效果最好”只在明确列出的比较口径内成立。

## 2. 每次输入究竟是什么

|输入方式|原始快照位置容量|每条输入通道|共同当前因子及锚点|名义总列数|
|---|---:|---:|---:|---:|
|当前截面基线|1|37|442|479|
|完整60秒|128|37|442|5,178|
|完整120秒|256|37|442|9,914|

每个真实快照保留32个有效原始行情字段：18个价格字段（最新价、昨结算/昨收/今开、截至当前的日高低、涨跌停、五档买价与五档卖价）；10个盘口挂单量字段；累计成交量、累计成交额、持仓量、前持仓量4个字段。准确白名单见prepared.json/raw_fields。另加5个通道：距当前秒数、相邻报价间隔、接收与行情时钟差、行情时钟缺失标记、有效位标记。

序列按lag0当前、lag1上一条依次展开。选取真实时间闭区间[t-W,t]，**不是只拿最后120行，也不把每秒均价代替所有快照**。本数据60秒最多122条，120秒最多242条；无容量溢出。空位填0并present=0，真实记录present=1。超容量必须拒绝预测，不允许静默截断。

历史来自原始有效行情流，不是从旧因子表的决策行反推，因此窗口内部不会因为旧因子的预热筛选而漏掉历史截面。

价格相对当前已知中间价转成跳数；累计成交量、成交额和持仓相对当前锚点平移。锚点同时保留，逐条历史变化不聚合、不裁剪。输入中间价只作数值锚点，绝不作为成交价。float32用于内存控制，属于有限数值精度，并非原始字节无损存储。

共用当前438个已有因子加4个锚点，使对照检验的是“逐条长历史在既有因子之外是否还有增量”。当前截面基线已经含滚动统计，不代表它完全没有历史信息。没有把438个衍生因子在每条历史快照重复展开，也没有把未来收益、盘后收盘/结算、落库时间、序号和无信息常量硬塞入模型。

![完整窗口示例](output_v14/02_完整120秒输入示例.png)

## 3. 数据覆盖和计算约束

有效五档异常、时段变化、超过5秒断流、累计量回退都会重置窗口；不能跨休市拼接。所有方案仅在60/120秒都完整的同一批时点比较：{complete_rows:,}/{total:,}，覆盖{complete_rows/total:.2%}。不完整历史保持不预测、不交易，没有由旧模型补仓，所以本轮不是旧推荐策略全覆盖收益的直接替换。

{md_table(coverage)}

训练决策锚点按接收时钟每2秒桶取第一条，不按盈利标签采样。17日模型训练18,973个锚点，18日模型30,092个，最终模型{final_rows[0]['rows']:,}个。**抽的是训练起点，不是每个窗口内部的快照**。验证逐条预测，不每2秒才预测；每个模型使用同一批训练/验证时点。输入分批展开控制内存，120秒最终训练矩阵原始float32约1.60GB，训练库仍需额外副本。

## 4. 四类树如何使用序列

|模型|机制与本轮参数|优势与限制|
|---|---|---|
|LightGBM|100棵直方图提升树，深度4、15叶、31分箱、学习率0.05|处理宽表较快；长历史可能引入冗余与过拟合|
|XGBoost|100棵直方图提升树，深度4、32分箱、L2=30|正则控制明确；宽窗口的分箱与内存成本较高|
|CatBoost|100轮对称树，深度4、32边界、L2=30|对称结构有较强约束；本轮没有额外类别字段可利用|
|ExtraTrees|120棵随机阈值树，深度8、叶子至少60样本、sqrt选列|通过随机化平均降低方差；极少盈利样本可能被平滑掉|

前三类树每轮最多抽35%列做分裂候选，ExtraTrees每节点抽sqrt列；这是树内部正则，不是在构建输入时删掉快照。仅按训练折剔除常量列。没有随机切分训练/验证，也没有把评价日用于早停。

树本身没有循环记忆，顺序由lag位置、时间差及各条行情列显式表达。能学习不同历史位置条件的组合，不等于已经学会可泛化的图形识别。

目标沿用成交概率×成交后盈利概率，并结合条件盈利/亏损金额均值计算净期望。四类树都训练成交、做多盈利、做空盈利三个分类头；盈亏幅度统一用训练历史加权均值，不额外更换幅度模型。各交易日总训练权重相等，无正例过采样。此设定使本轮12组可配对；与旧Cat的差异不止输入，因此旧Cat只列参考，不能把两者差值全归因于长窗口。

前推：15～16训练→17预测；15～17训练→18预测；15～18训练→22～24预测。训练标签实际退出与10秒隔离边界均早于预测起点。17无历史校准，18只用17前推校准，后三日只用17/18前推校准。

## 5. 早期配对结果与冻结选择

指标是金额加权AP除以金额随机基准，**不是方向准确率、不是胜率，也不是大于1就盈利**。每种窗口按两日均值减0.25倍样本标准差选模型，没有看最终三日选择赢家。

{md_table(paired)}

{md_table(rank)}

![配对对照](output_v14/01_窗口与树模型对照.png)

## 6. 最后三日预测与策略回测

{md_table(final_table[['model','samples','event_ap','payoff_ap','金额AP相对基准','max_net','positive_predictions']])}

AP只衡量排序。最高净收益预测必须大于非负经济门槛才允许下单，不能因为排名第一而接受预测亏损。当前后三日新候选中金额排序最高的是{best_retrospective['model']}，这是描述性结果，不能据此覆盖早期选择或宣称稳定最佳。

本轮实际结果没有支持“更长一定更好”：ExtraTrees完整60/120秒在17、18日金额排序都好于自身当前截面版本，但后三日整体反而低于当前截面版本。长窗口早期改善没有延续，不据早期数字宣布成功。

{md_table(backtest[['model','trades','net_cny','win_rate','mtm_drawdown','approved']])}

为什么没有交易：收益合成是p_fill×[p_profit×gain-(1-p_profit)×loss]。以下gain/loss已扣费用，来自训练数据；盈亏平衡所需条件盈利概率为loss/(gain+loss)。当前最高预测概率不足以达到该模型的经济门槛，因此没有把预测亏损的机会强行交易。这里的门槛是本轮均值幅度模型的估计，不是市场恒定真理。

{md_table(economic)}

执行仍为一手：做多ask开bid平，做空bid开ask平，每边额外1跳；0.1元/桶最小跳×1000桶=100元/手。沿用数据期交易所开仓40元、平今240元，往返280元；账户加收未知，仍为成本下界，本轮未重新联网核费。100ms延迟，2秒入场超时取消，当前/入场价差不超过3跳，收盘前20秒不新开。

净浮盈2跳或净浮亏10跳触发退出后再延迟撮合，否则决策后8秒发平仓；不是保证持仓严格8秒。平仓后冷却2秒，每日30笔，日内盯市亏2000后停后续开仓，不是硬性损失上限。17日选择0/0.5/1跳门槛、18日核验；两天各至少5笔且净收益正才获得交易资格。压力回测另见执行压力回测.csv，未为制造交易降低成本。

## 7. 稳健性及历史使用情况

{md_table(sensitivity[['model','scenario','samples','payoff_lift','event_ap']])}

上述删日/删点是事后脆弱性分析，不是删样本重新训练，不用于调整交易门控。盈利样本极少时，单个高排名盈利时点即可明显改变AP，因此必须同时看跨日一致性和净收益。

树使用历史位置的相对重要性见历史位置重要性.csv；它不是因果贡献或样本外收益证明。快照间隔不固定，“前31至120条”不能被直接称为“过去15至60秒”。

## 8. 决策建议与交付路径

先看同模型60/120秒对当前截面的配对改善是否两天方向一致，再看最终各日与删点敏感性，最后看能否覆盖费用。不要仅根据最终区间最高AP增加下注。未通过早期交易资格的方案不自动启用；当前结果只有回溯研发证据。

本轮已真正实现完整逐条长历史输入。后续需要研究的不是继续堆窗口列，而是：在固定完整输入下检验多尺度相对位置表达；改善极稀少盈利事件的条件收益校准；用新增独立交易日验证。若仍只有这七日，可作有限配对诊断，不能把持续搜索的赢家称为可实盘优势。

具体限制是：最终40,317个训练锚点中，做多盈利只有130例、做空盈利151例，而120秒输入有9,914列；重叠窗口增加的是相似样本，不是新的独立行情。再者，“上100条”的真实秒数随行情频率变化，年龄列虽然保留了信息，浅树不一定能自动学会时间对齐。下一轮可以在仍保留全部原始截面的前提下，增加明确的时间段交互，并与现有表示配对；不要为了看到交易去下调净收益门槛或手续费。

- 序列实现：research_v14/sequence14.py；测试：research_v14/test14.py。
- 模型机制及参数：research_v14/model14.py；调度/冻结/回测：research_v14/run14.py。
- 独立审计：research_v14/audit14.py；产物：output_v14/。
- 运行命令：`/home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v14/run14.py`。已有模型折按哈希检查复用，不需重复启动。
- 上轮图像因子和六规则结果：第十三版图像因子与交易信号回测报告.md。本轮不是对上轮负结果的覆盖或撤销。
"""
    (ROOT / summary["report"]).write_text(report, encoding="utf-8")
    print("完整序列报告及两张图已生成", flush=True)


if __name__ == "__main__":
    main()
