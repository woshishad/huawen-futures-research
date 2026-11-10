"""Generate archived report, charts and training logs from completed artifacts."""

from common16 import *
from sc_data_research import chinese_plot_style, md_table
import matplotlib.pyplot as plt
import json


def table(frame, columns=None):
    selected = (frame if columns is None else frame[columns]).copy()
    selected = selected.astype(object).where(selected.notna(), "未定义")
    selected = selected.rename(columns={"day":"日期", "payoff_ok":"金额排序条件", "historical_tail_ok":"历史高分条件",
        "seq_lift":"60秒GRU倍数", "tree_lift":"树基线倍数", "current_lift":"当前GRU倍数",
        "stride_seconds":"采样秒数", "side":"方向", "training_rows":"训练锚点", "profitable_samples":"盈利样本",
        "all_profit_clusters":"全部盈利片段", "captured_profit_clusters":"覆盖盈利片段", "avg_net_gain":"平均净盈利跳",
        "avg_net_loss":"平均净亏损跳", "model":"方案", "trades":"笔数", "net_cny":"净损益元",
        "gross_cny":"毛损益元", "fee_cny":"手续费元", "win_rate":"胜率", "mtm_drawdown":"盯市回撤元",
        "approved":"通过资格", "case":"诊断", "payoff_lift":"金额AP/基准", "event_ap":"盈利事件AP"})
    return md_table(selected)


def records(frame):
    return frame.astype(object).where(frame.notna(), None).to_dict("records")


def main():
    assert read(OUT / "audit.json")["status"] == "通过"
    assert read(OUT / "diagnostics_complete.json")["completed"]
    metrics = pd.read_csv(OUT / "预测指标.csv")
    final = metrics[metrics.phase == "final"].copy()
    strategies = pd.read_csv(OUT / "策略结果.csv")
    trades = strategies[strategies.phase == "final"]
    early = pd.read_csv(OUT / "早期预测指标.csv")
    sampling = pd.read_csv(OUT / "采样覆盖与盈利片段.csv")
    sample_final = sampling[sampling.phase == "final"]
    resources = pd.read_csv(OUT / "资源与耗时.csv")
    coverage = pd.read_csv(OUT / "共同域与覆盖率.csv")
    sensitivity = pd.read_csv(OUT / "敏感性诊断.csv")
    labels = pd.read_csv(OUT / "固定八秒与路径标签.csv")
    selection = read(OUT / "frozen_selection.json")
    audit = read(OUT / "audit.json")
    sampling_choice = read(OUT / "sampling_selection.json")
    quality = read(OUT / "数据质量复核.json")
    names = {"cat_s8": "CatBoost 8秒锚点", "cat_s1": "CatBoost 1秒锚点", "gru_0s": "GRU 当前全因子", "gru_60s": "GRU 60秒全因子"}
    final["方案"] = final.model.map(names)
    chinese_plot_style()
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    colors = ["#3478a0", "#299b7e", "#b66a35", "#7857a1"]
    labels_short = ["Cat 8s", "Cat 1s", "GRU 0s", "GRU 60s"]
    axes[0, 0].bar(labels_short, final.event_ap, color=colors)
    axes[0, 0].set_title("盈利事件 AP：排序指标，不是胜率")
    axes[0, 1].bar(labels_short, final.payoff_lift, color=colors)
    axes[0, 1].axhline(1, color="#444444", linestyle="--")
    axes[0, 1].set_title("金额 AP / 基准：当前截面增益集中于单片段")
    axes[1, 0].bar(labels_short, final.max_net, color=colors)
    axes[1, 0].axhline(0, color="#444444")
    axes[1, 0].set_title("最高预测净收益（跳）：三组新方案均未过零")
    axes[1, 1].bar(labels_short, final.tail_mean, color=colors)
    axes[1, 1].axhline(0, color="#444444")
    axes[1, 1].set_title("历史冻结高分门槛：逐点平均实际净跳，非组合收益")
    for ax in axes.flat:
        ax.tick_params(axis="x", labelsize=10)
    fig.suptitle("v16：密集采样与完整因子 GRU，最后三日相同 68,113 个合格时点", fontsize=14)
    fig.savefig(OUT / "01_模型与经济门槛.png", dpi=160)
    plt.close(fig)
    metric_table = final[["方案", "event_ap", "payoff_lift", "max_net", "positive_predictions", "tail_samples", "tail_mean"]].rename(columns={
        "event_ap":"盈利事件AP", "payoff_lift":"金额AP/基准", "max_net":"最高预测净跳", "positive_predictions":"正净预测点", "tail_samples":"历史高分点数", "tail_mean":"高分平均净跳"})
    compact_sensitivity = sensitivity[sensitivity.case.isin(["全部", "去掉最高排名盈利片段8秒"])][["model", "case", "payoff_lift", "event_ap"]]
    total_seconds = float(resources.elapsed_seconds.sum())
    max_gpu = float(resources.gpu_peak_gib.max())
    max_ram = float(resources.peak_rss_gib.max())
    checks = pd.DataFrame(selection["extension"]["checks"])
    text = f"""# v16：密集采样与完整438因子共享时序模型实验

日期：2026-09-18。已完成12个模型折、预测校准、简化回测、原始质量复核、固定8秒参照和独立审计。所有七日早已参与研发，`independent_unseen=false`；这是回溯前推研究，不是新的独立样本外或实盘成绩。

## 本轮结论

**更密采样增加了盈利片段覆盖，完整60秒GRU提升了最终盈利事件排序，但没有形成稳定覆盖成本的交易信号。** 早期冻结候选仍为 `{selection['candidate']}`；四个方案均未取得主动交易资格，正式研究策略仍为空仓。

后三日：每8秒锚点的CatBoost复现v15的一笔做空影子交易，净亏680元；每秒CatBoost、当前输入GRU、完整60秒GRU均无正净信号和成交。零成交没有胜率，也不能称为盈利策略。

本轮没有通过提前约定的扩展条件，因此**未训练120秒GRU和条件收益幅度扩展**，不存在已完成该两项训练的结论。条件扩展实现保留在代码中，但没有用最终三日结果重新决定启动。

## 研究问题与顺序

1. 用同438因子、同CatBoost参数、同执行标签，比较每8秒桶首条与每1秒桶首条训练锚点。两个方案都在同一完整决策流逐快照预测。
2. 按17/18日金额AP相对基准的均值减0.25倍标准差选择采样间隔。本轮冻结为 **{sampling_choice['stride']}秒**，不是预设每秒一定更好。两个采样方案仍都完成最终对照。
3. 用同一小网络结构比较当前快照与完整60秒历史；当前模型也是GRU结构，但序列长度为1，控制参数数量。二者均使用早期选定的采样间隔。
4. 只有60秒在17/18日都至少比同锚点树与当前GRU中较好的金额排序高10%，且18日历史冻结高分区平均净收益也超过树，才继续120秒及条件幅度分支。
5. 候选、门槛和扩展决定先写入文件，再拟合最终模型和计算22～24日指标。所有数据已见过的适应性研发限制仍然成立。

早期扩展检查：

{table(checks)}

选型依据是沿用的金额排序规则，不是证明该规则最好。其对稀有片段敏感，后续独立数据应同时关注校准、经济净收益和逐日一致性，不能仅以排序倍数接受模型。

## 数据、特征与因果约束

本轮重新读取原始SC2608七日数据：{quality['raw_rows']:,}行、{quality['raw_fields']}字段，重复接收时刻{quality['duplicate_receive']}、非连续竞价{quality['noncontinuous']}、连续竞价无效一档{quality['invalid_top']}、有效一档{quality['valid_top']:,}、有效五档{quality['valid_feature']:,}。市场时钟缺失{quality['clock_missing']}，累计量回退{quality['counter_backsteps']}，超过5秒间隔{quality['gaps_over_5s']:,}。报价中位间隔约{quality['median_gap_seconds']:.3f}秒；交易日与夜盘自然日区分处理。

复用冻结438因子，不用本轮未来收益增删因子。涵盖价差、一档/五档不平衡、加权压力、微价格偏离、盘口深度、历史动量、成交增量、持仓变化、盘口流、历史波动、成本与趋势交互。五档快照只提供成交方向/流量代理，不能恢复真正逐笔委托、撤单与排队。

所有比较使用v15完整120秒因子历史共同域，187,612/248,555条源决策可用。即使只输入60秒，也保留这一共同域以实现严格配对；这会排除仅够60秒的时点，本轮没有评价扩大覆盖后的效果。各日覆盖详见 `共同域与覆盖率.csv`。后三日预测69,406条，其中当前资格与标签有限的评价点68,113条；实际策略遍历完整预测，不通过事后标签合法性筛开仓。

前推为15～16→17、15～17→18、15～18→22～24。训练标签实际退出早于验证起点，另保留决策10秒隔离。GRU内层按时间80/20分割，清除跨边界标签；缩放只拟合当次训练行，早停不读取最终三日。

## 输入和模型

完整60秒输入按真实接收时间从早到晚排列，保留每条快照自身的438因子，附年龄、时间间隔和存在标记。最多128位置，真实行数依实际时间变化；填充掩码和长度进入打包序列，补位不成为虚假行情。没有用当前向量回填历史，没有用均值代替完整序列。

```text
每个真实时间点 438因子 + age/gap/present
→ 共享线性投影 441→32 + LayerNorm + GELU
→ 单层GRU 32→32
→ 多头/空头两个盈利概率
```

两组GRU均20,610个参数；输入标准化后用arcsinh平滑压缩极值，既不截成相同尾值，也不声称全量输入不会损失信息。投影压缩发生在模型内部。最多12轮，顺序内层验证早停，再按选定轮次在全部历史训练。

为隔离时序概率的增量，GRU的成交概率、做多/做空盈利及亏损幅度沿用同折同锚点CatBoost。幅度为历史条件均值，盈利概率头使用正例权重，推断前修正加权赔率，再只用更早日前推结果校准。当前与60秒严格共享该口径。

净期望为：`成交概率 × [条件盈利概率 × 平均净盈利 - (1-条件盈利概率) × 平均净亏损]`。两侧独立，不把做空净收益视为做多取负；幅度已经扣费，不重复扣费。

## 采样结果

{table(sample_final, ['stride_seconds','side','training_rows','profitable_samples','all_profit_clusters','captured_profit_clusters','avg_net_gain','avg_net_loss'])}

每秒锚点使最终训练从9,947增至67,917条，盈利样本多头29→220、空头42→272；覆盖盈利片段多头27→79、空头33→89。片段按同一时段、同方向、相邻盈利点不超过8秒合并，只是描述性分组，不等于独立交易数。

密集采样增加覆盖是真实改善，但早期两日金额排序都没有超过稀疏CatBoost。因此本轮的结论是“不能凭更多采样就假定净收益改善”，不是证明每秒采样无价值。因为时序分支跟随早期选择，**本轮没有检验每秒采样与GRU的交互效果**；也只有一个固定随机种子和小规模训练预算，不能否定所有时序模型。

## 最终预测和回测

{table(metric_table)}

历史高分门槛使用17/18日已保存的前推预测99%分位，最后三日不重新选分位。表中的高分平均净收益是逐点诊断，未应用持仓去重，不能相加成为组合收益；该门槛可以为负，本轮没有据此强制开仓。

完整60秒GRU的盈利事件AP高于当前GRU，但金额AP相对基准更低；相比每8秒CatBoost，最高预测净收益仍为负，不能把事件排序改善解释为盈利。正式交易要求更高一侧净期望超过早期冻结的非负门槛，并通过17/18日各至少5笔、均正收益、无未知退出资格检验。

{table(trades, ['model','trades','net_cny','gross_cny','fee_cny','win_rate','mtm_drawdown','approved'])}

唯一影子交易：2026-06-24约14:07:17做空，491.3卖出、491.7买回，毛亏400元、手续费280元、净亏680元，实际持仓8.1723秒。它复现已有基线，不是新发现的盈利机会。未获批方案的影子回测与正式空仓决策分开保存。

![模型与经济门槛](../../04_实验结果/v16/01_模型与经济门槛.png)

## 标签和执行口径

主标签为预先固定的净止盈2跳、净止损10跳，未触发则决策后8秒发平仓指令。多头ask开/bid平，空头bid开/ask平，每边额外1跳，100ms延迟后首条报价；一手、入场2秒超时、价差不超过3跳、收盘前20秒不新开、最多一手、冷却2秒、每日30笔，盯市亏损2000元后停止新开。

每跳0.1元/桶×1000桶=100元。沿用数据期交易所开仓40元、平今240元，往返280元；本轮未联网重新核费，账户加收未知，仍是历史交易所下界。没有中间价成交，没有未知账户资金下的虚构收益率。

本轮另外对187,612个共同域时点重新计算固定8秒退出标签，保存 `labels_fixed8_common.parquet` 及逐日双向汇总 `固定八秒与路径标签.csv`。它是独立的预测参照，不把固定退出标签和路径策略混用训练。两个口径都使用延迟后的报价，所以并不保证实际持仓严格不超过8秒。止盈触发后也可能回撤为亏损；未知退出单列，不记零利润。

## 稳健性与成本压力

{table(compact_sensitivity)}

去除片段只作事后诊断，不是修改开仓过滤或重新挑模型。`历史高分五分钟块.csv`保留固定高分门槛按时段和5分钟块的表现，没有把重叠逐点样本当独立样本做显著性声明。

`执行成本压力.csv`分别按每边2跳、500ms延迟、往返额外40元重新观察退出触发并撮合。只有基线有真实影子成交；其他模型零成交的压力结果不能当作稳健盈利证据。最大损失也不受止损阈值或日亏停开数值保证。

## 计算资源与归档

本机20逻辑CPU、WSL约15.5GiB内存、RTX5060Ti 16GB。树模型2个进程并发、每进程8线程；GRU使用CUDA、1024批量、GPU常驻因子和批量组序列。12折累计任务耗时约{total_seconds:.1f}秒（任务可重叠，不能称墙钟总耗时），记录到的单进程峰值RSS约{max_ram:.2f}GiB，GPU张量峰值约{max_gpu:.2f}GiB。GPU总驱动占用还含桌面、CUDA库等，不等于此张量峰值。

小模型和有限数据训练很快，资源利用按计算需要配置；没有为占满显存而扩大模型或无界增加实验。树并发受内存约束，GPU只启动一个训练任务避免多个分配器竞争。逐折资源与耗时见 `资源与耗时.csv`；逐轮原始损失从模型保存的训练历史导出到 `06_运行日志/v16/神经网络逐轮训练.csv`，不冒充完整终端转录。

- 代码：`05_代码/运行根目录/research_v16/`
- 结果、模型、预测、校准、交易与冻结计划：`04_实验结果/v16/`
- 本报告：`02_研究文档/v16/`
- 日志和运行摘要：`06_运行日志/v16/`

## 验证与下一步

独立审计：{audit['model_folds']}折模型、{audit['prediction_points']}个预测点复现；历史全因子取值{audit['history_factor_values']:,}项；{audit['metric_groups']}组指标和全量校准重建；{audit['label_sides']}个路径标签侧、{audit['fixed8_labels']}个固定退出标签抽检；{audit['strategy_groups']}组策略盘口复演、{audit['actual_trades']}笔真实影子成交；另有{audit['forced_test_trades']}笔强制测试成交验证双向执行，它们不是模型成绩。核对{audit['protected_old_files']}项旧冻结产物哈希。详见 `audit.json`。

本轮仍没有证实主动交易优势，建议继续保留空仓门控。优先取得未参与研发的新日期、确认账户实际成本与成交延迟。若继续研究已见七日，应先预设少量实验，并明确这不是独立检验；当前证据不支持立即扩大到120秒或更复杂收益头。正式作业可以交付这套可复现的负结果，题目没有要求必须盈利；同时声明已使用7日而非原题3～5日。

复现（完成折先核对计划和文件哈希，然后复用）：

```bash
cd '/mnt/e/量化/华闻期货/05_代码/运行根目录'
PYTHONDONTWRITEBYTECODE=1 /home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v16/test16.py
PYTHONDONTWRITEBYTECODE=1 /home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v16/run16.py
PYTHONDONTWRITEBYTECODE=1 /home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v16/study16.py
PYTHONDONTWRITEBYTECODE=1 /home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v16/audit16.py
PYTHONDONTWRITEBYTECODE=1 /home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v16/report16.py
```
"""
    report = DOC / "第十六版密集采样与完整因子GRU实验报告.md"
    report.write_text(text, encoding="utf-8")
    summary = dict(completed=True, model_folds=len(resources), factor_count=len(FEATURES),
                   selected_stride=sampling_choice["stride"], candidate=selection["candidate"],
                   extension_allowed=selection["extension"]["allowed"], production_policy=selection["production_policy"],
                   independent_unseen=False, final_metrics=records(final.drop(columns=["方案"])),
                   final_strategy=records(trades), audit=audit,
                   sum_task_seconds=total_seconds, peak_process_rss_gib=max_ram, peak_gpu_tensor_gib=max_gpu)
    dump(OUT / "summary.json", summary)
    (LOG / "运行摘要.md").write_text(f"# v16运行摘要\n\n12个模型折及诊断审计已完成。逐折耗时以结果目录的资源与耗时.csv为准，逐轮训练损失从保存模型导出。未保留首次训练的完整终端转录。\n\n早期冻结候选：{selection['candidate']}。扩展条件通过：{selection['extension']['allowed']}。\n\n正式研究策略：{selection['production_policy']}。累计任务秒数：{total_seconds:.2f}，不是墙钟总耗时。\n", encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
