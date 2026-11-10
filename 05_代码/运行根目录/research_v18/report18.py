"""Report rule/model ablations without promoting a hindsight winner."""

from common18 import *
from sc_data_research import chinese_plot_style
import matplotlib.pyplot as plt


NAMES = {"cat": "原CatBoost", "gru": "原60秒GRU", "half": "固定等权组合",
         "cat_gate": "CatBoost+硬过滤", "gru_gate": "GRU+硬过滤", "half_gate": "等权+硬过滤",
         "stack_base": "仅分数线性组合", "stack_rules": "分数+规则线性组合", "tree_rules": "分数+规则浅树"}


def table(frame):
    rows = ["| " + " | ".join(frame.columns) + " |", "| " + " | ".join(["---"]*len(frame.columns)) + " |"]
    for values in frame.itertuples(index=False, name=None):
        rows.append("| " + " | ".join("不适用" if pd.isna(v) else f"{v:.5f}" if isinstance(v, float) else str(v) for v in values) + " |")
    return "\n".join(rows)


def main():
    audit = read(OUT / "audit.json")
    assert audit["passed"]
    frame = load_frame()
    for with_rules, name in ((False, "基础19列"), (True, "规则54列")):
        csv(OUT / f"输入列_{name}.csv", pd.DataFrame(dict(feature=design(frame.iloc[:1], with_rules).columns)))
    final = pd.read_csv(OUT / "预测指标_final.csv")
    strategy = pd.read_csv(OUT / "策略结果_final.csv")
    joined = final.merge(strategy[["model", "policy", "trades", "net_cny", "win_rate"]], on=["model", "policy"])
    selection = read(OUT / "frozen_selection.json")
    pairs = pd.read_csv(OUT / "规则增量配对.csv")
    chinese_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    names = ["cat", "gru", "stack_base", "stack_rules", "tree_rules"]
    x = np.arange(len(names))
    for shift, policy, color, label in ((-.18, "take2", "#317f9c", "净浮盈2跳止盈"), (.18, "take02", "#b55b48", "净浮盈0.2跳止盈")):
        g = joined[joined.policy.eq(policy)].set_index("model").loc[names]
        axes[0].bar(x+shift, g.event_ap, width=.34, color=color, label=label)
        axes[1].bar(x+shift, g.net_cny, width=.34, color=color, label=label)
    for ax in axes:
        ax.set_xticks(x, [NAMES[n].replace("线性组合", "\n线性组合").replace("浅树", "\n浅树") for n in names], fontsize=9)
        ax.legend(fontsize=9)
        ax.axhline(0, color="#333333", linewidth=.8)
    axes[0].set_title("后三日实际盈利事件AP：规则有局部增量")
    axes[0].set_ylabel("AP，不是准确率或交易胜率")
    axes[1].set_title("后三日影子策略净损益：仍未盈利")
    axes[1].set_ylabel("元/手累计，0元项无成交")
    fig.savefig(OUT / "01_融合预测与交易对照.png", dpi=160)
    plt.close(fig)
    daily = pairs[pairs.phase.ne("final")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for ax, policy in zip(axes, POLICIES):
        g = daily[daily.policy.eq(policy)]
        ax.plot(g.phase, g.base_event_ap, marker="o", color="#317f9c", label="仅分数组合")
        ax.plot(g.phase, g.rules_event_ap, marker="s", color="#b55b48", label="加入规则特征")
        ax.set_title("原退出" if policy == "take2" else "更早止盈退出")
        ax.set_ylabel("实际盈利事件AP")
        ax.legend()
    fig.suptitle("规则增量并非每天同向：22日下降，23/24日上升")
    fig.savefig(OUT / "02_规则增量逐日对照.png", dpi=160)
    plt.close(fig)
    tables = {}
    for policy in POLICIES:
        g = joined[joined.policy.eq(policy)].copy()
        g["model"] = g.model.map(NAMES)
        g = g[["model", "event_ap", "payoff_lift", "net_rmse", "trades", "net_cny"]]
        g.columns = ["方案", "盈利事件AP", "金额AP/基准", "净跳RMSE", "成交笔数", "净损益元"]
        tables[policy] = table(g)
    text = f"""# v18：盈利规则与既有模型融合实验

日期：2026-09-18。已完成12个组合模型折、72个目标头、两套实际退出标签、36组阶段回测和独立核验。

## 本轮结论

**规则作为模型输入有局部增量，直接硬过滤效果较差；尚未得到正净收益策略。**

同一原退出政策下，后三日“仅分数线性组合”与“分数+规则线性组合”的盈利事件AP由0.01238升至0.01550（相对约25.2%），金额排序提升由2.146倍升至2.655倍，净跳RMSE由2.2418降至2.2098。交易均10笔，净损益从-7,400元改善到-5,000元。这里的增量对照是同一种线性组合去掉/加入规则特征，并非超过已有最佳模型。

原CatBoost的金额排序仍为3.202倍、1笔净亏680元；原60秒GRU的盈利事件AP为0.01571、没有交易。因此不能把规则组合称为全面超过原模型。规则组合6月22日的事件AP下降，23/24日上升，尚不稳定。

更早止盈的配对下，加入规则使AP由0.01262升至0.01462（约15.9%），损益由10笔-7,200元变为6笔-2,080元；其中2笔净盈利。这只是本轮某个对照分支的结果，交易数量不同、样本很少，且它没有被早期选择规则选中，不能事后升级为已验证最佳策略。

## 如何与原模型配合

输入继续包含原CatBoost当前438因子的预测，以及原GRU逐条读取完整60秒×438因子历史后产生的预测。本轮不重新训练这两个基模型，组合层通过其时间前推预测接收历史信息；不是把GRU历史输入替换成单时点原始数据。

- 原模型对照：CatBoost、GRU、二者固定等权。
- 规则硬过滤：上述三项分别叠加状态与当前反转条件；被过滤方向不下单，不用未来标签筛选。
- 基础线性组合：19列输入，为两模型各9项成交/多空概率、盈亏幅度和净收益预测，加当前价差。
- 规则线性组合：同样的正则线性方法，扩到54列，增加历史状态、盘口压力、量价因子、规则指示及与模型分数的交互。这是主要规则增量配对。
- 规则浅树：同样54列，用180轮、深度3的CatBoost检验非线性交互；它没有在当前样本产生正净开仓预测。

完整列名见[基础19列](../../04_实验结果/v18_规则模型融合/输入列_基础19列.csv)、[规则54列](../../04_实验结果/v18_规则模型融合/输入列_规则54列.csv)。

|因子或状态|含义及使用方式|
|---|---|
|120秒平均动量|过去120秒内一秒价格变动跳数的均值，描述此前强弱|
|当日VWAP偏离|当前中间价相对已见累计成交均价的偏离，只作特征|
|180秒趋势/成本|过去价格净变化相对当前成本代理|
|30/60秒盘口不平衡偏离|当前一档买卖量不平衡相对自身历史的标准化差异|
|1秒/3秒动量|当前之前已发生的短时价格响应|
|1秒/3秒OFI|一档报价和挂单变化构成的订单流代理|
|微价格偏离|挂单量加权价格相对中间价偏离|
|一档/加权盘口不平衡|买卖挂单的方向压力代理|
|3秒增减仓比/成交量|过去持仓变化相对成交量、成交量强度|
|10秒历史波动|过去价格变化幅度；作为上下文，不预设低波动有效|
|状态与触发交互|历史偏弱/偏强条件与当前方向响应、基模型分数相乘|

多头状态为120秒平均动量、VWAP偏离、180秒趋势三者至少一项低于训练期10%分位；空头对应高于90%分位。硬过滤再要求多头当下1秒动量与OFI均非负，空头均非正。线性/浅树模型读取这些状态及原始连续值，自行学习它们是否有用，不强制所有交易符合硬过滤。

## 时间边界与标签

数据仍为SC2608七日。基模型17日预测仅由15～16日训练产生，18日仅由15～17日训练产生，最后三日仅由15～18日训练产生；原概率校准也只读更早日前推结果。规则数值阈值在每个基模型折的历史训练域重新拟合，没有直接套用v17前四天一起算出的阈值。

组合模型先用17日的前推预测及已完成标签训练，18日评价；再用17～18日重拟合后评价22～24日。训练按每会话每秒首个合格点取样，分别19,306/36,805个起点，8秒时间块等权后再按交易日平衡。全部标签退出时间早于下一折，边界留10秒；没有随机切分。

所有方案在最后三日相同的68,113个当前合格、标签可判定时点评价。实际交易遍历完整预测流，不因未来入场取消或退出标签未知而提前过滤。与v17较宽的因子完整域不同，不能用样本数量跨版本比较进步。

两套政策均为决策后8秒到期发平仓指令，净浮亏10跳止损；分别在已见净浮盈达到2跳或0.2跳时提前发平仓指令。随后仍加100ms延迟，成交可能超过8秒。0.2净跳来自整数价格跳扣除2.8跳费用，并非允许非整数报价成交。

每个组合模型分别预测多空实际净跳数、实际净盈利概率，另有两个严格8秒机会概率头。机会头只用于检查机会排序，没有把未来最优报价变成实际收益或开仓条件。实际净收益回归直接学习扣费后的退出结果，取消订单为0，手续费不会再次从预测值重复扣除。

保留多ask开/bid平、空bid开/ask平；每边额外1跳；每跳100元；开40元、平今240元；最多一手、冷却2秒、每日最多30笔、盯市亏损2000元停开。费用沿用历史交易所下界，账户加收未确认；本轮未重新联网核费。

规则因子族来自已看过后期日期的v17研究，七日也反复用于模型研发。以上时间边界只约束数值拟合和信号输入，不能消除研究者选择偏差，`independent_unseen=false`。

## 后三日配对结果

原退出（净浮盈2跳止盈）：

{tables['take2']}

更早退出（净浮盈0.2跳止盈）：

{tables['take02']}

AP为罕见正例的排序指标，不是准确率或胜率。金额AP按实际净盈亏绝对金额加权，相对基准也不是收益倍数。硬过滤的-1000000是禁入哨兵，不是收益估计，因此其RMSE不适用；被过滤方向的事件分数为0仅用于规则排序诊断。原基模型在更早止盈标签上的结果是固定分数换退出的对照，没有重新训练成该政策的概率模型。

![融合预测与交易对照](../../04_实验结果/v18_规则模型融合/01_融合预测与交易对照.png)

![逐日规则增量](../../04_实验结果/v18_规则模型融合/02_规则增量逐日对照.png)

## 早期选择与多空问题

6月18日按预先规定的金额排序选中 `{selection['model']} / {selection['policy']}`，当日提升{selection['early_payoff_lift']:.3f}倍，但3笔交易亏1,740元；该候选在最后三日10笔亏7,400元。选择在最终模型拟合前已经冻结。本轮没有足够独立验证批准交易，正式研究策略仍为空仓，所有表内成交均为影子诊断。

加入规则后，做多侧原退出事件AP由0.01073升至0.01668，但做多预测净收益仍全部为负；所有新线性组合的实际交易均为做空。已实现独立双向输出，并非把下跌统一忽略或把空头收益符号写反。不能为平衡多空数量而强制开仓。

净收益回归的正值存在明显乐观偏差：原退出的规则组合38个正净时点只有6个标签盈利，其平均预测+1.543跳、实际均值-3.768跳。更早止盈的27个正净时点有5个标签盈利，平均预测+1.626跳、实际-2.978跳。这些是重叠时点诊断，不是独立交易胜率。

回归头与盈利概率头也不一致：更早止盈的空头训练期平均盈利约1.00跳、平均亏损约6.22跳，对应粗略盈亏平衡概率约86.1%；规则组合空头概率最高约53.6%，而回归头仍能给出正净收益。固定历史幅度只是诊断近似，不能当真实条件幅度，但这个差异明确提示回归外推/跨日校准问题。逐笔预测、概率、实际收益见[经济一致性诊断](../../04_实验结果/v18_规则模型融合/成交经济一致性诊断.csv)。

## 执行风险与下一步

更早止盈增加了后三日实际盈利标签数（两侧合计494到536），但缩小了平均盈利金额；提高盈利率并不自动改善净期望。规则组合更早止盈分支默认6笔-2,080元，每边2跳滑点为5笔-3,300元，500ms延迟为6笔-2,480元，额外往返40元为6笔-2,720元。成本变化会影响止盈止损触发和日亏停开，所以交易数与损益变化不是固定线性扣款。

后续应优先沿用规则作为上下文的组合方式，并检验多空收益估计与概率/条件幅度的一致性、限制线性模型对训练域外分数的外推。机会头可以用于学习“存在机会”，但下一层必须估计特定退出政策的兑现概率和净幅度，不能用机会概率直接开仓。下一轮若改变这些决策条件，需要另建计划；本轮未依据最后三日重新调阈值或挑选赢家。

新增未参与研发的日期比继续增加当前七日模型数量更有价值。多空需分别评价AP、概率校准、正净信号、毛损益与手续费；优先确认规则增量能否跨日保持，再训练更大的时序模型。

## 归档与核验

输入哈希和阈值：[plan.json](../../04_实验结果/v18_规则模型融合/plan.json)、[状态阈值](../../04_实验结果/v18_规则模型融合/状态阈值.json)。三进程、每个任务最多5线程，复用已有GPU训练的GRU预测，不新增GPU训练。

初次L-BFGS拟合发生段错误，在独立进程复现后切换liblinear，保留原计划和[运行修订](../../04_实验结果/v18_规则模型融合/runtime_amendment.json)。随后修正评价接口对条件成交概率列的旧假设，改为直接计算相同的AP/Brier/净收益误差；没有修改已训练预测或使用结果选参。两次异常及恢复日志均保留。

独立核验{audit['quote_side_checks']}组双向报价标签，复现{audit['model_bundles']}个组合模型的{audit['prediction_rows_replayed']}行预测，重算{audit['ranking_metrics']}项排序指标，对{audit['strategy_replays']}组策略共{audit['trades_replayed']}笔成交逐笔复演。成交跨策略有重叠，不应合并成一个账户。v16/v17共{audit['protected_v16_v17_files']}个冻结文件哈希未变。

结果入口：[v18归档](../../04_实验结果/v18_规则模型融合/README.md)；代码：`05_代码/运行根目录/research_v18`；日志：`06_运行日志/v18`。
"""
    (DOC / "第十八版规则与模型融合实验报告.md").write_text(text, encoding="utf-8")
    dump(OUT / "summary.json", dict(completed=True, model_bundles=12, head_fits=72, final_samples=68113,
         baseline_policy=selection, rule_increment_pairs=pairs[pairs.phase.eq("final")].to_dict("records"),
         final_strategy_records=strategy[["model", "policy", "trades", "net_cny"]].to_dict("records"),
         profitable_strategies=int((strategy.net_cny > 0).sum()), production_policy="cash", independent_unseen=False,
         conclusion="Rule features improve paired stacking results locally; no stable or net-profitable strategy; original CatBoost retains higher monetary ranking."))
    print(DOC / "第十八版规则与模型融合实验报告.md", flush=True)


if __name__ == "__main__":
    main()
