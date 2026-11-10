"""汇总图像假设、可复现实验及负结果，区分研究候选与可部署策略。"""

from common13 import *
from rules13 import RULES
from plots13 import NAMES


def table(frame):
    """金额保留两位，低频事件指标保留六位，缺失胜率写为未定义。"""
    lines = ["| "+" | ".join(map(str,frame.columns))+" |","| "+" | ".join(["---"]*len(frame.columns))+" |"]
    for row in frame.itertuples(index=False,name=None):
        cells = ["未定义" if pd.isna(v) else f"{v:.6f}" if isinstance(v,float) else str(v) for v in row]
        lines.append("| "+" | ".join(cells)+" |")
    return "\n".join(lines)


def main():
    """只按早期冻结结果给出保留或否决结论，不从最终期选新赢家。"""
    plan = read(OUT/"plan.json")
    audit = read(OUT/"audit.json")
    selection = read(OUT/"frozen_selection.json")
    assert audit["status"]=="通过"
    prediction = pd.read_csv(OUT/"预测指标.csv")
    backtests = pd.read_csv(OUT/"策略回测.csv")
    final = prediction[(prediction.phase=="final")&(prediction.scope=="全部")].copy()
    final["金额AP相对基准"] = final.payoff_ap/final.payoff_base
    model_table = final[["model","event_ap","payoff_ap","金额AP相对基准","max_net","positive_predictions"]].copy()
    model_table.columns = ["方案","盈利事件AP","金额加权AP","金额AP/基准","最高预测净跳","正净信号数"]
    rule_table = backtests[(backtests.phase=="final")&(backtests.kind=="rule")][["strategy","trades","gross_cny","fee_cny","net_cny","win_rate","mtm_drawdown"]].copy()
    rule_table.strategy = rule_table.strategy.map(NAMES)
    rule_table.columns = ["规则","笔数","扣手续费前损益元","手续费元","净收益元","胜率","盯市最大回撤元"]
    sensitivity = pd.read_csv(OUT/"删日与局部敏感性.csv")
    sensitivity = sensitivity[sensitivity.model=="cat_event_added"]
    tail = pd.read_csv(OUT/"最高净预测点复核.csv")
    top = tail[(tail.model=="cat_event_added")&(tail["rank"]==1)].iloc[0]
    importance = pd.read_csv(OUT/"模型因子重要性.csv")
    early = importance[(importance.model=="cat_event_added")&importance.phase.isin(DATES[2:4])&importance.component.isin(["profit_long","profit_short"])]
    top_new = early[early.new_factor].groupby("feature").importance_share.mean().sort_values(ascending=False).head(6)
    factor_dictionary = pd.read_csv(OUT/"图像启发因子字典.csv").set_index("因子")
    factor_table = pd.DataFrame([dict(因子=name,早期盈利头平均重要性份额=float(value),含义=factor_dictionary.loc[name,"含义"]) for name,value in top_new.items()])
    csv(OUT/"早期新增因子使用情况.csv",factor_table)
    csv(OUT/"最终模型对照摘要.csv",model_table)
    csv(OUT/"最终规则回测摘要.csv",rule_table)
    candidate = final[final.model=="cat_event_added"].iloc[0]
    event = prediction[(prediction.model=="v11_cat")&(prediction.phase=="final")&(prediction.scope=="事件")].iloc[0]
    quiet = prediction[(prediction.model=="v11_cat")&(prediction.phase=="final")&(prediction.scope=="非事件")].iloc[0]
    report = f"""# 第十三版图像因子、事件模型与规则回测报告

## 1. 结论先行

已把七日行情图中的形态转换为26个因果因子，完成4组新模型、4个前推折，共16个模型折，并回测6条固定双向规则。使用 `quant-research-wsl` 环境，最多3进程×4线程。新因子和模型只写入 `research_v13/`、`output_v13/`，旧版结果保持不变。

**尚未发现能稳定覆盖成本的8秒交易优势。** 新因子全局CatBoost的后三日盈利事件AP小幅提高；新增因子事件CatBoost的金额AP一度显著提高，但敏感性检查显示主要由一个时点贡献。6条规则均亏损，且扣手续费前损益也已为负。没有降低费用或使用负净收益阈值制造盈利。

17/18日冻结的预测候选仍为 `{selection['prediction_candidate']}`，规则诊断候选为 `{selection['rule_candidate']}`，它们均未通过主动交易资格。获批执行策略仍是 `{selection['production_policy']}`，即空仓；这不等于主动交易盈利。

本轮形态假设来自已经看过的全部七日图像，属于适应性回溯研究；`independent_unseen=false`。后三日没有参与本轮数值选型，但不能因此重新称为未见测试集。

## 2. 从图像提出什么假设

|图像观察|对应假设|新增表达|不能据此推断|
|---|---|---|---|
|6月23日下跌阶段持仓上升|增仓行情与减仓行情的短期延续性不同|60/180秒持仓变化/真实成交量，与趋势交互|持仓增加不能单独识别新空或新多|
|6月24日价格下降时持仓下降|减仓趋势可能延续，也可能衰竭反转|减仓趋势交互、5秒与60秒持仓比例切换|减仓不意味着一定反弹|
|6月18日夜盘放量尖峰后回落|放量突破与短时反转需要分辨|最近5秒速率/更早55秒速率、此前高低突破|不能使用整个尖峰的未来最高价识别顶部|
|各日开盘附近成交更集中|开盘信号与安静时段可能不同|固定时段开盘5分钟交互、当前报价更新门|不能看到当天最终走势再决定开盘方向|
|长趋势中反复出现短回撤|分钟趋势与秒级执行并非同一问题|180秒趋势、60秒反向回撤、5秒恢复|分钟级图形不自动带来未来8秒收益|

分钟窗口是**输入历史长度**，预测和交易仍围绕决策后8秒。没有擅自把策略改成持仓数分钟、跨休市或隔夜。

## 3. 因子定义与因果约束

新增26项，使主分支名义因子从412变成438；每折只按训练数据剔除常量。全部因子定义见 `图像启发因子字典.csv`。

- 60/180秒各9项：趋势/成本、路径效率、增减仓比例、增仓趋势交互、减仓趋势交互、历史VWAP偏离、此前高点突破、此前低点突破、历史完整比例，共18项。
- 其余8项：5秒对前55秒成交突变、5/60秒持仓状态切换、5秒位移/成本、当前价格更新、静止后首次更新、开盘位移、开盘增减仓、放量与盘口压力交互。
- 成本代理=`当前价差跳数+两边滑点跳数+往返手续费跳数`，本轮为当前价差+4.8跳，只包含当时已知参数。
- 成交量和成交额从原始累计字段重新差分；已有 `volume_5s` 等字段是log1p数值，本轮不把它们误当实际手数做比例。
- 突破参照使用不含当前报价的历史最高/最低价，不是当日最终高低点；其他统计可包含当条已到达快照。
- 只在连续有效片段内累积；五档异常、超过5秒断流、累计量回退或新时段均重置。60/180秒不足时有历史占比标记，规则需要相应完整历史。
- 各交易日半途截断后重算的7项前缀检查通过；本轮另外用原始时间布尔筛选独立检查了{audit['feature_math_checks']:,}项因子数学值。全部旧412因子逐值一致，决策点仍为248,555个。

早期17/18日前推模型的盈利头中，下列新增因子有相对较多使用。这里的树重要性不是收益贡献、统计显著性或因果证明，也没有据后三日结果重新选因子：

{table(factor_table)}

## 4. 事件模型与有限对照

事件门条件固定为：本次买一或卖一价格变化，且满足“最近5秒成交速率至少前55秒两倍”“5秒绝对位移至少2跳”“已知时段开盘5分钟内”之一，同时片段历史至少30秒。没有使用实际未来盈亏定义事件。

|方案|因子|训练样本|非事件区处理|比较目的|
|---|---|---|---|---|
|v11_cat|旧412|原全局历史|原模型|只读参考|
|cat_added_all|438|全局历史|同一新全局模型|新增因子直接消融|
|cat_event_base|412|仅历史事件|旧基线|单独检验事件训练|
|cat_event_added|438|仅历史事件|旧基线|检验事件内新因子增量|
|lgb_event_added|438|仅历史事件|旧基线|同事件/因子下更换树模型|

各日事件约占完整分支决策点11%～17%，总计32,045点。最后一折事件训练样本17,918条，原全局训练样本147,761条；减少的是专家训练样本，不是评价分母。每个模型仍在相同完整决策流上评价，非事件结果逐值保持旧基线。

同样使用成交概率×成交后盈利概率与盈亏幅度分解。标签已经扣费，不重复减费。事件校准器只读更早日的事件前推结果，不用安静区概率覆盖专家，也不改变安静区旧基线的校准。

前推顺序保持15→16、15～16→17、15～17→18、15～18→22～24。训练实际退出时间和10秒隔离边界均早于预测起点。每折预处理仅拟合训练历史，不随机切分。

## 5. 六条可解释规则与策略约束

所有规则双向对称，不能因为七日总体下跌就只做空。入场前均要求当前报价事件及一档压力同向，完整条件见 `research_v13/rules13.py`：

{table(pd.DataFrame([dict(规则=NAMES[k],预设条件=v) for k,v in RULES.items()]))}

规则是方向指令，不是假装模型预计净收益为正。回测中的规则成交属于候选诊断；只有17日和18日各至少5笔、净收益都正且无未知退出，才允许启用。模型的净收益门槛0、0.5、1跳只在17日选择，18日核验。模型排名仍用17/18日金额AP相对基准均值减0.25倍样本标准差。`frozen_selection.json`先保存，再评价后三日。

执行口径未放宽：一手、多头ask开bid平、空头bid开ask平；每边额外1跳，100ms延迟、入场2秒超时取消、当前和入场价差不超过3跳、距固定收盘超过20秒。每跳0.1元/桶×1000桶=100元/手。

沿用数据期已核验的交易所开仓40元、平今240元，往返280元；真实账户加收尚未确认，所以仍是成本下界，本轮未重新联网查费率。净浮盈2跳或净浮亏10跳触发后延迟成交，否则决策后8秒发平仓指令；实际持仓可能超过8秒。平仓后冷却2秒，每日最多30笔，日内盯市亏损达到2000元后停后续开仓，这不是绝对最大损失保证。

## 6. 同口径预测结果与脆弱性

以下全部为最后三日、相同91,152个当前合格且标签有限的决策点：

{table(model_table)}

AP是排序指标，不是方向准确率或交易胜率。金额AP基准是正净收益金额占绝对盈亏金额的比例，不是1/3。新增因子全局CatBoost事件AP为0.011933，旧基线0.011005，约8.4%的相对提升；但17/18日两天都没有超过旧基线，也没有正净信号。

新增因子事件CatBoost的金额AP为{candidate.payoff_ap:.6f}，表面达到金额基准{candidate['金额AP相对基准']:.2f}倍。但这个结果不能直接当成优势：

{table(sensitivity[['omitted','rows','payoff_ap','lift']].rename(columns=dict(omitted="事后剔除对象",rows="剩余决策点",payoff_ap="金额AP",lift="金额AP/基准")))}

最高净预测点为北京时间 **{top.clock}**，方向{top.direction}，实际假设下单净收益{top.actual_net:.1f}跳，但模型预计净收益仍是{top.predicted_net:.4f}跳，成交概率约{top.p_fill:.2%}，成交后的条件预计净收益约{top.conditional_net:.2f}跳。去掉这一个时点后金额排序低于随机基准，说明本轮提升缺乏稳定性；剔除是敏感性分析，不是新训练、交易过滤或收益优化。

此外，负条件收益乘较低成交概率会更接近零，可能被排到“最不亏”的前列，但这不是正净交易优势。另以成交后条件收益作排序，事件新模型金额AP相对基准只有约1.48倍，低于旧基线约1.91倍。这是诊断，不据此临时更换最终选型指标。

事件区有{int(event.samples):,}个有效评价点，盈利方向比例{event.profit_rate:.3%}，非事件区为{quiet.profit_rate:.3%}，前者约为后者{event.profit_rate/quiet.profit_rate:.2f}倍。但事件区只覆盖594个盈利方向样本中的149个，仍有445个在非事件区；事件选择是富集，不是包揽机会，也没有消除亏损。

## 7. 实际规则回测结果

以下是六条未获批规则在22～24日的独立候选诊断，不能合并当成一个资金账户。不同规则可能交易同一时点；毛损益已经包含bid/ask价差和额外滑点，仅尚未扣手续费。

{table(rule_table)}

合计41笔是各候选规则的成交记录数，不能当作41次互相独立的新机会。全部规则扣手续费前已经亏损；不是只需少收一点手续费就能转为正收益。增仓延续仅1笔盈利20元，11笔整体仍亏6,780元；减仓衰竭反转在18日曾有2/3笔盈利，却总亏1,040元，再次说明胜率不是净收益。

所有模型按非负净收益门槛仍为零交易、净收益0元，胜率未定义；获批策略空仓收益同为0，不宣称战胜空仓或获得主动盈利。没有新增未经确认的资金/保证金假设，不虚构年化和收益率。

![规则损益与排序敏感性](output_v13/01_规则损益与排序敏感性.png)

### 一笔具体错误的复盘

6月22日09:08:28，增仓趋势延续规则判断做空。图上早盘总体下跌，但延迟后的卖出价格515.3，实际买回516.1，净止损触发后退出：成交价差亏800元，再加280元手续费，净亏1,080元。原始盘口和成交价已经独立重算，不存在“应做空却做成多”的方向错误。问题是短时反弹、实际成交成本及退出尺度，而不是看全天方向能解决的。

![实际交易局部复盘](output_v13/02_实际交易局部复盘.png)

延迟500ms、每边2跳及额外往返40元三个压力场景都按新的报价、触发和风控重撮合，规则仍全部亏损。压力参数有时减少交易数，累计亏损可能变小，不能反向挑选最赚钱的延迟假设。明细见 `成本延迟压力回测.csv`。

## 8. 审计与实现路径

|步骤|实现|结果|
|---|---|---|
|新增因子及历史截断|`features13.py`，`图像启发因子字典.csv`|26因子、7日前缀检查；248555原决策点保留|
|双向规则|`rules13.py`|6条固定规则，方向值不当作净收益预测|
|事件专家|`model13.py`|4组模型，非事件区原基线逐值一致|
|并行训练和回测|`run13.py`，`plan.json`|16个模型折、5种模型含旧参考、6条规则，共44组策略折|
|独立因子与交易核验|`audit13.py`，`audit.json`|{audit['feature_math_checks']}项因子数学检查、{audit['label_side_checks']}个标签侧、{audit['actual_candidate_trades_checked']}笔候选成交通过|
|模型和指标复算|同上|16份预测、16份校准、75组指标及44组策略折核验|
|跨日与单点敏感性|`diagnose13.py`|识别6月22日单时点驱动，不因此重新选型|
|图表及报告|`plots13.py`、`report13.py`|规则损益、局部盘口与实际成交图|

训练、规则、时间边界、因子和撮合的测试汇总由 `finalize13.py` 写入 `单元测试结果.json`。第九版{audit['old_manifests']['v9']}项、第十版{audit['old_manifests']['v10']}项、第十一版{audit['old_manifests']['v11']}项、第十二版{audit['old_manifests']['v12']}项历史产物哈希通过。旧短历史分支及完整覆盖组合没有改动，本轮不把新438因子主分支宣称为覆盖全部有效快照。

## 9. 本轮决定与后续建议

1. **保留新增因子作为候选，不宣称最佳组合。** 分钟趋势、历史高低点、增减仓切换可以提供状态描述，但当前对照没有稳定超越原方案，更没有净收益优势。
2. **否决这六条规则直接用于当前8秒交易。** 它们的真实诊断成交已经证伪“看起来顺势就能覆盖费用”的假设，不继续围绕这41笔反复调阈值。
3. **事件富集可以保留为辅助，不替代全决策流。** 约12%的评价时点含25%的盈利方向样本，但大部分盈利机会还在非事件区；同时应检查交易与事件覆盖，而不是只报更容易样本的AP。
4. **下一轮先检验评估稳定性，再增加模型。** 以逐日、逐时段、非重叠信号片段以及单笔贡献作为否决条件；区分成交后条件收益与下单整体收益，避免把低成交概率造成的“少亏”误认成交易优势。
5. **日内长趋势与8秒目标尺度不一致。** 若以后研究更长持仓，需要明确另立任务、重新制定标签和风险约束；不能在当前原题下悄悄延长到分钟级来获得更好回测。当前继续保持8秒目标。

本轮到此结束有限预算实验。没有为追求盈利而降低成本、引入未来高低点、随机切分样本或反复挑选最终日最优参数。下一次真正独立的效果判断仍需要未用于研究的新日期；账户费用确认和更准确执行数据同样重要。

## 10. 复现入口

```bash
cd '/mnt/e/量化/华闻期货'
conda activate quant-research-wsl
python research_v13/test13.py
python research_v13/run13.py
python research_v13/audit13.py
python research_v13/diagnose13.py
python research_v13/plots13.py
python research_v13/report13.py
python research_v13/finalize13.py
```

训练已经完成，`run13.py`只在计划和文件哈希一致时复用现有16个检查点。因子准备已完成，不应在已有冻结结果上随意修改源码或数据。所有新增源文件均带中文注释。
"""
    path = ROOT/"第十三版图像因子与交易信号回测报告.md"
    path.write_text(report,encoding="utf-8")
    dump(OUT/"summary.json",dict(completed=True,new_features=26,nominal_features=438,trained_models=16,
                                 rule_count=6,final_rule_trades=int(rule_table.笔数.sum()),approved=False,production_policy="cash",
                                 independent_unseen=False,prediction_candidate=selection["prediction_candidate"],
                                 evidence="事件模型金额排序提升主要依赖单个时点，六条直接规则在成本前已亏损",report=str(path.relative_to(ROOT))))
    print("第十三版报告和摘要已生成",flush=True)


if __name__=="__main__":
    main()
