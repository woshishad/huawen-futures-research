"""Chinese report and editable workbook, generated from audited results."""
from common49 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from openpyxl import load_workbook
from openpyxl.styles import Font,PatternFill,Alignment

NAMES={
 'final_selected_default':'收益融合，原退出', 'final_selected_exit_only':'收益融合，仅改退出',
 'final_selected_matched':'收益融合，退出与标签重训', 'final_selected_no_direction':'重训收益，去掉方向确认',
 'final_current_control':'当前五日模型规则对照', 'final_old_historical_control':'旧四日模型历史对照',
 'final_ridge100_net50':'Ridge100 净收益>50', 'final_ridge1000_net0':'Ridge1000 净收益>0',
 'final_tree_ev_net100':'树概率期望收益>100', 'final_tree_direct_net100':'树直接净收益>100',
 'final_gru_ev_net0':'GRU 期望收益>0'}

def table(f):return f.to_markdown(index=False,floatfmt='.2f')

def main():
    audit=read(OUT/'audit.json');assert audit['passed'];sel=read(OUT/'selection_frozen.json')
    results=pd.read_csv(OUT/'final_results.csv');metrics=pd.read_csv(OUT/'prediction_metrics.csv')
    funnel=pd.read_csv(OUT/'signal_funnel.csv');broads=pd.read_csv(OUT/'broad_pool_counts.csv')
    broad_runs=pd.read_csv(OUT/'broad_pool_training_replay.csv');convergence=pd.read_csv(OUT/'gru_convergence.csv')
    summary=results[results.scenario.eq('base')][['id','entries_by_day','trades','net_cny','net_per_lot','mtm_drawdown']].copy()
    for scenario in ['slip1','latency500']:
        summary[scenario]=summary.id.map(results[results.scenario.eq(scenario)].set_index('id').net_cny)
    summary['模型']=summary.id.map(NAMES)
    summary=summary[['模型','entries_by_day','trades','net_cny','net_per_lot','mtm_drawdown','slip1','latency500']]
    summary.columns=['模型','23/24日手数','合计手数','净收益元','每手净收益元','浮动回撤元','每边一跳净收益','500ms净收益']
    csv(OUT/'策略中文总表.csv',summary)
    daily=[];trades=[]
    for r in results.itertuples():
        stem=f'{r.id}_{r.scenario}';a=pd.read_csv(OUT/'runs'/f'{stem}_daily.csv');a.insert(0,'模型',NAMES[r.id]);a.insert(1,'场景',r.scenario);daily.append(a)
        a=pd.read_parquet(OUT/'runs'/f'{stem}_trades.parquet');a.insert(0,'model',NAMES[r.id]);a.insert(1,'scenario',r.scenario);trades.append(a)
    daily=pd.concat(daily,ignore_index=True);trades=pd.concat(trades,ignore_index=True)
    csv(OUT/'逐日手数收益回撤.csv',daily)
    path_summaries=[];horizons=[];points=[];shapes=[]
    for path in sorted((OUT/'paths').glob('*_summary.csv')):
        tag=path.name.removesuffix('_summary.csv');a=pd.read_csv(path);a.insert(0,'pool',tag);path_summaries.append(a)
        a=pd.read_csv(OUT/'paths'/f'{tag}_horizons.csv');a.insert(0,'pool',tag);horizons.append(a)
        a=pd.read_parquet(OUT/'paths'/f'{tag}_points.parquet');a.insert(0,'pool',tag);points.append(a)
        g=a[a.nonoverlap&a.filled].groupby('shape').size().reset_index(name='events');g.insert(0,'pool',tag);shapes.append(g)
    path_summaries=pd.concat(path_summaries,ignore_index=True);horizons=pd.concat(horizons,ignore_index=True)
    points=pd.concat(points,ignore_index=True);shapes=pd.concat(shapes,ignore_index=True)
    for name,f in [('形态汇总',path_summaries),('分期限路径',horizons),('形态类别',shapes)]:csv(OUT/f'{name}.csv',f)
    # Side-by-side outcome chart and excursion scatter use standard exportable figures.
    chosen=['final_current_control','final_selected_default','final_selected_exit_only','final_selected_matched','final_old_historical_control']
    x=np.arange(len(chosen));fig,ax=plt.subplots(figsize=(11,5))
    for j,scenario in enumerate(['base','slip1','latency500']):
        a=results[results.scenario.eq(scenario)].set_index('id').loc[chosen]
        ax.bar(x+(j-1)*.25,a.net_cny,width=.25,label=scenario)
    ax.axhline(0,color='black',lw=.8);ax.set_xticks(x,['Current control','Net stack default','Exit only','Matched retrain','Old historical']);ax.set_ylabel('Net P&L (CNY), June23-24');ax.legend();fig.tight_layout();fig.savefig(OUT/'plots/final_comparison.png',dpi=170);plt.close(fig)
    for tag in ['broad_argmax_net0_forward18_22','broad_argmax_amp_net0_forward18_22']:
        a=points[points.pool.eq(tag)&points.nonoverlap&points.filled&points.censored.eq(False)]
        fig,ax=plt.subplots(figsize=(7,5));scatter=ax.scatter(a.mae_cny,a.mfe_cny,c=a.peak_seconds,cmap='viridis',alpha=.75)
        fig.colorbar(scatter,ax=ax,label='Seconds to peak');ax.set(xlabel='Maximum adverse excursion (CNY)',ylabel='Maximum favorable excursion (CNY)',title=f'Complete 120s paths only (n={len(a)})')
        fig.tight_layout();fig.savefig(OUT/'plots'/f'{tag}_excursions.png',dpi=170);plt.close(fig)
    early=convergence.groupby('model').agg(selected_epoch=('chosen_epoch','first'),stopped_epoch=('epoch','max'),best_logloss=('validation_logloss','min')).reset_index()
    old_dir=pd.read_csv(WORKSPACE/'04_实验结果/v47_历史盈利复现对照/direction_metrics.csv')
    old_reg=pd.read_csv(WORKSPACE/'04_实验结果/v47_历史盈利复现对照/regression_metrics.csv')
    old_dir=old_dir[old_dir.period.eq('common_2days')&old_dir.model.str.startswith('v29')]
    old_reg=old_reg[old_reg.period.eq('common_2days')&old_reg.model.str.startswith('v29')]
    sheets={
        '阅读说明':pd.DataFrame({'说明':[
            '新模型训练15、16、17、18、22；23、24使用同一冻结模型。旧模型仅历史对照。',
            '正式研究策略为空仓；诊断候选亏损，未证明盈利改善。',
            '候选快照、间隔事件、开单、成交手数是不同口径；信号漏斗含并列分支，不能逐行相减。',
            '形态只分析训练池前推信号。18日仅训练17日折外融合，22日融合仅用17、18折外预测。',
            '宽候选池是用户追加问题后的训练诊断；未重新挑选后两日策略。',
            '长路径遇到超过2秒报价间隔即截尾；完整120秒样本少，有明显存活偏差。',
            '每手一跳100元，固定费用与滑点共120元，bid/ask价差另体现。所有阈值单位为元/手。',
            '纳秒时间作为文本导出，避免Excel丢失精度；旧模型指标来自已完成历史复现。']}),
        '后两日策略总表':summary,'逐日与压力':daily,'每个模型预测指标':metrics,'信号数量漏斗':funnel,
        '预期净收益分布':pd.read_csv(OUT/'expected_net_distribution.csv'),'宽池候选数量':broads,'宽池训练回放':broad_runs.drop(columns=['audit']),
        '实际成交减少原因':pd.read_csv(OUT/'training_execution_reasons.csv',dtype={'ts_ns':str}),
        '训练信号排名':pd.read_csv(OUT/'signal_ranking.csv').drop(columns=['audit']),
        '训练退出27组':pd.read_csv(OUT/'exit_ranking.csv').drop(columns=['audit']),
        '重训后内部准入':pd.read_csv(OUT/'internal_admission.csv').drop(columns=['audit']),
        '形态统计':path_summaries,'分期限路径':horizons,'形态类别':shapes,'候选逐点形态':points,
        '后两日逐笔成交':trades,'GRU早停证据':early,'GRU完整曲线':convergence,
        '数据质量':pd.read_csv(OUT/'data_quality.csv'),'模型日期重载审计':pd.read_csv(OUT/'model_audit.csv'),
        '旧模型历史方向指标':old_dir,'旧模型历史收益指标':old_reg}
    excel=OUT/'收益模型_信号漏斗_入场形态与止盈止损.xlsx'
    with pd.ExcelWriter(excel,engine='openpyxl') as writer:
        for name,f in sheets.items():
            f=f.copy()
            for col in f:
                if col.endswith('_ns'):f[col]=f[col].map(lambda x:str(int(x)) if pd.notna(x) else '')
            f.to_excel(writer,sheet_name=name,index=False)
            ws=writer.sheets[name];ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
            for cell in ws[1]:cell.fill=PatternFill('solid',fgColor='17365D');cell.font=Font(color='FFFFFF',bold=True)
            for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=min(44,max(14,len(str(col[0].value))+3))
    check=load_workbook(excel,read_only=True);assert len(check.sheetnames)==len(sheets)
    for name,f in sheets.items():assert check[name].max_row==len(f)+1
    check.close()
    mainrows=summary[summary['模型'].isin([NAMES[k] for k in chosen])]
    path_table=horizons[horizons.pool.eq('broad_argmax_net0_forward18_22')].drop(columns='pool').copy()
    path_table.columns=['观察秒数','可观察事件','净值中位数','净值均值','时点净盈利比例','最大浮盈中位数','最大浮亏中位数']
    counts=broads[['id','points','events20s','events120s']].copy();counts.columns=['筛选条件','快照点','20秒间隔事件','120秒间隔事件']
    report=f'''# v49：收益模型、候选点后续形态与止盈止损

更新：2026-09-23。已完成新训练、形态研究、退出选参、冻结回测和独立核验。用户指出的“候选点不应这么少”成立：之前报的是加了严格门槛后的实际成交数，不能代表方向、幅度和正预期收益筛出的全部候选点。

## 先回答：点为什么变少

在训练池 6 月 22 日，重训后的120秒收益模型有16,254个当前报价可交易的快照；多空任一侧预测净收益为正的有2,304个。按方向模型最可能的涨／跌类别取同侧，再要求该侧净收益>0，有821个点，按至少120秒的决策间隔抽样是60个事件。

本轮实际入场额外要求“收益较高侧的方向概率>50%”以及“净收益>50元”，最后只剩36个点。方向概率门槛之前，正收益点并不少。对三分类模型而言，预测涨的概率40%、平35%、跌25%时，涨已经最可能，但仍通不过50%的硬门槛。

这36个点里，12个落在已有持仓或平仓后冷却期，18个因当日浮亏达到停开线被阻止，实际成交6笔。原60秒标签候选在同日只有5个信号、4笔成交；它与退出重训后的候选不是同一个模型。

本轮新收益信号没有把波动率、机会概率或盘口投票设成额外硬门槛。当前模型规则对照另有机会概率和规则要求。追加的宽池研究如下，仅在训练期22日统计，未根据23、24日重选策略：

{table(counts)}

`argmax_net0`为涨／跌是最可能类别且同侧收益>0；`argmax_amp_net0`再要求预测同向十秒幅度折算金额超过当前全部成本；`p45`、`p50`进一步要求该方向概率>45%／50%。波动率RV反映双向波动，不能直接当成同向可兑现收益；本报告把方向幅度与RV分别统计。

18、22日前推预测合计，宽池有3,427个快照、210个120秒间隔事件；再加同向幅度覆盖成本，有98个快照、42个事件。**后续应该以候选池作为形态研究起点，再独立研究入场置信度和执行约束。** 数量变多本身不代表净收益变好：22日宽池实际17笔、净亏2,540元；加幅度后10笔、净亏1,000元。完整训练对照及压力在Excel中。

## 数据与训练边界

新模型最终使用6月15、16、17、18、22全部五个训练日；23、24日使用相同冻结模型。遵循用户本轮重新提供的五日／两日约定，v48四日／三日结果保留。旧模型只作明确标注的历史对照，未改写成五日训练。七天已经参与历史研究，不是新取得的未见测试集。

元数据211,056条，完整因子快照248,555条，515项因子均有限且与时间戳精确对应。重新检查用于执行的买卖一档行情：重复、乱序、锁盘/交叉、负深度、缺失和最小跳动检查通过。较长报价间隔保留并统计；训练标签在路径间隔>2秒或异常迟到时置为未知，决策时不能按未来路径是否完整筛点。五档因子沿用此前因果构造，原始五档文件清洗不在本轮重新生成。

前推基础模型：15—16训练→17预测；15—17训练→18预测；15—18训练→22预测。17日折外输出训练18日临时融合；17、18日折外输出训练22日融合；最终融合用17、18、22日折外输出，底层模型重训包含全部五天。训练、归一化与早停只见各折更早数据，并执行180秒输入隔离和标签结束后10秒隔离。

## 按旧模型思路改了什么

1. 当前515因子训练成交概率、成交后盈利概率和直接净收益模型；盈利概率按训练期盈利／亏损均值换算为货币期望。
2. 小GRU读取过去完整60秒的515因子快照，加入距当前时间、报价间隔和有效掩码，学习多空盈利概率。没有用未来形态构造输入。
3. Ridge融合树、GRU、当前方向/区间机会/幅度/RV，以及盘口和动量状态，输出多空政策净收益；Ridge α比较100、1000。
4. 先取预期收益较高的一侧，净收益超过阈值且同方向概率>50%才提出开仓。主实验不把机会分类概率直接当成货币收益。

保留5/8/10秒内是否达到成本门槛的区间机会标签；十秒方向是另一个任务。新增60秒或120秒、具体退出政策下的净收益辅助标签。修改退出政策后，重新构造对应净收益标签并重训，避免模型预测的收益与实际退出错位。

至少八类特征的含义：价差衡量即时交易障碍；一档及五档不平衡反映买卖深度差；加权不平衡强调近端挂单；微价格偏离反映报价压力；1/3/5秒动量描述近期方向；成交量增量表示活跃程度；持仓量变化区分增仓/减仓状态；OFI描述最优报价供需变化；RV描述波动强度；VWAP偏离描述日内相对位置。它们均来自当前或更早快照。未来MFE/MAE是研究标签，不是入场特征。

## 筛中点后面是什么形态

每个候选从100ms延迟后的真实ask买入或bid卖出开始，按相反报价计算逐点可平仓净值，扣开仓20元、平仓0元和每边半跳滑点。每手一跳100元，固定费用与滑点合计120元，买卖价差另由bid/ask体现；因此新开仓即平的亏损通常超过120元。实际成交报价落在0.1的原始跳动格点，半跳滑点作为现金成本，不伪造成格点报价。

形态统计包含最大浮盈MFE、最大浮亏MAE、首次转正时间、达到各止盈止损的先后、峰值时间、利润持续时间和从峰值回吐金额。展示全部相邻快照与至少120秒决策间隔的事件，两者都不能直接称为独立同分布样本。图里的净值轨迹是“暂不按TP/SL退出”的观察路径，实际策略仍按退出规则成交。

**为什么取120秒间隔？** 这里只是对应120秒观察窗口的去重参考，不是间隔120个快照，也不是开仓间隔要求。例如相隔0.5秒的两个信号，后续120秒路径大部分相同，直接当作两次独立机会会夸大证据。但120秒抽样也会漏掉短周期里不同的机会，无法保证统计独立，因此仅作辅助；全部候选和20秒间隔数量一并保留。退出27组的选择使用全部候选通过真实执行约束回放，没有强加120秒抽样。后续可按一次持续信号事件分组、按时间块加权，并比较多个间隔的敏感性。

宽池18、22日210个间隔事件中，196个能按入场规则成交，只有35个能连续观察到120秒；遇到>2秒行情间隔即截尾，不插值补出走势。下表每个期限的样本集合不同，不能由末端转正直接推断延长持仓有效。

{table(path_table)}

完整120秒的35个样本，最大浮盈中位数480元、最大浮亏中位数620元，峰值时间中位数约63秒；其中曾经转正者首次转正时间中位数约12.5秒。加幅度的池只有14条完整路径，最大浮盈中位数730元、最大浮亏中位数720元。**大部分路径被截尾，完整样本明显有选择偏差，不能据此认定“600止盈／1000止损”具有稳定优势。**

![宽候选池净值路径](../../04_实验结果/v49_收益筛选与入场后形态/plots/broad_argmax_net0_forward18_22_path_fan.png)

![入场后的典型形态](../../04_实验结果/v49_收益筛选与入场后形态/plots/broad_argmax_net0_forward18_22_examples.png)

典型图每个事后形态选时间最早的一个事件，避免人工挑好看的交易；形态分类是事后解释，尚未训练实时形态识别器。

## 止盈止损如何选择及实际效果

预先限定27组：净止盈200/400/600元 × 净止损400/700/1000元 × 最长30/60/120秒。只在22日训练池回放；先选择有至少3笔交易的候选，再按净收益−0.25×浮动回撤排序。因此选中是诊断排名，不代表通过正式准入，空仓对照仍有意义。

原信号下，TP200/SL1000/60秒为4笔−580元；选出的TP600/SL1000/120秒为4笔+820元。**一旦用选中的退出规则重新训练收益模型，同日变为6笔−1,920元，每边一跳−2,620元、500ms−1,920元。** 说明退出的局部改善未能稳定延续到重新学习后的入场分布。正式准入要求至少5笔且基础与两种压力净收益都为正；本轮没有通过，正式研究决定仍为空仓。

TP/SL指清算净值触发线，不是保证成交金额。净值受到100元跳动与120元固定扣费影响，例如600元止盈可能先跨到680元，1000元止损可能先跨到−1020元；延迟还会继续改变成交净值。持仓上限从决策时间计，形态观察从成交时间计，两者时钟在报告中分开。

## 冻结后的23、24日结果

所有新方案已在看后两日回测前冻结。下表旧模型为四日历史模型对照，当前模型为已有五日模型加固定规则对照；新收益模型最终包含五天。相同执行逻辑用于比较：每单一手，最多一个实际或待开仓，平仓后冷却2秒，每日最多30笔，日内浮亏达到2000元后停止新开仓。停开不是立即强平，所以总亏损或回撤可以超过2000元。

{table(mainrows)}

新方案由−2,760元改善到−960元，同时浮动回撤从2,760元升到3,580元；不能称为已经盈利或整体风险改善。去掉方向确认后亏3,820元，说明这组冻结对照里方向确认仍有价值。旧模型后三日历史+2,000元，其中22日+860元；本轮两日对照因此是+1,140元，不要混用日期。每边一跳和500ms均完整重放，成交笔数和触发点可以变化。

![后两日收益与压力](../../04_实验结果/v49_收益筛选与入场后形态/plots/final_comparison.png)

## 预测能力与收敛核验

当前五日方向模型准确率40.18%，训练多数类基准在后两日为34.80%；10秒同向幅度回归R²约0.081/0.061，RV为0.167。机会标签极度不平衡：十秒机会准确率约94.3%/94.5%与始终预测无机会的基准相同，0.5分类阈值下召回为0，不能拿高准确率证明可交易。

匹配120秒政策后的树盈利分类，多头63.39%对基准69.71%，空头63.13%对基准61.99%；GRU约60.15%/57.71%，均低于各自类别基准。选中Ridge收益回归多空RMSE约726.71/755.38元，R²约−0.158/−0.176。**收益预测的泛化能力还不足，这也是“预测正收益点很多，但真实交易仍亏”的直接证据。** 全部模型、逐日指标和任务基准列在Excel，旧8秒模型指标另列且注明历史来源，不能与十秒标签直接排名。

8个GRU训练包均完成按时间验证的patience=4早停，最终60秒版选6轮、观察到第10轮停止；120秒版选9轮、观察到第13轮停止。最终模型按选定轮数使用全部五天重新拟合。这里证明的是时间验证早停满足规则，不声称神经网络得到全局最优。Ridge使用SVD闭式求解并验证正规方程相对残差<1e−8；树模型使用预先固定的有限轮数，未产生未收敛迭代警告。

独立核验通过：{audit['model_bundles']}个模型包日期/重载检查、{audit['exact_timestamp_label_checks']}个标签方向抽查、{audit['path_endpoint_checks']:,}个路径端点、{audit['independent_replays']}次独立事件回放与{audit['ledger_points']:,}条逐行情账本点。GRU按原批次形状全量重载预测，避免改变CUDA填充批次造成微小数值差；旧模型两日逐笔成交原样匹配。历史输入哈希未变。

## 接下来应该怎样改

首先保留方向最可能类别＋同侧正预期收益的宽候选池，把方向置信度、同向幅度、RV、流动性作为分层变量，观察各层实际收益分布。不要把“>50%”“>50元”当成题目自带条件，也不要把纯双向波动当成方向幅度。对短周期预测而言，120秒兑现模型与10秒方向存在期限错位，应该分别验证。

下一轮优先补充连续完整行情与更多训练日，按整段事件估计MFE/MAE和先触达概率；在训练池前推样本中比较固定TP/SL、盈利后回撤止盈、到时仍未兑现则退出，并给出对时间段/波动水平的稳定性。样本足够后再学习持仓状态的继续持有价值。当前样本不支持把仅4笔训练收益选出的参数直接提升为正式策略。

## 文件

- [中文Excel：所有模型、信号漏斗、形态、逐笔与压力](../../04_实验结果/v49_收益筛选与入场后形态/收益模型_信号漏斗_入场形态与止盈止损.xlsx)
- [独立核验](../../04_实验结果/v49_收益筛选与入场后形态/audit.json)
- [代码与复现顺序](../../05_代码/运行根目录/research_v49/README.md)
- [训练期27组退出](../../04_实验结果/v49_收益筛选与入场后形态/exit_ranking.csv)
- [全部信号数量漏斗](../../04_实验结果/v49_收益筛选与入场后形态/signal_funnel.csv)
'''
    (DOC/'收益模型改进_候选点形态与止盈止损报告.md').write_text(report)
    short='''# 候选点为什么少：信号、事件与成交要分开

用户的判断是对的。此前“只有4笔”对应严格门槛下的训练期实际成交，不能代表模型全部候选。

22日训练前推、120秒收益模型：当前可交易快照16,254 → 任一侧预测净收益为正2,304 → 取方向最可能的涨／跌且同侧收益为正821。额外要求同侧方向概率>50%后78，净收益再要求>50元后36。36个里12个占仓/冷却、18个日内停开、6个成交。

方向是三分类，“最可能上涨”不要求上涨概率超过50%。波动率也不是同向幅度。这一轮新收益信号未对波动率设硬门槛。

18、22日宽池共3,427个快照，至少120秒决策间隔的事件210个；加同向预测幅度覆盖成本后98个快照、42个事件。已用这些更宽候选画后续净值路径，并在报告里列出可观察样本数和行情缺口。较宽池实际交易仍亏损，不能用数量替代策略质量。

120秒是与后续观察窗口对应的辅助去重间隔，不是必须等120秒才开仓。连续信号的未来路径高度重叠，但120秒抽样也会漏掉短机会；所以全部点与20秒/120秒间隔结果都保留。止盈止损选参和真实回测始终输入全部信号，不靠这个抽样限制交易。

[完整报告](收益模型改进_候选点形态与止盈止损报告.md) · [信号与形态Excel](../../04_实验结果/v49_收益筛选与入场后形态/收益模型_信号漏斗_入场形态与止盈止损.xlsx)
'''
    (DOC/'候选点为什么少.md').write_text(short)
    (OUT/'README.md').write_text('# v49 结果入口\n\n[完整报告](../../02_研究文档/v49/收益模型改进_候选点形态与止盈止损报告.md) · [候选点数量解释](../../02_研究文档/v49/候选点为什么少.md) · [完整Excel](收益模型_信号漏斗_入场形态与止盈止损.xlsx) · [核验](audit.json)\n\n五日训练、两日冻结回测；新模型−960元，仍未通过准入。宽候选池诊断只使用训练期，不重新选择后两日策略。初始未训练草稿放在 superseded_initial_draft，仅用于保存本轮接续过程，不是有效结果。\n')
    (ROOT/'research_v49/README.md').write_text('''# v49 复现

Python：`/home/pc/miniconda3/envs/quant-research-wsl/bin/python`，建议设 `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3`，小GRU使用可用CUDA。

顺序：`labels49.py`；`models49.py` 与 `neural49.py` 生成各折；`run49.py` 完成训练选择、冻结、政策匹配重训和最终回放；`funnel49.py`、`broad49.py` 做训练诊断；`paths49.py` 重建完整路径图册；`audit49.py`；`report49.py`。

最终模型缓存只作复用，不应删去冻结记录后根据后两日重选参数。初始草稿的四日划分已被用户本轮五日约定覆盖，新文件保留历史草稿。`run49.py` 选择仅使用22日，额外宽池研究发生在主实验之后、只用于训练诊断；不提升或替换冻结策略。

路径文件使用当前可执行bid/ask清算净值，未知轨迹截尾，5/8/10/30/60/120秒取当时最近且不超过2秒的已知报价。图从成交时计时，政策超时从决策时计时。纳秒时间以int64保存，Excel转字符串。非重叠字段指决策间隔至少120秒，不代表统计独立。

报告路径补充：`stack49.augmented(policy,'2026-06-18')` 产生仅在17日折外训练的融合；将18与22日拼接后调用 `paths49.study`；宽池用 `broad49.broader` 生成。所有这些支持分析仍限训练池，不产生新测试策略。

旧执行器通过函数调用复用，不运行任何历史脚本的main，不修改历史模型与结果。所有回放均通过独立执行器和逐行情现金/浮动净值核验。
''')
    dump(OUT/'delivery_checks.json',dict(excel_sheets=len(sheets),excel_rows_checked=True,report=str(DOC/'收益模型改进_候选点形态与止盈止损报告.md'),
        files={str(p):digest(p) for p in [excel,DOC/'收益模型改进_候选点形态与止盈止损报告.md',OUT/'audit.json']}))
    print('REPORT_COMPLETE',excel,flush=True)

if __name__=='__main__':main()
