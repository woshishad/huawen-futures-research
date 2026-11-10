"""Deliver causal exit rules, payoff decomposition and frozen two-day results."""
from common50 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from openpyxl import load_workbook
from openpyxl.styles import Font,PatternFill

FAMILY_NAMES={'original':'原退出','first_positive':'首次净盈利离场','target':'固定净止盈','trailing':'盈利后回撤止盈','timeout':'时间退出'}

def describe(p):
    stop='无价格止损' if p['stop'] is None else f"止损{p['stop']}"
    if p['family']=='first_positive':action='净值首次>0即平仓'
    elif p['family']=='trailing':action=f"浮盈达{p['arm']}后，较峰值回撤{p['back']}平仓"
    elif p['take'] is not None:action=f"净止盈{p['take']}"
    else:action='无止盈触发'
    return f"{action}；{stop}；最长{p['horizon']}秒"

def rounded(f):return f.to_markdown(index=False,floatfmt='.2f')

def main():
    audit=read(OUT/'audit.json');assert audit['passed'];assert read(OUT/'ideal_audit.json')['passed']
    selection=read(OUT/'selection_frozen.json');grid={p['id']:p for p in policies()}
    result=pd.read_csv(OUT/'final_results.csv');paired=pd.read_csv(OUT/'paired_78_36_results.csv')
    ranking=pd.read_csv(OUT/'training_exit_ranking.csv');internal_stress=pd.read_csv(OUT/'internal_selected_stress.csv')
    ideal=pd.read_csv(OUT/'ideal_first_profit_summary.csv');metrics=pd.read_csv(V49/'prediction_metrics.csv')
    summary=result[result.scenario.eq('base')].copy()
    summary['入场门槛']=summary.threshold.map({0:'预测净收益>0',50:'预测净收益>50元'})
    summary['退出类别']=summary.family.map(FAMILY_NAMES);summary['具体规则']=summary.policy.map(lambda k:describe(grid[k]))
    summary['胜率%']=summary.win_rate*100
    for scenario in ['slip1','latency500']:
        summary[scenario]=summary.id.map(result[result.scenario.eq(scenario)].set_index('id').net_cny)
    summary=summary[['入场门槛','退出类别','具体规则','entries_by_day','net_cny','net_per_lot','mtm_drawdown','胜率%','slip1','latency500']]
    summary.columns=['入场门槛','退出类别','具体规则','23/24日手数','净收益元','每手净收益元','浮动回撤元','胜率%','每边一跳净收益','500ms净收益']
    csv(OUT/'冻结回测中文总表.csv',summary)
    paired_summary=paired[paired.scenario.eq('base')].copy()
    paired_summary['候选点']=paired_summary.threshold.map({0:78,50:36});paired_summary['退出类别']=paired_summary.family.map(FAMILY_NAMES)
    paired_summary['具体规则']=paired_summary.policy.map(lambda k:describe(grid[k]))
    paired_summary['胜率%']=paired_summary.win_rate*100;paired_summary['打平所需胜率%']=paired_summary.break_even_win_rate*100
    paired_summary=paired_summary[['候选点','退出类别','具体规则','trades','wins','胜率%','average_win','average_loss','打平所需胜率%','net_per_lot','net_cny']]
    paired_summary.columns=['候选点','退出类别','具体规则','可成交点','最终盈利点','胜率%','平均盈利元','平均亏损元','打平所需胜率%','每点净收益元','逐点净收益合计_非账户']
    csv(OUT/'78与36点退出效果中文表.csv',paired_summary)
    daily=[];trades=[];train_daily=[]
    for r in result.itertuples():
        tag=f'{r.id}_{r.scenario}';d=pd.read_csv(OUT/'runs'/f'{tag}_daily.csv')
        d.insert(0,'threshold',r.threshold);d.insert(1,'policy',r.policy);d.insert(2,'scenario',r.scenario);daily.append(d)
        t=pd.read_parquet(OUT/'runs'/f'{tag}_trades.parquet');t.insert(0,'id',r.id);t.insert(1,'scenario',r.scenario)
        if len(t):trades.append(t)
    daily=pd.concat(daily,ignore_index=True);trades=pd.concat(trades,ignore_index=True)
    for r in ranking.itertuples():
        d=pd.read_csv(OUT/'runs'/f'{r.id}_base_daily.csv');d.insert(0,'threshold',r.threshold);d.insert(1,'policy',r.policy);train_daily.append(d)
    train_daily=pd.concat(train_daily,ignore_index=True);csv(OUT/'逐日手数净收益回撤.csv',daily)
    pairing=[]
    for r in paired.itertuples():
        t=pd.read_parquet(OUT/'paired'/f'{r.id}_{r.scenario}.parquet');t.insert(0,'id',r.id);t.insert(1,'scenario',r.scenario);pairing.append(t)
    pairing=pd.concat(pairing,ignore_index=True)
    # Explain the actual first-profit rule and the hypothetical zero-latency variant.
    rows=[]
    for threshold in [0,50]:
        real=paired[(paired.threshold==threshold)&paired.scenario.eq('base')&paired.policy.eq('first_positive_t0.01_snone_h120_anone_bnone')].iloc[0]
        imagined=ideal[ideal.threshold.eq(threshold)].iloc[0]
        for label,r in [('实际100ms下单延迟',real),('理想零平仓延迟',imagined)]:
            rows.append(dict(候选点=78 if threshold==0 else 36,平仓假设=label,可成交点=int(r.trades),最终盈利点=int(r.wins),
                胜率百分比=r.win_rate*100,平均盈利元=r.average_win,平均亏损元=r.average_loss,
                打平所需胜率百分比=r.break_even_win_rate*100,单点平均净收益元=r.net_per_lot))
    explanation=pd.DataFrame(rows);csv(OUT/'为何过半盈利仍亏损.csv',explanation)
    fig,axes=plt.subplots(1,2,figsize=(11,4.6))
    a=explanation.iloc[[0,1]].copy();x=np.arange(2)
    axes[0].bar(x-.17,a['胜率百分比'],width=.34,label='Observed win rate')
    axes[0].bar(x+.17,a['打平所需胜率百分比'],width=.34,label='Break-even win rate')
    axes[0].set_xticks(x,['100ms submission','Ideal zero exit delay']);axes[0].set(ylabel='Percent',ylim=(0,105),title='78 candidates / 70 filled, June22');axes[0].legend(fontsize=8)
    axes[1].bar(x-.17,a['平均盈利元'],width=.34,label='Mean win')
    axes[1].bar(x+.17,-a['平均亏损元'],width=.34,label='Mean loss');axes[1].axhline(0,color='black',lw=.8)
    axes[1].set_xticks(x,['100ms submission','Ideal zero exit delay']);axes[1].set(ylabel='CNY per isolated entry',title='First-positive exit, no hard stop');axes[1].legend(fontsize=8)
    fig.tight_layout();fig.savefig(OUT/'plots/win_rate_payoff.png',dpi=180);plt.close(fig)
    r=result[result.threshold.eq(50)];names=['original','first_positive','target','trailing','timeout'];x=np.arange(len(names));fig,ax=plt.subplots(figsize=(10,5))
    for j,scenario in enumerate(['base','slip1','latency500']):
        a=r[r.scenario.eq(scenario)].set_index('family').loc[names];ax.bar(x+(j-1)*.24,a.net_cny,width=.24,label=scenario)
    ax.axhline(0,color='black',lw=.8);ax.set_xticks(x,['Original','First positive','Fixed target','Trailing','Timeout']);ax.set(ylabel='Account net P&L (CNY)',title='Frozen family winners: June23-24, predicted net>50');ax.legend();fig.tight_layout();fig.savefig(OUT/'plots/frozen_exit_results.png',dpi=180);plt.close(fig)
    sheets={'说明':pd.DataFrame({'说明':[
        'v50只改变建仓后退出，冻结v49方向与收益模型；原5/8/10秒区间机会标签保留。',
        '基础模型前五天训练，最终23/24使用同一冻结模型；退出参数仅在18/22训练期前推信号选定。',
        '73组退出×2组入场，共146次训练回放；全部训练合计为负，正式策略仍为空仓。',
        '全部原始候选输入，不做120秒间隔抽样；实际账户占仓、冷却、日内停开照常执行。',
        '逐点单独开仓结果高度重叠，只用于出口比较，不等于可实现账户收益。',
        '理想零退出延迟仅解释胜率与盈亏比，无实盘成交承诺；未用于选参。',
        '实际原生bid/ask成交，开20平0，每边0.5跳，固定120元；买卖价差另外体现在成交价。',
        '报价间隔与迟到退出不按未来信息过滤；风险字段单列，压力均完整重放。',
        '所有历史日已看过；保留的原收益分数对应原退出政策，不等于新规则下校准过的预期收益。']}),
        '后两日退出比较':summary,'后两日逐日与压力':daily,'78与36点固定入场比较':paired_summary,
        '为何过半盈利仍亏损':explanation,'理想零延迟对照':ideal,'训练期146组排名':ranking.drop(columns='audit'),
        '训练期逐日成绩':train_daily,'训练选中者压力':internal_stress.drop(columns='audit'),
        '所有逐点压力结果':paired,'单独开仓逐点明细':pairing,'后两日账户逐笔':trades,
        '机会兑现分类':pd.read_csv(OUT/'opportunity_capture_counts.csv'),
        '机会兑现逐点':pd.read_csv(OUT/'opportunity_capture_details.csv',dtype={c:str for c in ['decision_ns','first_positive_ns','actual_exit_ns']}),
        '首次盈利到成交延迟':pd.read_csv(OUT/'first_profit_delay_details.csv',dtype={c:str for c in ['decision_ns','entry_ns','trigger_ns','exit_ns']}),
        '相同模型预测指标':metrics,'未改变的入场点数':pd.read_csv(OUT/'unchanged_entry_counts.csv'),
        '退出规则73组':pd.DataFrame(policies())}
    excel=OUT/'建仓后盈利兑现_退出规则与胜率盈亏比.xlsx'
    with pd.ExcelWriter(excel,engine='openpyxl') as writer:
        for name,table in sheets.items():
            table=table.copy()
            for c in table:
                if c.endswith('_ns'):table[c]=table[c].map(lambda v:str(int(v)) if pd.notna(v) else '')
            table.to_excel(writer,sheet_name=name,index=False);ws=writer.sheets[name];ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
            for cell in ws[1]:cell.fill=PatternFill('solid',fgColor='17365D');cell.font=Font(color='FFFFFF',bold=True)
            for column in ws.columns:ws.column_dimensions[column[0].column_letter].width=min(48,max(14,len(str(column[0].value))+3))
    check=load_workbook(excel,read_only=True)
    for name,t in sheets.items():assert check[name].max_row==len(t)+1
    check.close()
    configs=[dict(入场净收益门槛=c['threshold'],退出类别=FAMILY_NAMES[c['policy']['family']],规则=describe(c['policy'])) for c in selection['selected']]
    chosen=selection['diagnostic'];condition=chosen['threshold'];rule=describe(chosen['policy'])
    headline=summary[summary['入场门槛'].eq('预测净收益>50元')].drop(columns=['具体规则'])
    doc=f'''# v50：建仓后怎样把“曾经盈利”兑现为退出收益

已比较首次盈利平仓、固定净止盈、回撤止盈、时间退出四类规则，连同原策略共73组；分别用于预测净收益>0、>50元两组入场。**本轮没有找到能通过训练期准入、并在后两日盈利的退出方案。** 这不证明所有退出策略都无效，但直接反驳“只要一半以上的点曾盈利就一定能赚钱”。

## 先看这批点的实际盈亏

6月22日原78个候选有70个能成交，原36个有32个能成交。对每个点独立开仓，使用“第一次清算净值>0即提交平仓，否则120秒超时退出、不加价格止损”的最直接规则：

{rounded(explanation)}

70个可成交点中，51个曾在120秒内出现净盈利；真实100ms下单延迟之后，只有37个最终盈利。其中14次在看到正净值发出平仓指令后，成交时已经转为亏损。快照并非连续行情，100ms是最短下单延迟，实际等待下一条报价可能更长。

**即使假设零平仓延迟，把51个机会全部抓住，平均每次只赚约84元，另外19个平均亏约783元，逐点合计仍为−10,600元。** 36点组的理想对照同样亏损。这个假设只作解释，不能当真实成交，也不是所有退出策略的数学收益上限。

上述逐点合计包含互相重叠的假设持仓，不能当真实账户盈亏；其用途是固定同一批入场，单独检查出口好坏。

盈利条件是：

`每笔净期望 = 最终胜率 × 平均净盈利 − 最终败率 × 平均净亏损`。

实际首盈即走的78点组，约52.86%×98.92−47.14%×474.55=−171.43元/可成交点。按这一组平均盈亏，需要约82.74%胜率才能打平。这里用的是**最终成交胜率**，不能替换成“价格途中曾经盈利”的比例；所有均值已经扣除成本。

![胜率与盈亏比](../../04_实验结果/v50_建仓后盈利兑现策略/plots/win_rate_payoff.png)

## 比较了哪些可以实时执行的规则

每条规则只看建仓后当前及过去已知报价，不知道未来最高点：

|类别|规则|参数范围|
|---|---|---|
|首次净盈利离场|当前按相反一档清算的净值首次>0，提交平仓|无价格止损或净止损400/700/1000；最长30/60/120秒|
|固定净止盈|达到目标即提交平仓|目标180/280/480/600；止损400/700/1000；最长60/120秒|
|盈利后回撤止盈|达到启动浮盈后，记录截至当前的峰值；回撤指定金额即平仓|启动180/280/480；回撤100/200；止损700/1000；最长60/120秒|
|时间退出|没有止盈目标，达到止损或超时即退出|止损无/400/700/1000；最长30/60/120秒|
|原策略对照|净止盈600、净止损1000，最长120秒|保持v49原值|

首次净盈利在当前成本和最小跳动下通常意味着净值至少80元。移动止盈使用运行中的峰值，不是看完走势后挑最高价卖出。止盈止损金额是触发线，实际成交仍受报价跳动和延迟影响。短止损还可能在尚未出现后续盈利之前先触发；不能假设“所有将来能盈利的点都保留，只止掉将来亏损的点”。

## 训练选择、成本和仓位

最终基础预测模型仍由6月15、16、17、18、22五天训练，23/24使用同一个冻结模型；v50只换退出规则，没有新拟合模型。18日融合输入来自更早折外预测，22日融合仅用17/18折外结果；退出参数只在这两天的训练期前推信号选择。原5/8/10秒区间机会标签保留，分类准确率、类别基准和回归RMSE/R²按v49同一冻结模型列入Excel。

入场固定为收益较高侧、同侧方向概率>50%，再分别要求预测净收益>0或>50元。所有候选都进入执行流程，没有120秒间隔抽样。基础回放按100ms开平延迟，买入ask、卖出bid，每手一跳100元；开仓20元、平仓0元，每边半跳滑点，固定成本120元，价差由bid/ask另行体现。

真实账户最多一手实际或待开仓，每张开平单一手，符合不超过十手要求。平仓后冷却2秒、每天最多30笔；浮动亏损达到2000元后停止新开仓，不强制在该价格平掉已有仓位。报价缺口及迟到成交保留并报告，不按事后是否完整筛掉亏损交易。每边一跳及500ms场景均重新执行整个交易流程。

73组×2种入场共146次训练回放，18/22两日合计**全部为负**。先按两天各至少3笔筛选活跃方案，再按“较差一天收益＋0.25×两天总收益−0.25×最大单日回撤”排序；每类每组各选一套。训练准入要求两天各至少3笔且各日盈利、两种压力合计也盈利，本轮没有方案通过，正式研究决定为空仓。

训练期提前选出的全局诊断方案是净收益门槛>{condition}元、{rule}。它在后两日净亏2,000元。这个全局选择保留，不根据后两日表现换成另一套。

## 后两天冻结回测

以下为原36点对应的“预测净收益>50元”门槛在23/24的新信号，**不是把22日36个点再当后两日交易**。每个类别的具体参数均在训练期冻结，完整10组、逐日手数、逐手净收益及压力列在Excel。

{rounded(headline)}

固定净止盈480／净止损1000／最长120秒的候选，从原对照−960元改善到−460元，回撤从3580降到2780，但每边一跳−840、500ms−2360，仍然亏损。其最终胜率已经达到61.11%，平均盈利352.73元、平均亏损620元；按这个盈亏比需要约63.74%胜率才能打平。这是“超过一半最终盈利仍会亏”的第二个实际例子。

![后两日冻结结果](../../04_实验结果/v50_建仓后盈利兑现策略/plots/frozen_exit_results.png)

入场门槛>0的原退出对照是−380元；同门槛新选出的退出均未改善该对照。本轮不能宣称找到了稳定盈利的离场方法。

## 为什么没有兑现成正收益，下一步重点是什么

小盈利很容易被平仓前的报价变化吃掉；始终没转正的持仓则承担大得多的亏损。收紧止损可能减少单次损失，也会把“先回撤、后盈利”的点提前清掉。给赢家更大的目标能提高平均盈利，却会失去一部分只短暂转正的交易。这三个效果必须一起回测。

更值得下一轮研究的是建仓后的**继续持有价值**：在实际持仓的每个时刻，使用已持有时长、当前净值、至今最高浮盈/最大回撤、盘口变化以及当前方向/幅度预测，估计“继续等待相对立即退出的增量价值”。只有训练期前推标签才能拟合和选阈值；它不是识别事后那60%赢家的免费信息。当前只有少量有效持仓事件，直接训练复杂模型很容易过拟合，需要更多连续交易日及更完整的盘口数据。

提前挂限价止盈可能减少追着报价平仓的延迟，但仅凭当前快照不能证明队列成交；没有逐笔与委托队列证据前，不能把“价格碰到就全成交”的假设当作已解决。本轮理想零延迟对照也说明，仅解决延迟仍不足以消除大额亏损尾部。

## 核验与文件

已通过{audit['account_replays']}次账户独立事件回放、{audit['paired_replays']}组固定入场逐点对照、{audit['paired_fill_records']}条逐点成交及前缀因果检查，重建{audit['total_ledger_points']:,}条逐行情账本点。截掉实际平仓之后的所有行情，再计算仍得到相同退出，未用未来最高点决定卖出。固定入场比较中的时间、方向与成交集合完全一致；原策略后两日逐笔原样匹配v49。历史模型/输入哈希未变。

全部模型收敛及日期证据沿用已通过的v49核验，本轮核对五日训练模型及Ridge残差，没有引入未收敛新模型。报价缺口和迟到退出仍是实质限制；这些历史日期已反复研究，冻结回测不等于新增未见市场验证。

- [完整Excel：退出、逐日、压力、逐点兑现及预测指标](../../04_实验结果/v50_建仓后盈利兑现策略/建仓后盈利兑现_退出规则与胜率盈亏比.xlsx)
- [独立核验](../../04_实验结果/v50_建仓后盈利兑现策略/audit.json)
- [训练146组排名](../../04_实验结果/v50_建仓后盈利兑现策略/training_exit_ranking.csv)
- [候选冻结记录](../../04_实验结果/v50_建仓后盈利兑现策略/selection_frozen.json)
- [73组规则与复现代码](../../05_代码/运行根目录/research_v50/README.md)
'''
    report=DOC/'建仓后盈利兑现策略与胜率盈亏比报告.md';report.write_text(doc)
    (OUT/'README.md').write_text('# v50 建仓后盈利兑现\n\n[报告](../../02_研究文档/v50/建仓后盈利兑现策略与胜率盈亏比报告.md) · [完整Excel](建仓后盈利兑现_退出规则与胜率盈亏比.xlsx) · [核验](audit.json)\n\n73组规则×2组入场，全部训练合计亏损。尚未找到可验证盈利的退出策略。每个候选单独开仓的统计与真实账户严格区分，120秒内曾盈利不等于最终成交盈利。\n')
    (ROOT/'research_v50/README.md').write_text('''# v50 复现与口径

解释用户提出的“60%曾盈利，能否靠离场挣钱”，固定v49原始信号，仅比较建仓后规则。

Python：`/home/pc/miniconda3/envs/quant-research-wsl/bin/python`，运行时建议 `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3`。

顺序：`run50.py` → `diagnose50.py` → `ideal50.py` → `report50.py`。第一次run冻结plan，在18/22训练前推信号上选定73组×2种门槛的类别赢家，再冻结23/24回放。重跑仅复现固定实验，不允许根据测试结果改参数。所有输出写入v50，历史输入通过SHA256保护。

common50政策中的take/stop/arm/back单位为CNY，经effective转换成历史执行器所需ticks；stop=None表示无价格止损，仍有期限退出。first_positive用0.01元阈值表达严格>0，在当前100元跳动及120元成本下通常首次为80元。timeout从决策时间计；先前机会统计从入场时间计，精确差异在逐笔纳秒列中保留。

run50的paired是同一候选的独立反事实退出对照，允许互相重叠，不能累加当可实现账户收益。真实账户由simulate处理占仓、撤单、冷却和日内停开。所有账户由独立执行器和逐行情账本验证；诊断截掉平仓后行情验证前缀因果性。ideal50仅训练期解释零平仓延迟，不参与选参，不是所有策略收益上限。

model预测分数描述v49原退出，换退出没有重新训练该分数；本实验隔离退出效果，不能把分数叫做每套新退出规则的校准期望。原模型5/8/10秒区间机会标签、五日训练/两日冻结口径保留。
''')
    dump(OUT/'delivery_checks.json',dict(excel_sheets=len(sheets),excel_row_counts_checked=True,files={str(p):digest(p) for p in [report,excel,OUT/'audit.json',OUT/'ideal_audit.json']}))
    print('REPORT_DONE',report,flush=True)

if __name__=='__main__':main()
