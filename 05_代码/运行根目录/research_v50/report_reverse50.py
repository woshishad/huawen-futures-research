"""Final report including the user-restored opposite-prediction protection."""
from common50 import *
from reverse50 import REV
from report50 import FAMILY_NAMES,describe,rounded
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from openpyxl import load_workbook
from openpyxl.styles import Font,PatternFill

MODE={'off':'关闭反向退出','instant':'预测反向立即退出','confirm2':'反向连续2秒再退出'}

def main():
    audit=read(REV/'audit.json');assert audit['passed'];selection=read(REV/'selection_frozen.json')
    final=pd.read_csv(REV/'final_results.csv');pairs=pd.read_csv(REV/'paired_78_36_results.csv')
    configs={c['policy']['id']:c['policy'] for c in selection['all_tests']}
    ranking=pd.read_csv(REV/'training_ranking.csv');attribution=pd.read_csv(REV/'reverse_attribution_summary.csv')
    def summary(rows):
        a=rows[rows.scenario.eq('base')].copy()
        a['入场门槛']=a.threshold.map({0:'预测净收益>0',50:'预测净收益>50元'})
        a['退出类别']=a.family.map(FAMILY_NAMES);a['反向退出']=a['mode'].map(MODE)
        a['价格与期限规则']=a.policy.map(lambda k:describe(configs[k]))
        for stress in ['slip1','latency500']:a[stress]=a.id.map(rows[rows.scenario.eq(stress)].set_index('id').net_cny)
        a['胜率%']=a.win_rate*100
        a=a[['入场门槛','退出类别','反向退出','价格与期限规则','entries_by_day','net_cny','net_per_lot','mtm_drawdown','胜率%','slip1','latency500']]
        a.columns=['入场门槛','退出类别','反向退出','价格与期限规则','23/24日手数','净收益元','每手净收益元','浮动回撤元','胜率%','每边一跳净收益','500ms净收益']
        return a
    complete=summary(final);csv(REV/'完整策略中文总表.csv',complete)
    original=complete[complete['退出类别'].eq('原退出')].drop(columns=['退出类别','价格与期限规则']).sort_values(['入场门槛','反向退出'])
    # Preserve exact entries when explaining the actual account's before/after change.
    differences=[]
    for threshold in [0,50]:
        a=final[(final.threshold==threshold)&final.family.eq('original')&final.scenario.eq('base')]
        bymode={r.mode:pd.read_parquet(REV/'runs'/f'{r.id}_base_trades.parquet') for r in a.itertuples()}
        m=bymode['off'].merge(bymode['instant'],on='decision_ns',how='outer',suffixes=('_off','_reverse'),indicator=True)
        changed=m[(m._merge.ne('both'))|m.net_cny_off.ne(m.net_cny_reverse)].copy()
        changed.insert(0,'threshold',threshold)
        changed['delta_net']=changed.net_cny_reverse.fillna(0)-changed.net_cny_off.fillna(0)
        changed['time']=pd.to_datetime(changed.decision_ns,utc=True).dt.tz_convert('Asia/Shanghai').astype(str)
        differences.append(changed)
        assert np.isclose(changed.delta_net.sum(),bymode['instant'].net_cny.sum()-bymode['off'].net_cny.sum())
    differences=pd.concat(differences,ignore_index=True);differences.to_parquet(REV/'actual_account_changed_trades.parquet',index=False)
    daily=[];trades=[];isolated=[]
    for r in final.itertuples():
        d=pd.read_csv(REV/'runs'/f'{r.id}_{r.scenario}_daily.csv');d.insert(0,'id',r.id);d.insert(1,'scenario',r.scenario);daily.append(d)
        t=pd.read_parquet(REV/'runs'/f'{r.id}_{r.scenario}_trades.parquet');t.insert(0,'id',r.id);t.insert(1,'scenario',r.scenario)
        if len(t):trades.append(t)
    daily=pd.concat(daily,ignore_index=True);trades=pd.concat(trades,ignore_index=True)
    for r in pairs.itertuples():
        a=pd.read_parquet(REV/'paired'/f'{r.id}_{r.scenario}.parquet');a.insert(0,'id',r.id);a.insert(1,'scenario',r.scenario);isolated.append(a)
    isolated=pd.concat(isolated,ignore_index=True)
    fixed=pairs[pairs.scenario.eq('base')&pairs.family.eq('original')].copy()
    fixed['候选点']=fixed.threshold.map({0:78,50:36});fixed['反向规则']=fixed['mode'].map(MODE);fixed['胜率%']=fixed.win_rate*100
    fixed=fixed[['候选点','反向规则','trades','wins','胜率%','average_win','average_loss','net_per_lot']]
    fixed.columns=['候选点','反向规则','可成交点','盈利点','胜率%','平均盈利元','平均亏损元','每点净收益元']
    csv(REV/'原78与36点反向退出比较.csv',fixed)
    metrics=pd.read_csv(V49/'prediction_metrics.csv')
    sheets={'说明':pd.DataFrame({'说明':[
        '本交付补回用户指出的价格止损+预测反向提前退出。前一阶段关闭反向只属于消融对照。',
        '原73组价格/时间规则×反向关闭/立即/连续2秒确认×2种入场，共438个训练配置。',
        '18/22内部选择，23/24同一五日训练冻结模型；全部训练合计亏损，正式决定cash。',
        '反向判据恢复v35：持多后p_down>.5，持空后p_up>.5；使用全部新预测，不仅使用开仓信号。',
        '确认要求预测间隔<=1秒、报价不过时；中断则重新计时。因而确认2秒可能不触发。',
        '价格止损、止盈和最长持仓始终有效，最先触发者提交平仓；反向触发仍有成交延迟。',
        '所有原始候选输入，无120秒间隔抽样。相同入场逐点对照可重叠，不能作为账户净收益相加。',
        '手续费与滑点固定120元，另计bid/ask价差；每边一跳、500ms均完整回放。',
        '相同最终预测模型的准确率/基准/RMSE/R²列在模型指标；没有新训练、没有换标签。',
        '所有日期已历史研究，后两天不是未见新市场；收益预测分数仍对应原退出政策。']}),
        '完整策略后两日':complete,'相同止盈止损反向对照':original,'逐日手数收益压力':daily,
        '78与36点原策略反向对照':fixed,'反向减亏与误伤统计':attribution,
        '真实账户新增与改变':differences,'全部438训练配置':ranking.drop(columns=['audit']),
        '内部选中方案压力':pd.read_csv(REV/'internal_chosen_stress.csv').drop(columns=['audit']),
        '固定入场全部压力':pairs,'固定入场逐笔':isolated,'后两日实际账户逐笔':trades,
        '反向退出逐点归因':pd.read_parquet(REV/'reverse_attribution_details.parquet'),
        '后两日退出原因':pd.read_csv(REV/'final_exit_reasons.csv'),'冻结模型预测指标':metrics,
        '阶段一首次盈利盈亏比':pd.read_csv(OUT/'为何过半盈利仍亏损.csv')}
    excel=REV/'完整退出策略_止损加预测反向_逐点与回测.xlsx'
    with pd.ExcelWriter(excel,engine='openpyxl') as writer:
        for name,table in sheets.items():
            table=table.copy()
            for c in table:
                if '_ns' in c:
                    table[c]=table[c].map(lambda v:str(int(v)) if pd.notna(v) else '')
                elif str(table[c].dtype)=='category':table[c]=table[c].astype(str)
            table.to_excel(writer,sheet_name=name,index=False);ws=writer.sheets[name];ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
            for cell in ws[1]:cell.fill=PatternFill('solid',fgColor='17365D');cell.font=Font(color='FFFFFF',bold=True)
            for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=min(48,max(15,len(str(col[0].value))+3))
    workbook=load_workbook(excel,read_only=True)
    for name,table in sheets.items():assert workbook[name].max_row==len(table)+1
    workbook.close()
    a=final[final.threshold.eq(50)&final.family.eq('original')];fig,ax=plt.subplots(figsize=(9,4.5));x=np.arange(3)
    for j,scenario in enumerate(['base','slip1','latency500']):
        values=a[a.scenario.eq(scenario)].set_index('mode').loc[['off','instant','confirm2']].net_cny
        ax.bar(x+(j-1)*.25,values,width=.25,label=scenario)
    ax.axhline(0,color='black',lw=.8);ax.set_xticks(x,['Price exits only','Opposite p>0.5','Opposite for 2s']);ax.set(ylabel='Account net P&L, CNY',title='Same TP600 / SL1000 / 120s: June23-24, entry net>50');ax.legend();fig.tight_layout();fig.savefig(REV/'plots/reversal_account_comparison.png',dpi=180);plt.close(fig)
    row=attribution[attribution.threshold.eq(0)&attribution.base_id.str.startswith('original')&attribution['mode'].eq('instant')].iloc[0]
    fig,ax=plt.subplots(figsize=(8,4));ax.bar(['Losses reduced','Later winners cut into losses','MFE/MAE risk reduced'],[row.reduced_losses,row.lost_eventual_winners,row.improved_drawdown_points],color=['#287c8e','#c85c50','#5d8c60']);ax.set(ylabel='Candidate entries',title='June22, same70 filled entries; categories may overlap');fig.tight_layout();fig.savefig(REV/'plots/reversal_help_vs_harm.png',dpi=180);plt.close(fig)
    diag=selection['diagnostic'];diag_result=final[final.threshold.eq(diag['threshold'])&final.policy.eq(diag['policy']['id'])&final.scenario.eq('base')].iloc[0]
    document=f'''# v50完整实验：价格止损＋预测反向提前退出，能否兑现盈利机会

**历史方案确实使用过“价格止损＋预测反向提前平仓”。此前73组只比较了价格与时间退出，是不完整的消融对照；本报告已经补回这层保护。** 结果是：有具体减亏效果，但也存在明显提前平掉后续赢家的情况，仍未找到通过训练准入的盈利方案。

## 补回的实时规则

恢复v35的历史逻辑：持多时新的`p_down>0.5`触发反向平仓；持空时`p_up>0.5`触发。比较第一条反向预测立即退出，以及反向连续2秒确认后退出。若预测间隔>1秒、报价过时或中间不再反向，确认重新计时。价格止损、固定/移动止盈、最长持仓均保留，谁先触发就先提交平仓，不等到硬止损才看预测。

使用持仓期间**每条新预测**，包括不满足任何入场门槛的时间点。反向预测来自当时可用的冻结模型，不用未来真实涨跌。此前v44执行器也有更严格的0.55版本；本次恢复并验证的是v35明确使用的>0.5即时/2秒确认版本。

原73组退出×关闭/立即/确认2秒×两种入场门槛，共438个训练配置。其中146个关闭反向的结果原样复用，新增292次训练回放。只在前五天内部的18/22前推信号选退出；最终基础模型仍包含15、16、17、18、22，23/24共用冻结模型。没有重新训练方向/收益模型，也没有改动5/8/10秒区间机会标签。

## 同一套止盈止损，加入反向退出的真实账户效果

以下固定净止盈600元、净止损1000元、最长120秒，单独比较反向开关。成本为原生bid/ask加固定120元，100ms开平延迟；每边一跳及500ms都是完整重放。无120秒抽样，保留实际账户一手持仓、平仓后2秒冷却、日内停开。

{rounded(original)}

预测净收益>50元这一组，立即反向退出把后两日净收益从**−960改善到−680元**，浮动回撤从3580降到3200；每边一跳−840、500ms−1600。>0元一组从−380改善到−100元。仍然未盈利，也不能把−100元当作可用优势。

2秒确认在这个相同原策略的后两日没有触发有效反向离场，所以结果与关闭一致。确认会减少短暂反向干扰，也可能错过短暂的提前离场窗口。

![同一策略反向对照](../../04_实验结果/v50_建仓后盈利兑现策略/加入预测反向提前平仓/plots/reversal_account_comparison.png)

## 一笔保护有效，但账户只改善280元的原因

>50元组出现一笔原本止损**−1220元**的交易，加入即时反向后提前平仓**+180元**，同笔改善1400元。它说明这层保护确实可能在硬止损前起作用。

但解除该笔持仓并改变日内风控路径后，账户随后多开一笔，又亏**1120元**。因此完整账户净改善只有**1400−1120=280元**。若只比较被救下的一笔，会高估最终效果。对应决策时间、开平时间和逐笔差额已写入Excel“真实账户新增与改变”。

## 对原78/36个点逐个比较，反向信号也会误伤

固定22日所有原始候选、开仓时点和方向，对每个点独立模拟；这部分允许假设持仓重叠，只用来隔离退出效果，不能作为账户收益相加：

{rounded(fixed)}

78个候选中70个能成交。立即反向退出触发53次，改善13个亏损点、降低29个点的持仓最差净值；但也把**21个原本最终盈利的持仓平成亏损**，最终盈利点从32减到11。平均亏损从约623元降到449元，同时胜率从45.71%降到15.71%。

36个候选中32个能成交，反向触发24次，改善6个亏损点，却误伤8个原本盈利点，最终盈利点从11减到3。这里“误伤”只表示与关闭反向的同入场退出相比变差，不是拿事后最高价当比较基准。

![减亏与提前平掉赢家](../../04_实验结果/v50_建仓后盈利兑现策略/加入预测反向提前平仓/plots/reversal_help_vs_harm.png)

这些结果解释了为什么方向保护不能自动保证盈利：模型预测的是短期方向，短暂预测反向不等于该持仓在后续120秒内已没有盈利机会。在22日触发即时反向的这组原策略持仓，退出时间中位数约30秒，价格退出对照约114秒。相反，后两日实际原策略只有一笔反向退出；训练期与后两日触发行为也不稳定。

## 各类退出组合及冻结选择

首次净盈利平仓、固定止盈、盈利后回撤止盈、时间退出都已与反向开关交叉比较。438个训练配置的18/22日合计仍全部为负，没有满足“两天各至少3笔且各日盈利、两种压力合计盈利”的准入要求，正式研究决定仍为空仓。

训练期选出的全局诊断为入场预期净收益>{diag['threshold']}元，{describe(diag['policy'])}，预测反向立即退出。冻结后的23/24日净收益为**{diag_result.net_cny:.0f}元**、开仓{diag_result.entries_by_day}手；不会因其他分支在后两日亏得更少就改选它。

完整19组冻结对照、逐日手数/每手净收益/浮动回撤、两种压力、预测准确率与类别基准、回归RMSE/R²均列在Excel。原模型预测指标与v49一致，未引入新模型或未收敛训练。

## 回到“有六成点曾盈利，应当能挣钱”的问题

反向退出可以减少部分大亏，但需要同时满足：该退出信号对未来亏损有识别力；没有提前切掉太多赢家；盈利金额足以覆盖亏损金额；成交延迟后仍保留利润。

此前“首次盈利就平仓”的固定入场实验，78候选里70个可成交，真实成交37胜、平均赚99元/亏475元，需要约82.7%最终胜率才能打平。理想零平仓延迟虽能抓住51个盈利点，平均只赚84元，另19个平均亏783元，仍亏。现在补回反向后，确实降低部分亏损，却未消除误伤与盈亏比问题。

更合适的后续目标是预测**继续持有相对现在平仓的价值**，结合当前净值、已持有时间、截至当前的峰值回撤和盘口变化，而不是把任何短期方向翻转都视为最终失败。需在训练期前推持仓事件中学习和校准，保留价格硬止损，并用更多完整交易日验证；当前这批数据尚不支持推荐盈利实盘方案。

## 核验与交付

新增{audit['account_replays']}次账户独立回放，另复用146次关闭反向的训练回放；{audit['paired_replays']}组固定入场压力对照。核验{audit['prefix_checks']}次截断未来行情/预测后的退出不变性、{audit['causal_opposite_probability_checks']}个反向概率与提交时间、{audit['total_ledger_points']:,}条逐行情账本。反向提交必须晚于开仓、早于实际成交；2秒确认使用当时已出现且间隔合格的预测。关闭反向的原策略逐笔匹配v49，历史输入哈希未变。

所有日期均为已经研究过的历史数据，本轮只能称为固定历史划分的开发比较。快照缺口、实际成交等待时间和原政策收益分数对新出口的校准偏移仍须考虑，未通过未来可观测性筛掉亏损单。

- [完整Excel：止损＋预测反向、逐日压力和误伤明细](../../04_实验结果/v50_建仓后盈利兑现策略/加入预测反向提前平仓/完整退出策略_止损加预测反向_逐点与回测.xlsx)
- [反向退出独立核验](../../04_实验结果/v50_建仓后盈利兑现策略/加入预测反向提前平仓/audit.json)
- [438组训练配置](../../04_实验结果/v50_建仓后盈利兑现策略/加入预测反向提前平仓/training_ranking.csv)
- [阶段一价格/时间退出报告](建仓后盈利兑现策略与胜率盈亏比报告.md)
- [复现代码](../../05_代码/运行根目录/research_v50/README.md)
'''
    report=DOC/'建仓后盈利兑现_含预测反向退出报告.md';report.write_text(document)
    (REV/'README.md').write_text('# 预测反向提前退出补充\n\n[完整报告](../../../02_研究文档/v50/建仓后盈利兑现_含预测反向退出报告.md) · [完整Excel](完整退出策略_止损加预测反向_逐点与回测.xlsx) · [核验](audit.json)\n\n已恢复历史p_opposite>0.5、立即或2秒确认退出。反向保护有具体减亏，也明显误伤部分后续赢家；所有438组训练合计亏损，正式研究仍为空仓。\n')
    (OUT/'README.md').write_text('# v50 完整结果入口\n\n[含价格止损＋预测反向的完整报告](../../02_研究文档/v50/建仓后盈利兑现_含预测反向退出报告.md) · [完整Excel](加入预测反向提前平仓/完整退出策略_止损加预测反向_逐点与回测.xlsx) · [核验](加入预测反向提前平仓/audit.json)\n\n加入反向后，同一原退出的>50元门槛后两日从−960改善至−680元，>0门槛从−380至−100元，仍未通过训练准入。阶段一关闭反向的73组作为消融对照保留，不代表完整旧策略。\n\n[阶段一报告](../../02_研究文档/v50/建仓后盈利兑现策略与胜率盈亏比报告.md) · [阶段一Excel](建仓后盈利兑现_退出规则与胜率盈亏比.xlsx)\n')
    code=ROOT/'research_v50/README.md';text=code.read_text()
    addition='''\n## 恢复预测反向的完整实验\n\n继续运行 `reverse50.py` → `audit_reverse50.py` → `report_reverse50.py`。输出在v50的“加入预测反向提前平仓”子目录。恢复历史v35的p_opposite>0.5即时或连续2秒确认规则，既有价格止损、止盈、期限继续生效。反向读取每条新方向预测，不能只传入被选作入场的点。`run50.replay`及`paired`新增可选observations和destination，原默认行为不变。旧价格对照146次训练结果复用，新增292次反向训练回放；所有选择仍仅使用训练池18/22。\n'''
    if '## 恢复预测反向的完整实验' not in text:code.write_text(text+addition)
    dump(REV/'delivery_checks.json',dict(excel_sheets=len(sheets),excel_rows_checked=True,files={str(p):digest(p) for p in [report,excel,REV/'audit.json']}))
    print('REVERSE_REPORT_DONE',report,flush=True)

if __name__=='__main__':main()
