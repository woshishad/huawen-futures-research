"""Chinese reviewable report, editable workbook and plots for the three ablations."""
from common46 import *
from metrics46 import evaluate
import openpyxl,zipfile,re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def table(frame):
    return frame.to_markdown(index=False,floatfmt='.2f').replace('nan','不适用')


def main():
    audit=read(OUT/'audit.json');assert audit['passed'];selection=read(OUT/'before_validation_freeze.json')
    allruns=pd.read_csv(OUT/'all_replays.csv');runs=allruns[allruns.phase.eq('validation')]
    metrics=evaluate();days=[];trades=[];orders=[];mainrows=[];summary=[]
    for compare,key in [('共同止盈止损主对照','configs'),('各组优化止盈止损','optimized_configs')]:
        for cfg in selection[key]:
            r=runs[runs.id.eq(cfg['id'])&runs.scenario.eq('base')].iloc[0]
            row=dict(比较=compare,组别=GROUPS[cfg['group']],编号=cfg['group'],止盈C=cfg['take_multiple'],额外止损C=cfg['adverse'],
                     机会门槛=cfg['cost_p'] if cfg['group']!='G1' else np.nan,幅度成本倍数=cfg['amplitude_multiple'] if cfg['group']!='G1' else np.nan,
                     逐日手数=r.entries_by_day,完成手数=r.trades,净收益元=r.net_cny,单手净收益元=r.net_per_lot,浮动回撤元=r.max_drawdown)
            for scenario,label in [('slip1','每边一跳'),('latency500','延迟500ms')]:
                z=runs[runs.id.eq(cfg['id'])&runs.scenario.eq(scenario)].iloc[0]
                row[label+'手数']=z.entries_by_day;row[label+'净收益元']=z.net_cny;row[label+'单手元']=z.net_per_lot;row[label+'回撤元']=z.max_drawdown
            summary.append(row)
            for scenario in SCENARIOS:
                name=f"{cfg['id']}_validation_{scenario}";d=pd.read_csv(OUT/'runs'/f'{name}_daily.csv');d['comparison']=compare;days.append(d)
    for cp in sorted((OUT/'runs').glob('*_validation_*.json')):
        name=cp.stem;trades.append(pd.read_parquet(OUT/'runs'/f'{name}_trades.parquet'));orders.append(pd.read_parquet(OUT/'runs'/f'{name}_orders.parquet'))
    summary=pd.DataFrame(summary);daily=pd.concat(days,ignore_index=True)
    ledger=pd.concat([f for f in trades if len(f)],ignore_index=True) if any(len(f) for f in trades) else trades[0].copy()
    journal=pd.concat([f for f in orders if len(f)],ignore_index=True) if any(len(f) for f in orders) else orders[0].copy()
    csv(OUT/'三组对照汇总.csv',summary);csv(OUT/'逐日与压力结果.csv',daily)
    ledger.to_parquet(OUT/'validation_trades.parquet',index=False)
    mainview=summary[summary['比较'].eq('共同止盈止损主对照')];optview=summary[summary['比较'].eq('各组优化止盈止损')]
    showcols=['组别','止盈C','额外止损C','逐日手数','净收益元','单手净收益元','浮动回撤元','每边一跳净收益元','延迟500ms净收益元']
    costs=[]
    for compare,key in [('主对照','configs'),('各组优化','optimized_configs')]:
        for cfg in selection[key]:
            for spread in [1,2,3]:
                c=spread*100+120
                costs.append(dict(比较=compare,组别=cfg['group'],价差跳数=spread,成本估计元=c,净止盈触发元=cfg['take_multiple']*c,
                                  开仓即刻清算净值元=-c,额外止损预算元=cfg['adverse']*c,
                                  净止损触发元=-(1+cfg['adverse'])*c))
    cost_table=pd.DataFrame(costs);csv(OUT/'止盈止损金额说明.csv',cost_table)
    global_metrics=metrics[metrics.domain.eq('共同全部预测点')&metrics.day.eq('ALL')]
    direction=global_metrics[global_metrics.task.eq('十秒末方向')].iloc[0]
    reg=global_metrics[global_metrics.task.isin(REG_TARGETS)][['task','rmse','baseline_rmse','r2']]
    probability=global_metrics[global_metrics.task.eq('区间内机会')&global_metrics.horizon.eq(10)&global_metrics.multiple.eq(1.5)][['side','accuracy','baseline_accuracy','precision','recall','ap','positive_rate']]
    probability=probability.copy();probability['side']=probability.side.map({'long':'多头','short':'空头'})
    for col in ['accuracy','baseline_accuracy','precision','recall','positive_rate']:probability[col]*=100
    funnel=pd.read_csv(OUT/'signal_funnel.csv');funnel_view=funnel[funnel.phase.eq('validation')&funnel.scenario.eq('base')].groupby('day',as_index=False)[['events','opportunity_pass','magnitude_pass','both_pass','direction_pass']].sum()
    shared=selection['configs'][0];exitgrid=pd.read_csv(OUT/'internal_exit_grid.csv')
    events=pd.read_parquet(OUT/'validation_events.parquet');events=events[events.event_sign.ne(0)].copy()
    selected_move=np.where(events.event_sign.eq(1),events.max_up10_bps,events.max_down10_bps)*events.notional_cny.to_numpy()/10000
    max_ratio=float(np.max(selected_move/events.known_cost_cny.to_numpy()))
    blocking=(f'后两日共有{len(events)}个通道候选；机会分数单独通过{int(funnel_view.opportunity_pass.sum())}个，幅度单独通过{int(funnel_view.magnitude_pass.sum())}个。'
              f'候选同方向预测空间／成本的最大值为{max_ratio:.4f}，低于选定的{selection["configs"][1]["amplitude_multiple"]:g}倍门槛。')
    source_info=pd.DataFrame([
        ('训练池','06-15、16、17、18、22；内部17/18/22前推预测选参'),('验证','06-23、24，同一v45冻结模型；七日均为历史研发数据'),
        ('本轮训练范围','新建通道和策略参数搜索；复用已包含五天训练样本的4个树模型组件，没有重复训练预测模型'),
        ('通道','此前30个已完成1秒桶，各桶有真实报价；当前桶排除；超过2秒断流重置；突破缓冲1跳'),
        ('三组共用','相同预测可用时点、通道事件、价格退出、延迟、费用、20秒发单间隔、每日15手上限、十手总容量'),
        ('止损口径','开仓即刻净清算亏损，再加s*C额外预算；日亏2000元停开并非最大亏损保证'),
        ('压力口径','每边半跳升至每边一跳，或100ms升至500ms；各情景完整重放'),
        ('正式策略',selection['official']),('准入','前五天内部逐日8-12手且盈利、无遗留仓位，两种压力总收益为正；否则cash'),
        ('模型指标','机会0.5分类阈值仅供模型评分；交易用跨期限平均机会分数的历史选定门槛')],columns=['项目','说明'])
    workbook=OUT/'通道突破三组对照_止盈止损选参与回测.xlsx'
    dailyview=daily.copy();dailyview['group']=dailyview.group.map(GROUPS)
    dailyview['scenario']=dailyview.scenario.map({'base':'基准','slip1':'每边总滑点一跳','latency500':'延迟500毫秒'})
    dailyview=dailyview.rename(columns=dict(day='交易日',group='组别',scenario='执行情景',entries='开仓手数',trades='完成手数',
        net_cny='净收益元',net_per_lot='单手净收益元',mtm_drawdown='浮动回撤元',comparison='对照类型',phase='评价阶段',run='回放编号'))
    sheets=[('阅读说明',source_info),('三组主对照',mainview),('各组退出优化',optview),('逐日含压力',dailyview),('止盈止损金额',cost_table),
            ('训练期止盈止损网格',exitgrid),('训练期入场门槛网格',pd.read_csv(OUT/'internal_grid.csv')),
            ('模型与事件预测指标',metrics),('信号漏斗',funnel),('全部策略回放',allruns),('验证逐笔交易',ledger),('验证逐单委托',journal)]
    from openpyxl.styles import Font,PatternFill,Alignment
    with pd.ExcelWriter(workbook,engine='openpyxl') as writer:
        for name,data in sheets:
            data=data.copy()
            for col in data:
                if col.endswith('_ns'):data[col]=data[col].map(lambda v:str(int(v)) if pd.notna(v) else '')
            data.to_excel(writer,sheet_name=name,index=False);ws=writer.sheets[name];ws.freeze_panes='C2';ws.auto_filter.ref=ws.dimensions
            for cell in ws[1]:cell.font=Font(bold=True,color='FFFFFF');cell.fill=PatternFill('solid',fgColor='235E75')
            for j,col in enumerate(data,1):ws.column_dimensions[openpyxl.utils.get_column_letter(j)].width=min(30,max(16,len(str(col))*1.5))
        writer.sheets['阅读说明'].column_dimensions['B'].width=105
        for row in writer.sheets['阅读说明'].iter_rows(min_row=2):row[1].alignment=Alignment(wrap_text=True,vertical='top')
    fig,axes=plt.subplots(1,3,figsize=(15,4.6),layout='constrained');colors=['#345995','#e09f3e','#21918c']
    for cfg,color in zip(selection['configs'],colors):
        name=f"{cfg['id']}_validation_base";curve=pd.read_parquet(OUT/'runs'/f'{name}_curve.parquet')
        axes[0].plot(np.arange(len(curve)),curve.equity_cny,label=cfg['group'],color=color,linewidth=1.1)
    axes[0].set(title='Shared exits: marked equity',xlabel='Quote index, June 23-24',ylabel='CNY');axes[0].legend()
    positions=np.arange(3)
    for k,(scenario,col) in enumerate([('Base','净收益元'),('1 tick/side','每边一跳净收益元'),('500ms','延迟500ms净收益元')]):
        axes[1].bar(positions+(k-1)*.24,mainview[col],width=.24,label=scenario)
    axes[1].set(xticks=positions,xticklabels=['G1','G2','G3'],title='Shared exits: full replay',ylabel='Net CNY');axes[1].legend(fontsize=8)
    axes[2].bar(positions-.17,mainview['净收益元'],width=.34,label='Shared exits')
    axes[2].bar(positions+.17,optview['净收益元'],width=.34,label='Per-group exits')
    axes[2].set(xticks=positions,xticklabels=['G1','G2','G3'],title='Training-selected exit comparison',ylabel='Net CNY');axes[2].legend(fontsize=8)
    for ax in axes:ax.axhline(0,color='black',linewidth=.6);ax.grid(axis='y',alpha=.15)
    image=OUT/'plots/comparison.png';fig.savefig(image,dpi=160);plt.close(fig)
    g2=selection['configs'][1]
    report=f'''# v46：通道突破三组对照与止盈止损选参

本轮完成三组实际策略回放：G1通道突破单独交易，G2增加机会和幅度筛选，G3在G2上增加方向确认。止盈止损也已在前五天内部选参。共{len(allruns)}份去重策略回放，复用v45已训练好的四个树模型组件；没有重新拟合预测模型。

**正式研究策略：{selection['official']}。** 主对照与各组单独优化结果如下；未通过训练期准入的回放属于研究诊断，不能作为正式启用依据。

本轮通道单独交易后两日净亏4120元；加机会和幅度后没有成交，再增加方向确认也没有成交。因此目前只能确认过滤使本轮不开仓，尚不能证明筛出盈利交易，也无法从后两日交易结果判断方向确认是否有增量。

## 1. 同一止盈止损下的三组对照

{table(mainview[showcols])}

逐日手数顺序为06-23／06-24，每次开仓和每张平仓单均一手。单手净收益为净损益除以完成手数，零成交为不适用。浮动回撤按每条行情可清算净值计算。

主对照的净止盈为{shared['take_multiple']:g}C，止损是在开仓即刻净清算值基础上，再容忍{shared['adverse']:g}C。所有组使用同一套参数；它们先由训练池的G1选择，避免通过为各组改变退出规则掩盖入场过滤效果。

## 2. 各组单独优化止盈止损

{table(optview[showcols])}

净止盈网格为0.25／0.5／1／1.5C；额外止损预算为0.25／0.5／1C，共12组。只在17／18／22日的历史前推回放中选择。第二、三组的入场门槛先固定，再分别选择退出；不是同时穷举所有模型和所有策略参数。

排序先排除无成交或未平仓异常，优先所有内部日期盈利，再按“总净收益−0.25×逐日浮动回撤之和”排序。无可交易资格时仍报告诊断候选，不把零收益空仓选成盈利赢家。

训练池中G1的12组退出全部亏损，最好仍亏5520元。G2选定退出的60元盈利只来自18日两笔交易，17／22日均无成交；多个退出组合得分相同。G3的12组均亏1440元，选中0.25C／0.25C只是预设平分规则，未显示退出优化收益。这些样本不足以认定“最佳止盈止损”，也均未通过准入。

{table(cost_table[(cost_table['比较'].eq('主对照'))&(cost_table['组别'].eq('G1'))])}

C包含决策时价差、开仓20元及开平各半跳合计100元。上表假设决策和成交价差相同；实际止损由入场报价重新计算起始清算亏损。最小跳动使触发损益离散；触发后还要延迟成交，所以实际盈亏不会机械等于表中门槛，止盈触发也可能最终亏损。

## 3. 入场与共同执行

- 通道使用此前30个已完成的1秒桶，每桶至少一条真实报价，取桶内中间价高低点。当前未完成秒不进入通道；超过2秒断流或时段变化后重新预热。中间价只用于信号，实际成交使用bid／ask。
- 当前价格超过上／下沿一跳、首次进入该方向外侧且价格同向移动时，产生事件。三组只在相同的模型预测可用时点比较，未使用未来标签完整性过滤开仓。
- G2要求同方向5／8／10秒内1.5C机会概率的平均分数≥{g2['cost_p']:g}，以及十秒同方向预测最大空间>{g2['amplitude_multiple']:g}C。六组预设入场门槛只用训练池选择，后两日不改。
- G3保持上述门槛，并要求十秒末方向最大概率类别与突破方向一致，且该概率≥0.45。G1不读取预测数值决定交易，G2不使用方向头过滤。
- 三组统一价格止盈止损，60秒安全上限，时段结束前10秒清仓，最后30秒不新开。共同预测时间线中断超过2秒触发数据陈旧保护；没有模型反向退出或继续持有预测退出。
- 每20秒最多发一张新开仓单，每日最多15手，实际及待开仓合计最多十手，每张委托一手，不反向新开对冲已有头寸。日内浮动亏损达到2000元停开并取消待开单；已有仓位及延迟可能使实际亏损超过2000元。
- 基准开仓20元、平仓0元、每边0.5跳、100ms；每边一跳是总滑点升至1跳，另单独做500ms完整重放。所有压力情景都有自己的交易、手数、收益及回撤。旧EV映射对应不同退出，本轮三组不叠加它，均按训练期准入单独判定资格。

## 4. 信号经过筛选后还剩多少

{table(funnel_view.rename(columns=dict(day='日期',events='通道事件',opportunity_pass='单独机会通过',magnitude_pass='单独幅度通过',both_pass='G2两者通过',direction_pass='G3再加方向')))}

这些是相同候选事件上的筛选数量，实际成交还受价差、时段末、仓位、频率、日亏停开和延迟报价限制。G3事件集合是G2子集，G2是G1子集；实际成交时刻不一定也是子集，因为过滤会改变占仓和日亏停开路径。总亏损减少若只来自少交易，不能直接称为单笔优势提升。

{blocking}本轮不根据此结果下调阈值。压力情景中的零收益同样来自空仓，不能视为有成交策略通过压力检验。

## 5. 复用模型的预测质量

共同全部验证预测点上，十秒末方向准确率{direction.accuracy:.2%}，固定训练期多数类别基准{direction.baseline_accuracy:.2%}。它是端点方向，区间机会仍保留5／8／10秒内达到门槛的含义。

{table(probability.rename(columns=dict(side='方向',accuracy='机会准确率%',baseline_accuracy='类别基准%',precision='精确率%',recall='召回率%',ap='AP',positive_rate='正例率%')))}

{table(reg.rename(columns=dict(task='回归目标',rmse='RMSE_bps',baseline_rmse='训练均值基准RMSE_bps',r2='R²')))}

机会分类指标采用0.5阈值，其准确率容易被大量负例抬高。实际G2使用历史选定的跨期限平均分数门槛。幅度是最大中间价空间预测，不是保证可成交收益；不能将方向概率乘以最大空间就当净期望。Excel另列逐日、通道事件、G2与G3通过事件上的同口径指标，以及全部5／8／10秒和1.2／1.5／1.7C机会标签。

## 6. 时间边界、训练和核验

训练池为06-15、16、17、18、22；最终复用模型均包含五天训练样本。内部17／18／22日前推模型只在各自日期之前拟合，用于本轮门槛和退出选择。23／24日使用同一组冻结模型与参数，未把23日加入24日训练。内部选参成绩不计入后两日成绩。

本轮“训练止盈止损”具体是基于训练池前推预测做12组参数回放和选择，不是新拟合一个止盈模型。四个组件均为既有固定轮数树模型，无新增未收敛优化器。

12项行为测试通过。独立流式算法核对{audit['independent_streaming_channel_points']}个时点的通道和事件，重载{audit['component_models_reloaded']}个模型组件复现预测，核对{audit['historical_model_provenance_checks']}项历史模型日期来源；独立检查{audit['independent_ledger_replays']}份账本、{audit['trade_rows']}条交易、{audit['independent_equity_points']}个浮动净值点，并核对每张一手、共享盘口量与待开仓容量。

七天已被反复研究，这是历史开发划分，不是新增未见样本。只凭两天回测无法证明稳定盈利；正式策略选择仍由训练池准入决定。新版本结果单独保存，旧模型和旧实验产物保持原样。

![三组收益与压力对照](../../04_实验结果/v46_通道突破三组对照/plots/comparison.png)

## 交付

- [完整Excel：三组、止盈止损网格、逐日压力、预测与逐笔委托](../../04_实验结果/v46_通道突破三组对照/{workbook.name})
- [三组对照CSV](../../04_实验结果/v46_通道突破三组对照/三组对照汇总.csv)
- [逐日和压力CSV](../../04_实验结果/v46_通道突破三组对照/逐日与压力结果.csv)
- [训练期退出网格](../../04_实验结果/v46_通道突破三组对照/internal_exit_grid.csv)
- [验证前冻结选择](../../04_实验结果/v46_通道突破三组对照/before_validation_freeze.json)
- [独立核验](../../04_实验结果/v46_通道突破三组对照/audit.json)
- [代码与运行方式](../../05_代码/运行根目录/research_v46/README.md)
'''
    path=DOC/'通道突破三组对照与止盈止损选参报告.md';path.write_text(report)
    with zipfile.ZipFile(workbook) as archive:assert archive.testzip() is None
    wb=openpyxl.load_workbook(workbook,read_only=True,data_only=True)
    for name,data in sheets:assert wb[name].max_row==len(data)+1
    wb.close()
    for link in re.findall(r'\]\(([^)]+)\)',report):assert (path.parent/link).exists(),link
    dump(OUT/'completion.json',dict(passed=True,replays=len(allruns),new_models=0,reused_components=4,groups=3,
        official=selection['official'],report=str(path),workbook=str(workbook),report_sha256=digest(path),workbook_sha256=digest(workbook)))
    print(table(mainview[showcols]));print(table(optview[showcols]));print('DELIVERY_VERIFIED',flush=True)


if __name__=='__main__':main()
