"""Produce the Chinese v51 report and editable workbook from frozen artifacts."""
from common51 import *
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NAMES={'price_only':'价格止盈止损','same_confirmation_only':'仅连续反向','state_selected':'连续反向＋持仓状态',
       'historical_instant':'历史即时反向','historical_confirm2':'历史连续2秒'}

def annotated(table, r):
    t=table.copy()
    for c,v in [('threshold',r.threshold),('role',r.role),('scenario',r.scenario),('id',r.id)]:t.insert(0,c,v)
    return t

def stack_files(rows, folder, suffix):
    tables=[]
    for r in rows.itertuples():
        p=OUT/folder/f'{r.id}_{r.scenario}{suffix}'
        t=pd.read_csv(p) if p.suffix=='.csv' else pd.read_parquet(p)
        if len(t):tables.append(annotated(t,r))
    return pd.concat(tables,ignore_index=True) if tables else pd.DataFrame()

def fmt(x):
    if isinstance(x,float): return f'{x:.2f}'
    return str(x)

def main():
    audit=read(OUT/'audit.json'); assert audit['passed']
    selection=read(OUT/'selection_frozen.json')
    final=pd.read_csv(OUT/'final_results.csv'); attribution=pd.read_csv(OUT/'entry_attribution_summary.csv')
    ranking=pd.read_csv(OUT/'training_ranking.csv'); stress=pd.read_csv(OUT/'internal_selected_stress.csv')
    policies={p['id']:p for p in grid()}
    pairs=pd.read_csv(OUT/'paired_78_36_results.csv')
    daily=stack_files(final,'runs','_daily.csv')
    trades=stack_files(final,'runs','_trades.parquet')
    events=stack_files(final,'runs','_events.parquet')
    monitors=stack_files(final,'runs','_monitor.parquet')
    isolated=stack_files(pairs,'paired','.parquet')
    isolated_events=stack_files(pairs[pairs.scenario.eq('base')],'paired','_events.parquet')
    changes=pd.read_parquet(OUT/'account_changed_trades.parquet')
    metrics=pd.read_csv(V49/'prediction_metrics.csv')
    csv(OUT/'prediction_metrics.csv',metrics)
    csv(OUT/'daily_results.csv',daily)
    for c in trades.columns:
        if c.endswith('_ns'):assert str(trades[c].dtype) in ['int64','Int64']
    for c in changes.columns:
        if '_ns' in c:assert str(changes[c].dtype)=='Int64'
    show=final[final.scenario.eq('base')].copy()
    for scenario in ['slip1','latency500']:
        show[scenario]=show.id.map(final[final.scenario.eq(scenario)].set_index('id').net_cny)
    show['entry_threshold']=show.threshold.map({0:'>0元',50:'>50元'})
    show['role']=show.role.map(NAMES)
    show=show[['entry_threshold','role','entries_by_day','net_cny','net_per_lot','mtm_drawdown','reversal_exits','slip1','latency500']]
    show.columns=['入场门槛','退出方案','23/24手数','净收益元','每手净收益元','浮动回撤元','连续反向退出数','每边一跳净收益','500ms净收益']
    csv(OUT/'冻结回测中文总表.csv',show)
    selected=pd.DataFrame([dict(threshold=c['threshold'],policy=c['policy']['id'],family=c['policy']['family'],
                                internal_run=c['internal_run']) for c in selection['selected']])
    # Keep all nanoseconds as strings in Excel, avoiding float promotion in unmatched joins.
    rule_table=pd.DataFrame([dict(入场净收益门槛=c['threshold'],反向概率门槛=c['policy']['probability'],
        至少连续次数=c['policy']['min_count'],至少持续秒=c['policy']['confirm'],
        浮亏门槛元=c['policy']['loss_cny'],较建仓净值恶化元=c['policy']['deterioration_cny'],
        历史净浮盈激活元=c['policy']['profit_arm_cny'],峰值回吐元=c['policy']['giveback_cny'],
        盘口必须确认=c['policy']['require_book']) for c in selection['selected']])
    pairshow=attribution[['threshold','role','trades','wins','average_win','average_loss','net_per_lot','reverse_exits','lost_original_winners','reduced_original_losses']].copy()
    pairshow.role=pairshow.role.map(NAMES)
    pairshow.columns=['净收益门槛','退出方案','可成交点','盈利点','平均盈利元','平均亏损元','每点净收益元','反向退出数','原赢家切亏数','原亏损减亏数']
    day_show=daily[daily.role.eq('state_selected')&daily.scenario.eq('base')][['threshold','day','entries','net_cny','net_per_lot','mtm_drawdown']].copy()
    day_show.columns=['净收益门槛','日期','开仓手数','净收益元','每手净收益元','日内浮动回撤元']
    description=pd.DataFrame({'说明':[
        '训练15/16/17/18/22；选参18/22前推；23/24共用同一冻结模型。后两天已用于历史研究。',
        '单次反向只预警，连续次数与持续时间同时达标，再判断当前净浮亏恶化或已实现路径的峰值回吐。',
        '开20平0，开平各0.5跳合100元，固定120元，原生bid/ask价差另外计入；一跳100元。',
        '候选点不按120秒抽样。账户最多一手且每笔一手；固定入场逐点允许重叠，只用于解释。',
        '所有62组训练合计亏损；选中状态规则均未准入，正式策略cash。后两日不得反向选参。',
        '止盈600止损1000、期限从决策起120秒，硬价格条件优先同时间戳；预测退出仍有延迟。',
        '模型指标沿用v49，未重新训练。区间内5/8/10秒机会标签和原收益标签保持不变。',
        '所有纳秒时间戳以文本写入Excel并逐格回读比对；不存在先转float后补救。']})
    sheets={'说明':description,'后两日账户结果':show,'冻结状态参数':rule_table,'后两日逐日与压力':daily,
            '训练选中方案':selected,'内部压力':stress.drop(columns=['audit'],errors='ignore'),
            '固定入场归因':attribution,'训练排名':ranking.drop(columns=['audit'],errors='ignore'),
            '后两日账户逐笔':trades,'后两日连续反向事件':events,'后两日持仓监测':monitors,
            '账户改变与新增':changes,'78与36点逐笔':isolated,'78与36点连续反向事件':isolated_events,
            '78与36点全部压力':pairs,'模型准确率基准RMSE与R2':metrics,
            '冻结配置':pd.DataFrame(grid()),'审计':pd.DataFrame([audit]),
            '行为测试':pd.DataFrame(read(OUT/'behavior_tests.json')['cases'],columns=['case'])}
    excel=OUT/'连续反向与持仓状态退出_完整回测.xlsx'
    with pd.ExcelWriter(excel,engine='openpyxl') as writer:
        for name,table in sheets.items():
            table=table.copy()
            for c in table.columns:
                if '_ns' in c:
                    assert str(table[c].dtype) in ['int64','Int64'],(name,c,str(table[c].dtype))
                    table[c]=['' if pd.isna(x) else str(int(x)) for x in table[c].array]
                elif str(table[c].dtype)=='category':table[c]=table[c].astype(str)
            table.to_excel(writer,sheet_name=name,index=False)
            ws=writer.sheets[name];ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
            for cell in ws[1]:cell.fill=PatternFill('solid',fgColor='17365D');cell.font=Font(color='FFFFFF',bold=True)
            for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=min(48,max(14,len(str(col[0].value))+3))
    wb=load_workbook(excel,read_only=True)
    timestamp_cells=0
    for name,t in sheets.items():
        ws=wb[name];assert ws.max_row==len(t)+1
        columns=[(j,c) for j,c in enumerate(t.columns) if '_ns' in c]
        if not columns:continue
        for k,row in enumerate(ws.iter_rows(min_row=2,values_only=True)):
            for j,c in columns:
                val=t[c].iloc[k];expected=None if pd.isna(val) else str(int(val))
                assert row[j]==expected,(name,k,c,row[j],expected);timestamp_cells+=1
    wb.close()
    # Standalone charts: account effects and an illustrative frozen-test trade path.
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for ax,threshold in zip(axes,[0,50]):
        a=final[final.threshold.eq(threshold)];roles=['price_only','same_confirmation_only','state_selected'];x=np.arange(3)
        for j,scenario in enumerate(['base','slip1','latency500']):
            values=a[a.scenario.eq(scenario)].set_index('role').loc[roles].net_cny
            ax.bar(x+(j-1)*.24,values,width=.24,label=scenario)
        ax.set_xticks(x,['Price only','Continuous','Continuous + state']);ax.axhline(0,color='black',lw=.7)
        ax.set(title=f'June23-24, entry predicted net > {threshold}',ylabel='Account net P&L (CNY)');ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(OUT/'plots/account_comparison.png',dpi=170);plt.close(fig)
    active=trades[trades.threshold.eq(0)&trades.role.eq('state_selected')&trades.scenario.eq('base')&trades.prediction_ns.notna()].iloc[0]
    original=trades[trades.threshold.eq(0)&trades.role.eq('price_only')&trades.scenario.eq('base')&trades.decision_ns.eq(active.decision_ns)].iloc[0]
    books=joblib.load(ROOT/OLD['books_path']);qt,bid,ask,_,_=old.book_arrays(books[active.session_id])
    e=np.searchsorted(qt,active.entry_ns);x=np.searchsorted(qt,original.exit_ns)
    sign=int(active.direction);mark=bid if sign==1 else ask;opening=ask[e] if sign==1 else bid[e]
    time_s=(qt[e:x+1]-int(active.entry_ns))/NS;net=sign*(mark[e:x+1]-opening)*100-120
    trade_events=events[events.threshold.eq(0)&events.role.eq('state_selected')&events.scenario.eq('base')&events.decision_ns.eq(active.decision_ns)]
    fig,axes=plt.subplots(2,1,figsize=(11,6.5),sharex=True,gridspec_kw={'height_ratios':[2,1]})
    axes[0].plot(time_s,net,label='Liquidation net, actual bid/ask',color='#286882')
    for row,label,color in [(active,'State exit fill','#ba5545'),(original,'Price-only exit fill','#666666')]:
        axes[0].scatter([(int(row.exit_ns)-int(row.entry_ns))/NS],[row.net_cny],label=f'{label}: {row.net_cny:.0f}',color=color,zorder=4)
    hit=trade_events[trade_events.exit_submitted].iloc[0]
    axes[0].scatter([(int(hit.ts_ns)-int(active.entry_ns))/NS],[hit.current_net],marker='^',s=70,color='#3b8a50',label=f'Submit: {hit.current_net:.0f}')
    axes[0].axhline(0,color='black',lw=.6);axes[0].axhline(-1000,color='#ba5545',ls=':',lw=.8)
    axes[0].set(ylabel='Net CNY',title='Illustrative June24 trade: confirmation, giveback and delayed fill');axes[0].legend(fontsize=8)
    all_forecasts=frame('final')
    before=all_forecasts[(all_forecasts.ts_ns>int(active.entry_ns))&(all_forecasts.ts_ns<=int(active.trigger_ns))]
    axes[1].scatter((before.ts_ns-int(active.entry_ns))/NS,before['p_down' if sign==1 else 'p_up'],s=12,color='#aaaaaa',label='All forecasts before submission')
    axes[1].scatter((trade_events.ts_ns.astype('int64')-int(active.entry_ns))/NS,trade_events.opposite_probability,s=28,label='Consecutive opposite forecasts')
    axes[1].axhline(.5,color='gray',ls='--');axes[1].set(ylabel='Opposite probability',xlabel='Seconds since entry',ylim=(0,.62));axes[1].legend(fontsize=8,loc='lower right')
    fig.tight_layout();fig.savefig(OUT/'plots/confirmation_and_fill.png',dpi=170);plt.close(fig)
    lag=(int(active.exit_ns)-int(active.trigger_ns))/NS
    lines=[]
    lines.append('# v51 连续反向确认与持仓状态退出策略报告\n')
    lines.append('## 结论\n')
    lines.append('单次反向预测只发出预警，不再直接平仓。新规则要求反向预测连续出现并持续达到确认时间，同时当前持仓必须出现可观测的浮亏恶化或盈利回吐；硬价格止损始终独立有效。前五天内部选择出的两组方案，在23、24日仍未盈利，因此正式策略继续为 `cash`，v51 是经过审计的退出改进实验，不是实盘推荐。\n')
    lines.append('## 实时规则\n')
    lines.append('- 持多观察 `p_down`，持空观察 `p_up`；概率必须严格高于门槛。训练比较连续2/3/4条并至少持续0.5/1/2秒，概率门槛0.50/0.55；次数和时间必须同时满足。相邻预测超过1秒、报价超过1秒未更新或方向恢复，连续计数归零。\n- 确认后，若当前按 bid/ask 清算净值满足“浮亏达到阈值且相对建仓净值继续恶化”，或者“此前峰值盈利达到阈值且从峰值回吐达到阈值”，才提交预测退出。确认但状态正常时继续持仓，下一条新预测再判断。\n- 盘口对照要求加权买卖量不平衡（绝对门槛0.1）、1秒OFI、1秒动量三项中至少两项不利；零值不计票。训练选中的两组均未要求此额外条件。\n- 每个条件只使用当时已经出现的报价和预测；不使用未来最高价、未来标签或未来收益。买入ask、卖出bid；开仓20元、平仓0元、每边0.5跳，共固定120元，价差另体现在成交价中。一跳0.1价格单位=100元。\n')
    lines.append(rule_table.to_markdown(index=False,floatfmt='.2f'))
    lines.append('\n例如>0元方案：连续反向确认后，当前净浮亏至少400元且相对开仓清算净值再恶化200元，才走减亏分支；或者过去净浮盈至少180元、当前从已见峰值回吐至少100元，才走护盈分支。仅支付开仓成本造成的初始浮亏不满足“继续恶化”。护盈分支允许当前已经跌成亏损，因此它不是保证盈利退出。\n')
    lines.append('## 冻结与回测口径\n')
    lines.append('训练日为2026-06-15、16、17、18、22，选择只用18、22的时间前推结果；23、24共用包含前五天样本的冻结模型。入场沿用v49：Ridge100选择预期净收益较高的方向，收益须>0或>50元，再要求独立方向模型的同侧概率>50%；不做120秒间隔抽样。实际账户一手持仓、平仓后2秒冷却、日内风险限制和逐行情账本均保留。\n')
    lines.append('本轮只改退出：基础模型、方向概率和入场预期净收益保持冻结。31种规则×2种入场门槛=62组内部配置，其中48组为持仓状态方案；按两日均至少3笔优先，再按“最差日收益+0.25×总收益−0.25×最大日内浮动回撤”排序。全部62组训练合计为负。先保存选择清单，再打开最终预测做18组账户/压力回放；没有根据23/24结果换参数。\n')
    lines.append('净止盈600元、净止损1000元、从决策起最长120秒始终生效；价格条件与预测同时间戳时价格条件优先。开平各配置100ms延迟，实际等到之后首个报价才成交。日内最大30次开仓；触及2000元日内风险阈值后停止后续开仓，已有仓位继续按退出规则管理。每张开平委托一手，实际与待开总量≤1≤10。\n')
    lines.append('## 后两日结果\n')
    lines.append(show.to_markdown(index=False,floatfmt='.2f'))
    lines.append('\n“仅连续反向”使用对应状态方案相同的概率、次数和时间门槛，唯独关闭持仓状态筛选。每边一跳和500ms均从头回放开平仓，不是事后扣固定费用；手数随占仓和日内停开变化，所以压力收益可能数值上少亏，不能解读为成本提高有利。\n')
    lines.append(day_show.to_markdown(index=False,floatfmt='.2f'))
    lines.append('\n![账户比较](../../04_实验结果/v51_连续反向与持仓状态退出/plots/account_comparison.png)\n')
    lines.append('训练期的 >0 元状态规则为 `n2_s0.5_p0.5_sensitive`，18/22合计净收益 -3,280 元；>50 元规则为 `n2_s0.5_p0.55_patient`，合计 -3,880 元。两者都未达到内部两日盈利与压力测试准入。\n')
    lines.append('## 78／36 个固定入场点的解释\n')
    lines.append('固定入场逐点结果只用于隔离退出效果，点之间可能重叠，不能相加为账户收益。>0 元的70个可成交点中，价格对照净收益 -4,300 元；连续反向规则 -9,700 元；状态规则 -5,500 元。>50 元的32个可成交点中，价格对照和状态规则均为 -6,340 元。即时反向历史对照分别为 -21,500 和 -12,040 元，说明单次反向确实过于激进。\n')
    lines.append('状态规则在>0元组减少了一部分即时反向误伤，但仍不能可靠区分短暂回撤和真正转坏；在>50元组没有触发有效退出。胜率超过一半也不自动盈利，因为平均亏损、成交延迟和价差成本仍可能超过平均盈利。\n')
    lines.append(pairshow.to_markdown(index=False,floatfmt='.2f'))
    lines.append('\n70个可成交点：即时反向把21个原价格规则盈利单切成亏损；仅连续反向为9个，加入持仓状态降至3个。状态方案最终29个盈利点，仍少于原规则32个。状态方案记录142次已被打断的单条反向预警，另有37条预测虽确认反向但状态不满足而继续持仓；这是事件次数，不是独立交易数。该22日分析属于训练内部开发解释，不是新增样本外收益。\n')
    lines.append('## 一笔确实减亏，为何账户仍更差\n')
    lines.append(f'>0元方案在24日的一笔交易先达到净浮盈480元，连续2条反向、持续约0.502秒时，已回吐到180元，满足护盈退出。触发至成交约{lag:.3f}秒，实际平仓净亏220元。原价格退出是亏1220元，这一笔减亏1000元；但更早释放仓位并改变风控路径后又多开一笔，亏1120元，账户合计反而减少120元（-380→-500）。\n')
    lines.append('这张图展示同一个固定入场的已经发生路径；状态退出之后的曲线只用于解释原规则对照，决策代码不读取它。\n\n![确认与成交](../../04_实验结果/v51_连续反向与持仓状态退出/plots/confirmation_and_fill.png)\n')
    lines.append('## 模型指标与风险\n')
    lines.append('模型指标沿用已冻结的v49：direction10准确率40.18%，类别基准34.80%；`ridge100` 的120秒多头/空头净收益RMSE分别726.71/755.38元，R²分别 -0.158/-0.176。方向只略高于类别基准，净收益回归R²为负，不能把入场分数当成新退出规则的校准价值。\n')
    active_metrics=metrics[metrics.day.eq('ALL')&(metrics.model.str.contains('tp600_sl1000_h120')|metrics.model.eq('current_five_day'))][['model','task','samples','accuracy','class_baseline','rmse','r2']]
    lines.append(active_metrics.to_markdown(index=False,floatfmt='.4f').replace('nan','—'))
    lines.append('\n全部123行逐模型/任务/日期指标保存在Excel和`prediction_metrics.csv`，均复用v49核验结果。本轮没有新模型训练；原收敛证据为GRU时间验证早停、Ridge SVD正规方程残差<1e-8，见v49审计。5/8/10秒区间内覆盖成本机会标签保持原样，未改为末端涨跌。\n')
    lines.append('快照缺口与跳价会使实际成交越过止损/护盈线；本轮未用事后路径质量删掉亏损交易。所有七日均参与历史研究，后两日不能称为从未看过的新样本。连续确认过滤噪声也会增加等待时间，可能错过减亏窗口。当前观察的是短期方向概率，尚不是“继续持有比立即平仓更值得”的预测。\n')
    lines.append('下一步应在前五天内部的前推持仓路径上训练“继续持有相对现在平仓的增量价值”，把当前清算净值、已持有时间、已见峰值回撤和盘口变化作为输入，并重校准入场收益与新退出政策。参数与选择仍只用训练池；后续增量验证需增加未参与开发的新交易日。当前不根据后两日结果扩大参数搜索。\n')
    lines.append(f"独立审计通过：{audit['account_replays']}次账户回放、{audit['paired_replays']}组逐点压力、{audit['prefix_checks']}次前缀检查、{audit['causal_confirmation_state_checks']}次连续状态检查、{audit['ledger_points']:,}个账本行情点。\n")
    lines.append('## 文件\n')
    lines.append('- [完整回测 Excel](../../04_实验结果/v51_连续反向与持仓状态退出/连续反向与持仓状态退出_完整回测.xlsx)\n- [审计结果](../../04_实验结果/v51_连续反向与持仓状态退出/audit.json)\n- [训练排名](../../04_实验结果/v51_连续反向与持仓状态退出/training_ranking.csv)\n- [固定入场归因](../../04_实验结果/v51_连续反向与持仓状态退出/entry_attribution_summary.csv)\n- [代码说明](../../05_代码/运行根目录/research_v51/README.md)\n')
    report=DOC/'连续反向与持仓状态退出报告.md';report.write_text('\n'.join(lines),encoding='utf-8')
    (OUT/'README.md').write_text('# v51 连续反向与持仓状态退出\n\n[完整报告](../../02_研究文档/v51/连续反向与持仓状态退出报告.md) · [完整Excel](连续反向与持仓状态退出_完整回测.xlsx) · [审计](audit.json) · [训练排名](training_ranking.csv)\n\n单次反向只预警；连续反向确认后，还要满足浮亏恶化或盈利回吐。前五天选参、后两天冻结回放；结果未达到盈利准入，正式策略为cash。\n')
    (ROOT/'research_v51/README.md').write_text('''# research_v51：连续反向与持仓状态退出\n\n运行顺序：\n\n```bash\nPYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 /home/pc/miniconda3/envs/quant-research-wsl/bin/python test51.py\nPYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 /home/pc/miniconda3/envs/quant-research-wsl/bin/python run51.py\nPYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 /home/pc/miniconda3/envs/quant-research-wsl/bin/python audit51.py\nPYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 /home/pc/miniconda3/envs/quant-research-wsl/bin/python report51.py\n```\n\n`execution51.py`使用连续反向预测和当前清算状态，`reference51.py`独立按时间事件回放；`test51.py`覆盖单次反向、恢复、断点、状态中性、回吐和硬止损。所有参数仅在18、22训练期选择，最终模型沿用v49五日冻结模型。\n''')
    dump(OUT/'delivery_checks.json',dict(passed=True,excel_sheets=len(sheets),excel_timestamp_cells_verified=timestamp_cells,
        excel_rows_verified=True,files={str(p):digest(p) for p in [report,excel,OUT/'audit.json']}))
    print(report,excel,flush=True)

if __name__=='__main__':main()
