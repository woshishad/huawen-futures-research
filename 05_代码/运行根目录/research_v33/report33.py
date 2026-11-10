"""Feature history, eight-second direction/return scores and strategy delivery."""
from common33 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from openpyxl.styles import Font,PatternFill,Alignment
from openpyxl.utils import get_column_letter


def table(frame):
    if not len(frame):return '无记录。'
    frame=frame.copy()
    for col in frame:
        if pd.api.types.is_float_dtype(frame[col]):
            frame[col]=frame[col].map(lambda v:'' if pd.isna(v) else f'{v:.4f}')
        elif pd.api.types.is_bool_dtype(frame[col]):frame[col]=frame[col].map({True:'是',False:'否'})
    return frame.to_markdown(index=False,disable_numparse=True)


def write(path,content):path.write_text(content,encoding='utf-8')


def main():
    audit=read(OUT/'audit.json');assert audit['passed']
    selection=read(OUT/'selection.json');global_choice=selection['global_choice']
    early=pd.read_csv(OUT/'strategies_early.csv');final=pd.read_csv(OUT/'strategies_final.csv')
    base=final[final.stress.eq('base')].set_index('id')
    selected=pd.DataFrame(selection['choices']).rename(columns={'net_cny':'early_net_cny','trades':'early_trades'})
    for c in ['trades','net_cny','mtm_drawdown','win_rate']:
        selected[f'final_{c}']=selected.id.map(base[c])
    csv(OUT/'selected_results.csv',selected)
    scores=pd.concat([pd.read_csv(p) for p in sorted((OUT/'checkpoints').glob('*_scores.csv'))],ignore_index=True)
    precision=pd.concat([pd.read_csv(p) for p in sorted((OUT/'checkpoints').glob('*_precision.csv'))],ignore_index=True)
    csv(OUT/'prediction_scores.csv',scores);csv(OUT/'direction_profit_precision.csv',precision)
    current=scores[scores.phase.eq('final')&scores.day.eq('all')]
    direction=current[current.target.eq('direction')].copy()
    net=current[current.target.ne('direction')].copy()
    net['rmse_improvement_bps']=net.baseline_rmse_bps-net.rmse_bps
    csv(OUT/'direction_final.csv',direction);csv(OUT/'net_return_final.csv',net)
    order=[c['id'] for c in CONFIGS]
    comparison=direction.set_index('model')[['history_seconds','accuracy','baseline_accuracy','logloss','baseline_logloss']]
    for side in SIDES:
        n=net[net.target.eq(f'return_{side}')].set_index('model')
        comparison[f'{side}_rmse_bps']=n.rmse_bps
        comparison[f'{side}_baseline_rmse_bps']=n.baseline_rmse_bps
    comparison=comparison.loc[order].reset_index()
    csv(OUT/'model_comparison.csv',comparison)
    fine=precision[precision.phase.eq('final')&~precision.predicted_positive_return_required].copy()
    csv(OUT/'signal_precision_final.csv',fine)
    mode=base.groupby('mode',as_index=False).agg(configurations=('model','size'),
        positive=('net_cny',lambda v:int(v.gt(0).sum())),negative=('net_cny',lambda v:int(v.lt(0).sum())),
        zero=('net_cny',lambda v:int(v.eq(0).sum())),best_net_cny=('net_cny','max'))
    csv(OUT/'strategy_modes.csv',mode)
    resources=pd.DataFrame([{k:v for k,v in read(p).items() if k!='files'} for p in sorted((OUT/'checkpoints').glob('*.json'))])
    csv(OUT/'training_resources.csv',resources)
    attribution=[]
    for r in selected.itertuples(index=False):
        t=pd.read_csv(OUT/'trades'/f'{r.id}_final_base.csv')
        for (day,side),g in t.groupby(['trade_date','direction']):
            attribution.append(dict(model=r.model,history_seconds=r.history_seconds,day=day,
                side='long' if side==1 else 'short',trades=len(g),wins=int(g.net_cny.gt(0).sum()),
                gross_cny=float(g.gross_cny.sum()),fee_cny=float(g.fee_cny.sum()),
                slippage_cny=float(g.slippage_cny.sum()),net_cny=float(g.net_cny.sum())))
    attribution=pd.DataFrame(attribution);csv(OUT/'selected_attribution.csv',attribution)
    probes=pd.read_csv(OUT/'history_dependence.csv')
    stress=final[final.id.eq(global_choice['id'])]
    main_result=stress[stress.stress.eq('base')].iloc[0]
    trades=pd.read_csv(OUT/'trades'/f"{global_choice['id']}_final_base.csv")
    fixed=[]
    for name in ['base','extra_half_tick','extra_fee20']:
        _,cost=scenarios(name)
        fixed.append(dict(stress=name,trades=len(trades),
            fixed_trade_net=float(trades.gross_cny.sum()-len(trades)*(cost.fee+cost.slippage)),
            full_replay_net=float(stress.loc[stress.stress.eq(name),'net_cny'].iloc[0])))
    fixed=pd.DataFrame(fixed);csv(OUT/'fixed_trade_cost_sensitivity.csv',fixed)
    meta,labels,_,_=load()
    example=meta[meta.trade_date.eq(DATES[0])].iloc[0]
    label_example=labels[labels.ts_ns.eq(example.ts_ns)].iloc[0]
    sheets={'模型窗口与评分':comparison,'提前选定策略':selected,'438项因子':pd.read_csv(OUT/'438_factor_catalog.csv'),
        '窗口完整覆盖':pd.read_csv(OUT/'window_coverage.csv'),'逐日标签':pd.read_csv(OUT/'label_distribution.csv'),
        '全部预测评分':scores,'方向和盈利信号命中':precision,'全部早期回测':early,'早期排序':pd.read_csv(OUT/'early_ranking.csv'),
        '全部最终回测':final,'最终逐日回测':pd.read_csv(OUT/'daily_final.csv'),'三类策略对照':mode,
        '选定逐日多空':attribution,'全局候选压力':stress,'固定成交费用影响':fixed,'全局候选逐笔':trades,
        '历史依赖探针':probes,'训练资源与边界':resources,'模型预测复现':pd.read_csv(OUT/'model_reproduction.csv'),
        '独立核验':pd.DataFrame([dict(检查=k,结果=str(v)) for k,v in audit.items()]),
        '冻结实验配置':pd.DataFrame([dict(项目=k,内容=json.dumps(v,ensure_ascii=False)) for k,v in read(OUT/'plan.json').items() if k not in ['code','source_inputs']])}
    workbook=OUT/'438因子多窗口_八秒方向与净收益率.xlsx'
    with pd.ExcelWriter(workbook,engine='openpyxl') as writer:
        for name,frame in sheets.items():
            frame=frame.copy()
            for col in frame:
                if pd.api.types.is_integer_dtype(frame[col]) and (frame[col].abs()>10**15).any():frame[col]=frame[col].astype(str)
            frame.to_excel(writer,sheet_name=name,index=False)
            ws=writer.sheets[name];ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
            for cell in ws[1]:
                cell.font=Font(bold=True,color='FFFFFF');cell.fill=PatternFill('solid',fgColor='235647')
                cell.alignment=Alignment(wrap_text=True)
            for j,col in enumerate(frame.columns,1):ws.column_dimensions[get_column_letter(j)].width=min(45,max(16,len(str(col))+3))
            if name=='冻结实验配置':
                ws.column_dimensions['B'].width=95
                for row in ws.iter_rows(min_row=2):
                    for cell in row:cell.alignment=Alignment(wrap_text=True,vertical='top')
                    ws.row_dimensions[row[0].row].height=88
    sequence=comparison[comparison.model.str.startswith('gru')].sort_values('history_seconds')
    fig,axes=plt.subplots(1,2,figsize=(11,4.2))
    axes[0].plot(sequence.history_seconds,sequence.accuracy*100,'o-',label='GRU',color='#217961')
    axes[0].plot(sequence.history_seconds,sequence.baseline_accuracy*100,'--',label='Past-majority baseline',color='#777777')
    axes[0].set_ylabel('Eight-second direction accuracy (%)');axes[0].legend(fontsize=8)
    for side,color in [('long','#217961'),('short','#bb4e4e')]:
        axes[1].plot(sequence.history_seconds,sequence[f'{side}_rmse_bps'],'o-',label=side,color=color)
        axes[1].plot(sequence.history_seconds,sequence[f'{side}_baseline_rmse_bps'],'--',color=color,alpha=.5)
    axes[1].set_ylabel('Eight-second net return RMSE (basis points)')
    axes[1].legend(fontsize=8);axes[1].set_title('Dashed: training-mean baseline')
    for ax in axes:ax.set_xlabel('Input history (seconds)');ax.set_xticks(list(CAPACITY));ax.grid(alpha=.2)
    fig.suptitle('438 factors at every snapshot; same dates, rows and eight-second target')
    fig.tight_layout();fig.savefig(OUT/'window_comparison.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4.5))
    g=selected.set_index('model').loc[order]
    ax.barh(g.index,g.final_net_cny,color=['#217961' if v>0 else '#b54848' for v in g.final_net_cny])
    ax.axvline(0,color='#777777',linewidth=.8)
    for i,r in enumerate(g.itertuples()):
        ax.text(50,i,f'{int(r.final_trades)} trades',va='center',fontsize=9)
    ax.set_xlim(min(-1000,g.final_net_cny.min()*1.12),1300)
    ax.set_xlabel('Net P&L (CNY), June 22-24');ax.set_title('Early-selected diagnostic recipes; fixed eight-second exits')
    ax.grid(axis='x',alpha=.2);fig.tight_layout();fig.savefig(OUT/'strategy_results.png',dpi=150);plt.close(fig)
    summary=dict(model_packages=24,configurations=8,features_per_snapshot=438,windows=list(CAPACITY),
        common_decision_rows=len(meta),early_replays=len(early),final_replays=len(final),
        gate_pass_candidates=int(pd.read_csv(OUT/'early_ranking.csv').gate_pass.sum()),formal_decision=selection['decision'],
        global_choice=global_choice,diagnostic_final_trades=int(main_result.trades),diagnostic_final_net=float(main_result.net_cny),
        selected_positive=int(selected.final_net_cny.gt(0).sum()),selected_negative=int(selected.final_net_cny.lt(0).sum()),
        selected_zero=int(selected.final_net_cny.eq(0).sum()),independent_unseen=False,
        report='02_研究文档/v33/438因子多窗口八秒方向与净收益率结果.md',
        workbook=str(workbook.relative_to(WORKSPACE)))
    dump(OUT/'summary.json',summary)
    lines=['# 438因子多窗口：八秒方向与净收益率实验结果','',
        '日期：2026-09-21；标的：SC2608。方案在训练前冻结，历史产物保留。','',
        '## 本轮完成与结论','',
        f'完成8种配置×3折，共24个模型包。每条快照完整438因子，比较当前、30秒、60秒、120秒输入，预测目标始终8秒。'
        f'共同决策域{len(meta):,}行；前两折{len(early)}次、后三日及压力{len(final)}次回测。','',
        f'前两折通过至少10笔且两日均盈利门槛的候选有{summary["gate_pass_candidates"]}个，冻结决定`{selection["decision"]}`。'
        f'提前选定的有成交诊断候选为`{global_choice["id"]}`，后三日{int(main_result.trades)}笔、{main_result.net_cny:+,.0f}元。'
        f'8个模型各自选定对照：{summary["selected_positive"]}盈利、{summary["selected_negative"]}亏损、{summary["selected_zero"]}零收益。', '',
        '七日行情都曾用于研究，后三日是时间在后的研究评价，不是新的独立未见数据。'
        '零成交不代表预测成功或策略盈利；同一行情上多模型成交不能当作独立成功次数。','',
        '## 1. 特征与一分钟历史如何进入模型','',
        '沿用已定义的438项因果因子，并重新计算每条历史记录中的36项成本相关因子。'
        '因子覆盖盘口、成交/持仓、价格动量与波动、历史状态及时间质量；完整清单见Excel。'
        '特征值仅从当前及过去计算，复用的因子定义及数据来源在冻结计划中记录。原始行情清洗沿用已审计的旧管线，本轮未重新解压原始数据。','',
        '一分钟输入是[t−60秒,t]内每条快照的438维向量序列，最多121条，另加每条快照的真实年龄、间隔和存在标记。'
        '30秒和120秒分别同样处理，不以窗口平均值、少数原始字段或抽取几行替代。'
        '出现缺因子行、原始行情异常连续块改变或断流时，历史从新块重建；超容量不截断，而是拒绝预测。','',
        '为消除覆盖域差异，所有模型均使用具有完整120秒历史的同一批时点。'
        '当前树只接收当前438项因子，GRU0仍使用相同网络结构但输入一条快照；GRU30/60/120为同结构窗口配对。'
        '60秒TCN用六层扩张卷积覆盖全部窗口，60秒LSTM作为门控结构对照。共享投影压缩每条快照，但不是在投影前删除历史行。','',
        table(pd.DataFrame([dict(model=c['id'],history_seconds=c['seconds'],factors_per_snapshot=438,
            capacity=CAPACITY[c['seconds']],input_type='current tree' if c['kind'] in ['cat','lgb'] else 'full snapshot sequence') for c in CONFIGS])),'',
        '## 2. 涨跌和净收益率标签','',
        '8秒方向：目标时刻及之前最后中价减当前中价；≥1跳为上涨，≤−1跳为下跌，其余横盘。'
        '终点最多陈旧1秒、目标后2秒内需收到确认，期间无超过2秒的报价缺口。','',
        '8秒净收益：当前提交订单，100ms后首个报价尝试成交；t+8秒发出平仓请求，再计100ms延迟后按对手报价成交。'
        '多头净盈亏=(退出bid−开仓ask)×1,000−120；空头=(开仓bid−退出ask)×1,000−120。'
        '120元来自开仓20、平仓0、开平各半跳50元；买卖价差已反映在报价毛收益，不重复扣。','',
        '净收益率=净盈亏/（当前中价×1,000）；以基点建模，1基点=0.01%。分母在发出预测时已知，'
        '不使用尚未发生的成交价或未知保证金比例。该值为合约名义金额收益率，不是杠杆或保证金收益率。'
        '例如中价500元、名义金额50万元，120元固定成本相当于2.4基点，另有报价价差。','',
        '模型预测基点值在回测时乘当前名义金额/10,000还原元/手，再检查0/50/100元入场门槛。'
        '取消开仓记0、不收费；无法平仓或断流的未来标签仅在训练/评分中排除，实际开仓不得提前查阅未来有效性。'
        '本轮目标是固定8秒退出的经济收益，不是8秒内最高可实现利润。','',
        '## 3. 时间验证与训练预算','',
        '15/16训练→17，15/16/17训练→18；仅凭17/18冻结模型、门槛与策略；再15～18重训→22/23/24。'
        '各模型先按当前资格取每2秒首个训练锚点，再检查其标签，锚点内部的历史快照全保留。'
        '训练标签实际完成时刻加10秒早于下一折；训练日总权重相同。相邻标签重叠，因此记录数不是独立样本数。','',
        '网络内部只用训练折最后20%时间选择轮次，隔离120秒历史重叠和未结束标签，再对整个训练折重新拟合。'
        '标准化均值与方差只用训练锚点，arcsinh压缩极端值后逐快照输入；没有使用最终日期拟合转换或调参。'
        '网络共享32维投影、32维隐层，最多8轮、耐心2轮；收益损失按5基点缩放，另加0.25倍方向交叉熵。'
        '树模型CatBoost300轮、LightGBM220轮，均深度4。这个有限训练预算的结论不能推广为所有网络结构无效。','',
        '## 4. 方向与净收益率评分','',table(comparison),'',
        '准确率须与相同评价域的训练期多数类基准比较，LogLoss越低越好；净收益率RMSE单位为基点，越低越好。'
        '长历史模型是否改善，优先查看同结构GRU各窗口之间的配对，不能只比较最高的单个分数。','',
        '![GRU窗口配对](../../04_实验结果/v33_438因子多窗口八秒目标/window_comparison.png)','',
        '## 5. 看涨/看跌与扣费盈利命中率','',
        '以下统一使用方向类别概率>0.5且为最大类别的信号，在方向和净收益标签均有效的交集计算。'
        'unknown为无法判断的未来路径；取消入场保留在分母并计未盈利。三列分别为8秒方向正确、8秒扣费盈利、两者同时成立。'
        '未交易的相邻预测也包含在内，信号重叠，不能当作策略胜率。完整0/0.5/0.6门槛及正收益联合条件保存在Excel中。','',
        table(fine[fine.probability_threshold.eq(.5)][['model','history_seconds','side','signals','evaluable','unknown',
            'direction_hits','profit_hits','both_hits','direction_precision','profit_precision','both_precision']]),'',
        '## 6. 匹配8秒的真实顺序回测','',
        '策略分别使用方向概率>0.5/0.6、预测净收益>0/50/100元以及同方向联合过滤。'
        '统一固定8秒申请退出，不额外加入单笔止盈止损。单手单仓、平仓后冷却2秒、每日最多30次开仓；'
        '累计已实现或持仓最不利净值触及−2,000元后停止新订单，当前持仓仍可能使最终亏损超过2,000元。','',
        table(selected[['model','history_seconds','mode','early_trades','early_net_cny','gate_pass',
            'final_trades','final_net_cny','final_mtm_drawdown']]),'',
        '![策略对照](../../04_实验结果/v33_438因子多窗口八秒目标/strategy_results.png)','',
        '全部88种基准组合分布：','',table(mode),'',
        '全局提前选定诊断候选的完整压力回放：','',table(stress[['stress','trades','net_cny','mtm_drawdown']]),'',
        '额外费用可能使日停开提前发生，完整回放少交易后亏损可能减少；这不表示同一批交易因加费变好。'
        '固定原开平仓时点的纯费用影响如下，延迟变化必须重新撮合：','',table(fixed),'',
        '## 7. 历史使用与独立核验','',
        '历史探针在201个预先等间隔选定的最终时点，将训练好的模型输入截短为当前或最近30秒，'
        '与完整窗口输出比较，不重新训练、不参与选模。输出变化说明对历史输入敏感；变化很小提示远端信息影响弱。'
        '截短也会改变状态初始化，不能将这项探针单独当作远端历史的稳定经济贡献。','',
        table(probes),'',table(pd.DataFrame([dict(检查=k,结果=str(v)) for k,v in audit.items()])),'',
        '独立成交复演覆盖全部最终基准和压力方案，早期账本逐份核对现金关系；模型输入、冻结选择及标签与来源文件哈希均核验。'
        '本轮只模拟快照级成交，没有订单队列数据；费用与滑点为题设条件。历史窗口实现正确并不保证交易有优势。','',
        '## 文件入口','',
        '- [训练前冻结方案](438因子多窗口八秒目标实验方案.md)',
        '- [完整Excel](../../04_实验结果/v33_438因子多窗口八秒目标/438因子多窗口_八秒方向与净收益率.xlsx)',
        '- [模型窗口评分](../../04_实验结果/v33_438因子多窗口八秒目标/model_comparison.csv)',
        '- [方向与盈利命中率](../../04_实验结果/v33_438因子多窗口八秒目标/direction_profit_precision.csv)',
        '- [完整因子清单](../../04_实验结果/v33_438因子多窗口八秒目标/438_factor_catalog.csv)',
        '- [代码与运行顺序](../../05_代码/运行根目录/research_v33/README.md)','']
    write(WORKSPACE/summary['report'],'\n'.join(lines))
    write(OUT/'README.md','# v33 438因子、多窗口、8秒目标\n\n'
        '[完整报告](../../02_研究文档/v33/438因子多窗口八秒方向与净收益率结果.md) · '
        '[完整Excel](438因子多窗口_八秒方向与净收益率.xlsx) · [模型配对](model_comparison.csv)\n\n'
        f'24模型包，176次早期与112次最终回放；正式决定{selection["decision"]}。'
        '过去0/30/60/120秒完整438因子，目标始终8秒方向和扣费后名义收益率。七日重复研发，非新独立测试。\n')
    print('REPORT',summary,flush=True)


if __name__=='__main__':main()
