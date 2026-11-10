"""Deliver the feature-first experiment design, all scores and trading evidence."""
from common32 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from openpyxl.styles import Font,PatternFill,Alignment
from openpyxl.utils import get_column_letter


def feature_description(name):
    meanings={'spread':'一档买卖价差，单位跳',
        'imbalance1':'一档买卖挂单量差/和','imbalance3':'前三档买卖挂单量差/和',
        'imbalance5':'五档买卖挂单量差/和','weighted_imbalance':'按档位距离倒数加权的五档不平衡',
        'micro_offset':'以对侧挂单量加权的微价格相对中价，单位跳',
        'log_depth1':'一档双侧深度的log(1+x)','log_depth5':'五档双侧深度的log(1+x)',
        'bid_top_share':'买一占五档买量比例','ask_top_share':'卖一占五档卖量比例',
        'bid_width':'买一与买五价差，单位跳','ask_width':'卖五与卖一价差，单位跳',
        'last_mid_offset':'最新成交价相对中价，单位跳','quote_gap':'距离上一快照的秒数',
        'history_age':'当前连续块已观测长度，上限300秒'}
    if name in meanings:return meanings[name]
    prefix,seconds=name.rsplit('_',1)
    meaning={'momentum':'当前中价减窗口起点之前最近中价，单位跳',
        'rv':'窗口中价逐次变化平方和开方，单位跳','range':'窗口已知最高中价减最低中价',
        'location':'当前中价在历史高低区间的位置，无波动时为0.5',
        'efficiency':'净价格变化/（累计绝对变化+1跳）',
        'log_volume':'窗口成交增量log(1+x)','signed_volume_ratio':'成交量乘最新价相对中价符号，除以成交量+1',
        'oi_per_volume':'持仓量变化/（成交量+1）','ofi_per_depth':'基于一档价格/深度变化的OFI总和/（平均深度+1）',
        'quote_updates':'每秒一档报价更新次数','spread_mean':'平均买卖价差',
        'imbalance_mean':'平均一档量不平衡','micro_mean':'平均微价格偏移',
        'imbalance_shift':'当前一档不平衡减历史均值',
        'momentum_cost':'历史净移动/（当前价差+1.2跳）','range_cost':'历史振幅/（当前价差+1.2跳）',
        'rv_cost':'历史波动/（当前价差+1.2跳）',
        'pressure_excess':'一档不平衡×max(历史振幅-当前价差-1.2跳,0)',
        'flow_excess':'有符号成交量比例×max(历史振幅-当前价差-1.2跳,0)'}
    return f'过去{seconds}秒：{meaning[prefix]}'


def table(frame):
    if not len(frame):return '无记录。'
    frame=frame.copy()
    for c in frame:
        if pd.api.types.is_float_dtype(frame[c]):
            frame[c]=frame[c].map(lambda x:'' if pd.isna(x) else f'{x:.4f}')
        elif pd.api.types.is_bool_dtype(frame[c]):
            frame[c]=frame[c].map({True:'是',False:'否'})
    return frame.to_markdown(index=False,disable_numparse=True)


def write(path,text):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(text,encoding='utf-8')


def main():
    assert read(OUT/'audit.json')['passed']
    selection=read(OUT/'selection.json')
    global_choice=selection['global_choice']
    early=pd.read_csv(OUT/'strategies_early.csv')
    final=pd.read_csv(OUT/'strategies_final.csv')
    base=final[final.stress.eq('base')].set_index('id')
    mode_summary=base.groupby('mode',as_index=False).agg(configurations=('model','size'),
        positive=('net_cny',lambda v:int(v.gt(0).sum())),
        negative=('net_cny',lambda v:int(v.lt(0).sum())),
        zero=('net_cny',lambda v:int(v.eq(0).sum())),maximum_net_cny=('net_cny','max'))
    csv(OUT/'strategy_mode_summary.csv',mode_summary)
    chosen=pd.DataFrame(selection['choices']).rename(columns={'net_cny':'early_net_cny','trades':'early_trades'})
    for name in ['trades','net_cny','mtm_drawdown','win_rate','gross_cny']:
        if name in base:chosen[f'final_{name}']=chosen.id.map(base[name])
    csv(OUT/'selected_results.csv',chosen)
    scores=pd.concat([pd.read_csv(p) for p in sorted((OUT/'checkpoints').glob('*_scores.csv'))],ignore_index=True)
    csv(OUT/'prediction_scores.csv',scores)
    direction=scores[scores.phase.eq('final')&scores.day.eq('all')&scores.target.eq('direction')].copy()
    economics=scores[scores.phase.eq('final')&scores.day.eq('all')&scores.target.ne('direction')].copy()
    economics['rmse_improvement_ticks']=economics.baseline_rmse_ticks-economics.rmse_ticks
    ablation=[]
    for h in HORIZONS:
        d=direction[direction.horizon.eq(h)].set_index('model')
        e=economics[economics.horizon.eq(h)].groupby('model').rmse_ticks.mean()
        ablation.append(dict(horizon=h,
            dynamic_minus_snapshot_accuracy_pp=100*(d.loc['lgb_dynamic','accuracy']-d.loc['lgb_snapshot','accuracy']),
            cost_minus_dynamic_accuracy_pp=100*(d.loc['lgb_cost','accuracy']-d.loc['lgb_dynamic','accuracy']),
            dynamic_minus_snapshot_rmse_ticks=e['lgb_dynamic']-e['lgb_snapshot'],
            cost_minus_dynamic_rmse_ticks=e['lgb_cost']-e['lgb_dynamic']))
    ablation=pd.DataFrame(ablation)
    csv(OUT/'feature_ablation.csv',ablation)
    csv(OUT/'direction_final.csv',direction)
    csv(OUT/'net_prediction_final.csv',economics)
    meta,_,labels=load()
    label_rows=[]
    for sample,dates in [('training_15_16',DATES[:2]),('later_22_24',DATES[4:])]:
        mask=meta.trade_date.isin(dates)
        for h in HORIZONS:
            d=labels.loc[mask&labels[f'direction_valid_{h}'],f'direction_{h}']
            record=dict(sample=sample,horizon=h,up_rate=float(d.eq(2).mean()),
                down_rate=float(d.eq(0).mean()),flat_rate=float(d.eq(1).mean()),direction_rows=len(d))
            for side,cls in [('long',2),('short',0)]:
                y=labels.loc[mask,f'net_{h}_{side}'].dropna()
                correct=mask&labels[f'direction_{h}'].eq(cls)&labels[f'net_valid_{h}']&labels[f'filled_{h}']
                true_correct=labels.loc[correct,f'net_{h}_{side}']
                record.update({f'{side}_positive_rate':float(y.gt(0).mean()),f'{side}_mean_cny':float(y.mean()),
                    f'{side}_direction_right_n':len(true_correct),
                    f'{side}_right_but_loss_rate':float(true_correct.le(0).mean())})
            label_rows.append(record)
    label_summary=pd.DataFrame(label_rows)
    csv(OUT/'label_economics.csv',label_summary)
    attribution=[]
    for r in chosen.itertuples(index=False):
        trades=pd.read_csv(OUT/'trades'/f'{r.id}_final_base.csv')
        for (day,side),g in trades.groupby(['trade_date','direction']):
            attribution.append(dict(id=r.id,model=r.model,horizon=r.horizon,day=day,
                side='long' if side==1 else 'short',trades=len(g),gross_cny=float(g.gross_cny.sum()),
                fee_cny=float(g.fee_cny.sum()),slippage_cny=float(g.slippage_cny.sum()),
                net_cny=float(g.net_cny.sum()),wins=int(g.net_cny.gt(0).sum())))
    attribution=pd.DataFrame(attribution)
    csv(OUT/'selected_attribution.csv',attribution)
    catalog=pd.read_csv(OUT/'feature_catalog.csv').fillna('')
    catalog['原理与定义']=catalog.feature.map(feature_description)
    csv(OUT/'特征定义.csv',catalog)
    audit=read(OUT/'audit.json')
    resource=pd.DataFrame([{k:v for k,v in read(p).items() if k!='files'}
                           for p in sorted((OUT/'checkpoints').glob('*.json'))])
    csv(OUT/'training_resources.csv',resource)
    active=final[final.id.eq(global_choice['id'])]
    diagnostic=active[active.stress.eq('base')].iloc[0]
    fixed=[]
    original=pd.read_csv(OUT/'trades'/f"{global_choice['id']}_final_base.csv")
    for stress in ['base','extra_half_tick','extra_fee20']:
        _,cost=scenarios(stress)
        fixed.append(dict(stress=stress,trades=len(original),
            fixed_trades_net_cny=float(original.gross_cny.sum()-len(original)*(cost.fee+cost.slippage)),
            full_replay_net_cny=float(active.loc[active.stress.eq(stress),'net_cny'].iloc[0])))
    fixed=pd.DataFrame(fixed)
    csv(OUT/'fixed_trade_cost_sensitivity.csv',fixed)
    sheets={'实验配置':pd.DataFrame([dict(项目=k,内容=json.dumps(v,ensure_ascii=False)) for k,v in read(OUT/'plan.json').items() if k not in ['code','inputs']]),
        '110项特征定义':catalog,'训练期特征分布':pd.read_csv(OUT/'feature_training_distribution.csv'),
        '特征覆盖':pd.read_csv(OUT/'feature_coverage.csv'),'逐日标签分布':pd.read_csv(OUT/'label_distribution.csv'),
        '方向与净收益关系':label_summary,'全部预测评分':scores,'后三日方向评分':direction,
        '后三日净收益评分':economics,'特征增量配对':ablation,'训练资源与隔离':resource,'前两折策略':early,
        '早期候选排序':pd.read_csv(OUT/'early_ranking.csv'),'冻结选定结果':chosen,'后三日全部策略':final,
        '三类策略全量结果':mode_summary,
        '后三日逐日策略':pd.read_csv(OUT/'daily_final.csv'),'选定策略多空归因':attribution,
        '全局候选压力':active,'固定成交成本影响':fixed,'全局候选逐笔':original,
        '独立核验':pd.DataFrame([dict(检查=k,结果=str(v)) for k,v in audit.items()])}
    workbook=OUT/'新成本5至10秒_特征标签模型与回测.xlsx'
    with pd.ExcelWriter(workbook,engine='openpyxl') as writer:
        for name,frame in sheets.items():
            frame=frame.copy()
            for col in frame:
                if pd.api.types.is_integer_dtype(frame[col]) and (frame[col].abs()>10**15).any():frame[col]=frame[col].astype(str)
            frame.to_excel(writer,sheet_name=name,index=False)
            ws=writer.sheets[name];ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
            for cell in ws[1]:
                cell.font=Font(bold=True,color='FFFFFF');cell.fill=PatternFill('solid',fgColor='31594E')
                cell.alignment=Alignment(wrap_text=True)
            for j,col in enumerate(frame.columns,1):
                ws.column_dimensions[get_column_letter(j)].width=min(48,max(16,len(str(col))+3))
            if name in ['110项特征定义','实验配置']:
                for row in ws.iter_rows(min_row=2):
                    for cell in row:cell.alignment=Alignment(wrap_text=True,vertical='top')
                    ws.row_dimensions[row[0].row].height=48 if name=='110项特征定义' else 95
                ws.column_dimensions['B' if name=='实验配置' else 'E'].width=85
    colors=['#227560','#4778a8','#bc4e4e','#8b6ca6','#a87526']
    discovery=label_summary[label_summary['sample'].eq('training_15_16')]
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    bottom=np.zeros(len(HORIZONS))
    for name,color in [('down_rate',colors[2]),('flat_rate','#aaaeb5'),('up_rate',colors[0])]:
        heights=discovery[name].to_numpy()*100
        axes[0].bar(HORIZONS,heights,bottom=bottom,color=color,label=name.replace('_rate',''))
        bottom+=heights
    axes[0].set_ylabel('Direction labels (%)');axes[0].legend(ncol=3,fontsize=9)
    axes[0].set_title('Direction is midpoint movement, with a one-tick neutral band')
    for side,color in [('long',colors[0]),('short',colors[2])]:
        axes[1].plot(HORIZONS,discovery[f'{side}_positive_rate']*100,marker='o',color=color,label=side)
    axes[1].set_ylabel('Hypothetical positive net labels (%)');axes[1].legend()
    axes[1].set_title('After bid/ask and 120 CNY; overlapping labels')
    for ax in axes:ax.set_xlabel('Forecast and exit horizon (seconds)');ax.set_xticks(HORIZONS)
    fig.suptitle('Discovery dates June 15-16 only');fig.tight_layout()
    fig.savefig(OUT/'label_economics.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for config,color in zip(SPECS,colors):
        g=direction[direction.model.eq(config['id'])].sort_values('horizon')
        axes[0].plot(g.horizon,g.accuracy*100,marker='o',label=config['id'],color=color)
        g=chosen[chosen.model.eq(config['id'])].sort_values('horizon')
        axes[1].plot(g.horizon,g.final_net_cny,marker='o',label=config['id'],color=color)
    baseline=direction[direction.model.eq('linear_cost')].sort_values('horizon')
    axes[0].plot(baseline.horizon,baseline.baseline_accuracy*100,linestyle='--',color='#555555',label='past-majority baseline')
    axes[0].set_ylabel('Three-class accuracy (%)');axes[0].set_title('Prediction quality: June 22-24')
    axes[1].axhline(0,color='#777777',linewidth=.8);axes[1].set_ylabel('Net P&L (CNY)')
    axes[1].set_title('Thresholds and mode selected using June 17-18')
    for ax in axes:ax.set_xlabel('Horizon (seconds)');ax.set_xticks(HORIZONS);ax.grid(alpha=.2)
    axes[0].legend(fontsize=8);fig.tight_layout();fig.savefig(OUT/'prediction_and_strategy.png',dpi=150);plt.close(fig)
    summary=dict(model_packages=len(resource),estimator_fits=int(resource.estimator_fits.sum()),
        feature_count=110,feature_groups=dict(snapshot=15,dynamic=85,cost=110),horizons=HORIZONS,
        decision_rows=len(meta),early_replays=len(early),final_replays=len(final),
        gate_pass_candidates=int(pd.read_csv(OUT/'early_ranking.csv').gate_pass.sum()),
        frozen_global_choice=global_choice,formal_decision=selection['decision'],
        diagnostic_final_trades=int(diagnostic.trades),diagnostic_final_net=float(diagnostic.net_cny),
        chosen_positive=int(chosen.final_net_cny.gt(0).sum()),chosen_negative=int(chosen.final_net_cny.lt(0).sum()),
        chosen_zero=int(chosen.final_net_cny.eq(0).sum()),independent_unseen=False,
        report='02_研究文档/v32/新成本5至10秒实验设计与结果.md',
        workbook=str(workbook.relative_to(WORKSPACE)))
    dump(OUT/'summary.json',summary)
    lines=['# 新成本5至10秒实验设计与结果','',
        '日期：2026-09-21。标的：SC2608。流程按特征工程、标签构造、前推训练、策略回测依次执行。','',
        '## 结果先读','',
        f'完成110项新特征、5/6/7/8/9/10秒六个期限、{len(resource)}个模型包（{summary["estimator_fits"]}次估计器拟合），'
        f'早期{len(early)}次、后三日及压力{len(final)}次策略回放。独立核验通过。','',
        f'前两折通过“至少10笔、两日均盈利、无未平仓异常”的候选数为{summary["gate_pass_candidates"]}。'
        f'冻结决定为`{selection["decision"]}`。早期诊断候选`{global_choice["id"]}`，'
        f'前两折{global_choice["trades"]}笔、{global_choice["net_cny"]:+,.0f}元；'
        f'后三日{int(diagnostic.trades)}笔、{diagnostic.net_cny:+,.0f}元。'
        '未通过门槛的诊断交易不视为正式策略交易。','',
        f'每个模型/期限按前两折选择模式与门槛，共30个对照：后三日{summary["chosen_positive"]}个盈利、'
        f'{summary["chosen_negative"]}个亏损、{summary["chosen_zero"]}个零收益。'
        '不同配置交易可能重叠，不能累计为独立成功次数。','',
        '30个提前选定的有成交诊断方案均为方向分支；净收益及联合方案仍完整列入全部回测表，'
        '不能将这些方向分支的亏损概括为所有净收益方案都亏损。三类策略的全部330个基准结果如下；'
        '仅有的两个盈利净收益分支各1笔、+80元，未达到提前设定的成交数和跨日稳定性门槛。','',
        table(mode_summary),'',
        '七个日期都曾参与研发，后三日仅为按时间在后的研究评价，不能称为新独立测试。','',
        '## 1. 新成本与实验目标','',
        '每手开仓20元、平仓0元，开平每次各0.5跳。SC一跳=0.1×1,000=100元，往返费用及滑点=120元=1.2跳。'
        '买卖价差由实际买ask、卖bid体现，不能重复扣。报价不改成半跳，滑点单独按现金结算。','',
        '本轮只研究5至10秒、每秒一个期限，预测与固定平仓期限逐项匹配。'
        '涨跌分类回答中价是否移动，净收益回归回答提交这一方向的订单能否覆盖成本；两者独立建模再组合。','',
        '## 2. 第一步：特征工程','',
        '从既有清洗管线保留的282,244条有效五档快照重新计算，本轮没有沿用旧模型分数或438因子矩阵。'
        '沿用历史行情清洗与时段识别，不重新解压审计原始文件。任何坏盘口、计数回退、时段变化或超过5秒断流都重置历史；'
        '连续30秒预热后，当前价差≤3跳且距离固定时段收盘>20秒才能成为决策点。未来标签不参与该筛选。','',
        table(pd.read_csv(OUT/'feature_coverage.csv')),'',
        '|对照|累计维度|内容与目的|','|---|---:|---|',
        '|snapshot|15|当前价差、1/3/5档不平衡、微价格、深度与盘口宽度、当前历史长度|',
        '|dynamic|85|加入过去1/3/5/10/30秒动量、波动、振幅、位置、OFI、成交量、持仓量与盘口变化|',
        '|cost|110|加入历史移动/当前总成本、振幅/成本，以及覆盖成本后的压力与流量交互|','',
        '前三组是嵌套输入，不是15+85+110项独立因子。成本交互是对已知特征的重表达，不提供新的未来信息；'
        '用同一种LightGBM对照其增量，避免把算法变化误认为特征效果。','',
        '所有窗口只含当前及过去观测，时间按接收纳秒排序，以真实秒数搜索，未把固定行数当作秒数。'
        '本轮使用窗口统计特征，不是把每条历史快照展开输入时序网络。成交方向是最新成交价与中价比较的代理，不能称为逐笔主动买卖真值。'
        '缺失未来数据不做回填；不使用整日最终高低点、结算价、未来成交结果和旧预测。','',
        '训练期分布仅取15/16日。标准化只拟合当前折训练集。特征组、窗口与模型预算在读策略结果前固定。'
        '全部110项定义见[特征定义CSV](../../04_实验结果/v32_新成本短周期重建/特征定义.csv)。','',
        '## 3. 第二步：分别构造涨跌和净收益标签','',
        '对每个h∈{5,6,7,8,9,10}：Δmid_h=mid(t+h)-mid(t)，其中终点取不晚于t+h的最近报价。'
        'Δmid≥1跳为上涨，≤−1跳为下跌，中间为横盘；半跳变化属于横盘，不能强行分成上涨或下跌。'
        '终点报价陈旧不得超过1秒，需在目标时点后2秒内收到确认报价，期间任何报价断流不得超过2秒。','',
        '净收益使用另一套可执行标签：在t提交订单，t+100ms之后首个可用报价尝试成交，2秒超时；'
        '在t+h发起退出，t+h+100ms之后首个报价平仓。多头净收益=(退出bid-开仓ask)×1,000−120；'
        '空头净收益=(开仓bid-退出ask)×1,000−120。取消开仓记零收益、不收费；已开仓却无法及时平仓或期间断流的标签标为无效，不填成零。','',
        '净收益单位在原始标签中为元，在回归中除以100转换为跳。盈利事件由净收益>0派生，仅用于评分。'
        '本轮未额外训练盈利概率模型，因此不能把净收益预测称为校准后的胜率。','',
        '静止的一跳盘口往返亏220元；中价上涨1跳仍可能做多亏120元。'
        '下面同时记录方向正确但对应方向仍无法获利的比例，按逐点假想订单统计，不是实际策略胜率。','',
        table(label_summary[['sample','horizon','long_positive_rate','short_positive_rate',
            'long_right_but_loss_rate','short_right_but_loss_rate']]),'',
        '![训练期标签经济性](../../04_实验结果/v32_新成本短周期重建/label_economics.png)','',
        '## 4. 第三步：前推训练与独立任务评分','',
        '15/16训练→17验证；15/16/17训练→18验证；仅按17/18选择；再15～18重训→22/23/24评价。'
        '先按当前已知条件取每时段每2秒首个锚点，再剔除无效训练标签，不用未来有效性去同桶中另挑样本。'
        '训练标签最后实际确认/成交时刻与下一折边界之间至少隔离10秒，相邻标签依然重叠，不称为独立样本。','',
        '每个模型与期限同时训练一个三分类方向模型和双侧净收益回归。'
        '线性基准为标准化逻辑回归+Ridge；LightGBM比较三组特征，220轮、深度4、最多15叶、最少叶样本150；'
        'CatBoost完整成本组300轮、深度4、学习率0.04。各日总权重相同，无随机打乱时间切分，无最终日期调参。','',
        '方向分别报告准确率、平衡准确率、LogLoss和训练期类别先验基准；净收益分别报告RMSE、MAE、训练期常数均值基准、'
        '盈利事件AP以及预测净收益>0区域的真实经济性。所有模型评分见Excel，不能用一个方向准确率替代交易评价。','',
        table(direction[['model','horizon','accuracy','baseline_accuracy','logloss','baseline_logloss']]),'',
        '同算法、同样本特征增量如下：准确率差为百分点，正值更好；净收益RMSE差为跳，负值更好。'
        '收益RMSE在多空两侧等权平均。预测指标增量须和后面的成交收益分别判断。','',
        table(ablation),'',
        '## 5. 第四步：匹配期限的策略回测','',
        '每种模型/期限比较三类入场：方向概率超过0.5或0.6且该类为最大概率；双侧预测中较高净收益超过0/0.5/1跳；'
        '以及同方向同时满足两者。所有门槛在计划中预先固定，方向对照并不保证覆盖费用。'
        '每个模型/期限11种组合，共330种；前两折660次，冻结30个分组候选后再评价全部330个基准及候选压力场景。','',
        '执行为单手单仓、100ms延迟、入场价差≤3跳、2秒冷却、每日最多30次开仓。'
        '退出严格匹配5至10秒固定期限，不另加单笔止盈止损。日累计已实现或持仓最不利净值触及−2,000元后停止新开仓，'
        '当前订单仍按既定期限退出，所以实际亏损可能超过2,000元。'
        '标签无效时策略照常根据当时信号处理，晚平仓和未平仓由实际回放记录。','',
        '候选资格要求两日前推都盈利、总计至少10笔且无未平仓异常；排序为净收益−0.25×最大单日盯市回撤。'
        '无合格方案时保留空仓决定，并另外展示满足成交数的诊断候选，避免用零成交冒充盈利。','',
        table(chosen[['model','horizon','mode','early_trades','early_net_cny','gate_pass','final_trades','final_net_cny','final_mtm_drawdown']]),'',
        '![预测与策略分别评价](../../04_实验结果/v32_新成本短周期重建/prediction_and_strategy.png)','',
        '全局提前选定诊断候选的压力结果：','',
        table(active[['model','horizon','mode','stress','trades','net_cny','mtm_drawdown']]),'',
        '费用增加可能提前触发日停开，导致完整回测笔数减少、账面亏损反而缩小；这不代表加费改善了同一批交易。'
        '固定原开平仓时点单独扣费的结果如下，延迟压力仍须重新撮合，未按固定成交换算：','',
        table(fixed),'',
        '## 6. 核验、局限与下一轮依据','',
        table(pd.DataFrame([dict(检查=k,结果=str(v)) for k,v in audit.items()])), '',
        '独立执行审计覆盖后三日全部基准及候选压力场景；早期所有账本校验现金恒等式。'
        '报价撮合仅基于快照，无逐笔队列重建；半跳滑点为题设假设。'
        '记录的涨跌与收益统计受当前样本覆盖和重复研究影响，未证明其他合约、日期或行情下可以盈利。','',
        '下一轮的参数或结构变化应在新实验中预先固定。先看净收益回归是否持续胜过训练期常数，以及正净预测区是否真正覆盖成本；'
        '再考虑条件盈亏分解或更细成交建模。不能因为后三日个别组合赚钱就事后改写前两折选定结果。','',
        '## 文件入口','',
        '- [完整Excel](../../04_实验结果/v32_新成本短周期重建/新成本5至10秒_特征标签模型与回测.xlsx)',
        '- [全部预测评分](../../04_实验结果/v32_新成本短周期重建/prediction_scores.csv)',
        '- [前两折选定结果](../../04_实验结果/v32_新成本短周期重建/selected_results.csv)',
        '- [独立核验](../../04_实验结果/v32_新成本短周期重建/audit.json)',
        '- [代码与运行顺序](../../05_代码/运行根目录/research_v32/README.md)','']
    write(WORKSPACE/summary['report'],'\n'.join(lines))
    write(OUT/'README.md','# v32 新成本短周期重建\n\n'
        '[实验设计与结果](../../02_研究文档/v32/新成本5至10秒实验设计与结果.md) · '
        '[完整Excel](新成本5至10秒_特征标签模型与回测.xlsx) · [冻结选定结果](selected_results.csv)\n\n'
        f'110项特征、六个期限、90个模型包；早期{len(early)}次、后三日{len(final)}次回放。'
        f'提前冻结决定：{selection["decision"]}。七日均已反复研究，不是独立新测试。\n')
    print('REPORT',summary,flush=True)


if __name__=='__main__':main()
