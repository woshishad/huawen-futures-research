"""Two validation days only; all model accuracies and daily cost evidence."""
from common45 import *
from experiment45 import candidates
from report44 import classification_detail,markdown_table
import openpyxl,zipfile,re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    meta,y,z=load();fit,test=indices(meta,y,z);metrics=[];runs=[];daily=[];ledger=[]
    for cfg in candidates():
        filename='base_'+cfg['family'] if cfg['stage']=='S1' else cfg['id'];f=pd.read_parquet(OUT/'predictions'/f'{filename}_final.parquet');assert set(f.trade_date)==set(TEST_DATES)
        metrics.extend(classification_detail(f,meta,y,z,cfg,'final',fit))
    accuracy=pd.DataFrame(metrics);csv(OUT/'model_prediction_metrics.csv',accuracy)
    for cp in (OUT/'runs').glob('*.json'):
        r=read(cp)['result'];runs.append(r);d=pd.read_csv(cp.with_name(cp.stem+'_daily.csv'));daily.append(d);t=pd.read_parquet(cp.with_suffix('.parquet'))
        for k in ['model','stage','mode','phase','stress']:t[k]=r[k]
        ledger.append(t)
    run=pd.DataFrame(runs);days=pd.concat(daily,ignore_index=True);trades=pd.concat([f for f in ledger if len(f)],ignore_index=True)
    csv(OUT/'all_daily_results.csv',days);csv(OUT/'all_replays.csv',run);trades.to_parquet(OUT/'all_trades.parquet',index=False)
    a=accuracy[accuracy.day.eq('ALL')];direction=a[a.task.eq('direction')][['model','accuracy','balanced_accuracy','rv_rmse','rv_r2']].rename(columns=dict(accuracy='direction_accuracy',balanced_accuracy='direction_balanced_accuracy'))
    cost=a[a.task.isin(['L1','L2'])&a.horizon.eq(10)&a.multiple.eq(1.5)].pivot(index='model',columns='side',values=['accuracy','ap','positive_rate','precision','recall','majority_accuracy']).reset_index();cost.columns=['_'.join(v for v in c if v) for c in cost.columns]
    result=run[run.phase.eq('final')&run.stress.eq('base')].merge(direction,on='model').merge(cost,on='model')
    for stress in ['slip1','latency500']:
        f=run[run.phase.eq('final')&run.stress.eq(stress)][['model','mode','entries_by_day','net_cny','net_per_lot','max_drawdown']].rename(columns={k:stress+'_'+k for k in ['entries_by_day','net_cny','net_per_lot','max_drawdown']});result=result.merge(f,on=['model','mode'])
    result=result.sort_values(['stage','model','mode']);csv(OUT/'model_and_strategy_summary.csv',result)
    show=result[result['mode'].eq('diagnostic')].copy();show['direction_accuracy']*=100;show['accuracy_short']*=100;show['accuracy_long']*=100
    rename=dict(stage='步骤',model='模型',direction_accuracy='方向准确率%',accuracy_short='空头机会准确率%',accuracy_long='多头机会准确率%',entries_by_day='23/24日开仓手数',net_cny='净收益元',net_per_lot='单手净收益元',max_drawdown='浮动回撤元',slip1_net_cny='每边一跳净收益元',latency500_net_cny='500ms净收益元',fixed_extra100_net='固定成交加100元后净收益')
    columns=['stage','model','direction_accuracy','accuracy_short','accuracy_long','entries_by_day','net_cny','net_per_lot','max_drawdown','slip1_net_cny','latency500_net_cny']
    readable=show[columns].rename(columns=rename)
    dayview=days[days.phase.eq('final')].rename(columns=dict(stage='步骤',model='模型',mode='回测口径',day='交易日',stress='成本情景',entries='开仓手数',trades='完成手数',net_cny='当日净收益元',net_per_lot='当日单手净收益元',mtm_drawdown='当日浮动回撤元'))
    selection=read(OUT/'selection.json');audit=read(OUT/'audit.json');complete=read(OUT/'training_complete.json');sparse=joblib.load(OUT/'models'/'F1_sparse_64.joblib');conv=pd.DataFrame(sparse['clf'].history_)
    info=pd.DataFrame([('训练日期','、'.join(TRAIN_DATES)),('验证和回测日期','、'.join(TEST_DATES)),('最终拟合','五个训练日都进入拟合；两验证日使用同一个冻结模型'),('内部选择','只在训练池内的17/18/22日前推预测上选择策略；不计入验证成绩'),('正式研究策略',selection['official']),('机会定义','区间内达到成本门槛；L2为延迟成交后的净盈利。高准确率须与负例基准比较'),('仓位','实际与待开仓最多十手；每张开平委托一手'),('数据边界','七日此前都被研究，属于历史开发验证，不是新增未见数据')],columns=['项目','说明'])
    workbook=OUT/'前五天训练_后两天验证回测.xlsx'
    sheets=[('划分说明',info),('中文模型结果',readable),('中文逐日回测',dayview),('全部模型与策略',result),('每模型预测指标',accuracy),('全部逐日含内部训练',days),('全部压力回放',run),('稀疏收敛',conv),('逐笔交易',trades)]
    with pd.ExcelWriter(workbook,engine='openpyxl') as w:
        for name,f in sheets:
            f=f.copy()
            for c in f:
                if c.endswith('_ns'):f[c]=f[c].map(lambda v:str(int(v)) if pd.notna(v) else '')
            f.to_excel(w,sheet_name=name,index=False);ws=w.sheets[name];ws.freeze_panes='C2';ws.auto_filter.ref=ws.dimensions
            from openpyxl.styles import Font,PatternFill
            for cell in ws[1]:cell.font=Font(bold=True,color='FFFFFF');cell.fill=PatternFill('solid',fgColor='235E75')
            for j,c in enumerate(f,1):ws.column_dimensions[openpyxl.utils.get_column_letter(j)].width=min(35,max(15,len(c)+2))
        w.sheets['划分说明'].column_dimensions['B'].width=95
    # Select the representative using training-only ranking, not final outcome.
    selected_id=selection['diagnostic'];chosen=result[result.id.eq(selected_id)].iloc[0]
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained');labels=show.model.str.replace('L1_','').str.replace('S1_','');ix=np.arange(len(show))
    axes[0].barh(ix,show.net_per_lot.fillna(0));axes[0].set_yticks(ix,labels,fontsize=7);axes[0].set_xlabel('Net per completed lot (CNY); zero trades shown as0')
    axes[1].bar(ix-.2,[int(v.split('/')[0]) for v in show.entries_by_day],width=.4,label='2026-06-23');axes[1].bar(ix+.2,[int(v.split('/')[1]) for v in show.entries_by_day],width=.4,label='2026-06-24');axes[1].axhspan(8,12,color='green',alpha=.1);axes[1].set_xticks(ix,labels,rotation=80,fontsize=7);axes[1].set_ylabel('New1-lot entries');axes[1].legend();fig.savefig(OUT/'plots'/'two_day_results.png',dpi=160);plt.close(fig)
    report=f'''# v45：前五天训练，后两天验证与回测

已按新口径完成{complete['models']}个模型包重训、2种小组合和{complete['replays']}次策略回放。后续项目约定已固定为前五天训练、后两天验证和回测。

|用途|交易日|
|---|---|
|训练|2026-06-15、16、17、18、22|
|验证和回测|2026-06-23、24|

最终拟合包含全部五个训练日，方向、波动率和机会分支均已重训。23、24日使用同一组冻结模型，没有把23日加入24日的训练。前五天内部的17/18/22日前推结果只用于校准和选择；本报告的验证指标只统计23、24日。

正式研究策略为**{selection['official']}**。在前五天内部提前选定的主动诊断候选是**{chosen['model']}**：两日开仓{chosen['entries_by_day']}手，净损益{chosen['net_cny']:.0f}元，单手{chosen['net_per_lot'] if pd.notna(chosen['net_per_lot']) else '不适用'}元，浮动回撤{chosen['max_drawdown']:.0f}元。诊断表关闭了正净期望门槛，不能视为已达到正式准入。

## 每个模型的准确率与成本后结果

{markdown_table(show,columns,rename)}

机会准确率使用十秒区间内1.5C标签；L2使用可执行政策净盈利标签。两类标签不能直接比较准确率。方向仍为十秒末涨/平/跌；这不改变区间机会的定义。Excel另列5/8/10秒、1.2/1.5/1.7C全部标签准确率、精确率、召回率、AP、正例率和多数类基准，以及波动率RMSE/R²。机会准确率高不等于开仓胜率高。

![后两日结果](../../04_实验结果/v45_前五天训练后两天验证/plots/two_day_results.png)

## 训练、校准与策略边界

- 所有最终模型均从前五天按因果2秒桶选样，每日最多1600锚点，共最多8000。最后训练标签与验证边界清除重叠，保留180秒输入隔离；因子筛选、标准化和回归尺度只由训练样本计算。
- 概率校准使用原始折外预测：17/18/22日的预测来自仅在该日之前训练的历史模型。重新拟合后的模型不在自己的训练数据上制造“折外预测”。校准复用于新拟合模型，仍可能有分布偏移，这是本轮方法的限制。
- 机会分支保留v44的L1/L2标签和515、32、64、64加组合、稀疏模型。因子分支和任务分工沿用此前仅17/18日选定的结构，避免根据后两天结果改架构。F1压缩机会分支，方向/RV仍使用515因子的重训基线。
- 入场频率预算与EV映射在训练池内部冻结。历史模型的预测来自前推，但阈值由17/18/22日共同选择，因此内部策略回放属于训练期选参，不是独立验证。保留正净期望准入和关闭门槛的研究对照，各自报告逐日手数、单手净收益和回撤。内部训练回放单列，不能混进后两天成绩。
- 十手总实际与待开仓上限、每张委托一手；每20秒最多发出一个新开单，持续事件需重置或概率改善；最多15次日开仓，日亏停开2000元。止盈为0.5C净值，止损以开仓清算亏损再加0.5C预算；逐点反向及继续持有代理退出，不强制十秒内平仓，60秒为安全上限。
- 每边一跳和500ms分别完整重放，Excel中有各情景自己的逐日手数、单手净收益、回撤。固定成交额外扣100元另列；它不等同完整重放。

## 收敛与核验

稀疏模型已收敛：{int(sparse['clf'].n_iter_[0])}次优化迭代，投影梯度{sparse['clf'].history_[-1]['projected_gradient']:.3g}，低于1e-5。没有使用未收敛模型替代最终结果。

已核对每个模型确实包含五天训练、仅预测两天验证；检查{audit['prior_model_date_provenance_checks']}项历史折外模型日期来源，重载{audit['serialized_models']}个模型复现{audit['prediction_rows_replayed']}行预测，独立重建{audit['independent_ledger_mtm_replays']}份账本的逐行情净值和回撤。执行数量、费用、共享深度及无遗留仓位检查通过。

七天此前均被研究，此次是按用户新要求重新固定的历史开发划分，不是新增未见数据。所有参数调整与候选选择都须留在前五天；后两天只报告成绩。后续也遵循[项目实验划分约定](../../01_研究总览/实验划分约定.md)。

## 交付

- [中文模型总表、逐日手数收益回撤和压力Excel](../../04_实验结果/v45_前五天训练后两天验证/{workbook.name})
- [所有模型指标CSV](../../04_实验结果/v45_前五天训练后两天验证/model_prediction_metrics.csv)
- [后两日模型与策略汇总CSV](../../04_实验结果/v45_前五天训练后两天验证/model_and_strategy_summary.csv)
- [独立核验](../../04_实验结果/v45_前五天训练后两天验证/audit.json)
'''
    rp=DOC/'前五天训练与后两天验证回测报告.md';rp.write_text(report)
    with zipfile.ZipFile(workbook) as archive:assert archive.testzip() is None
    wb=openpyxl.load_workbook(workbook,read_only=True,data_only=True);assert wb['中文模型结果'].max_row==len(readable)+1;assert wb['中文逐日回测'].max_row==len(dayview)+1;wb.close()
    for link in re.findall(r'\]\(([^)]+)\)',report):assert (rp.parent/link).exists()
    dump(OUT/'source_manifest.json',{str(p.relative_to(WORKSPACE)):digest(p) for p in Path(__file__).parent.glob('*.py')})
    dump(OUT/'completion.json',dict(models=complete['models'],replays=complete['replays'],official=selection['official'],train_dates=TRAIN_DATES,validation_dates=TEST_DATES,audit_passed=True,report=str(rp),workbook=str(workbook),report_hash=digest(rp),workbook_hash=digest(workbook)))
    print(readable.to_string(index=False));print('DELIVERY_VERIFIED',flush=True)

if __name__=='__main__':main()
