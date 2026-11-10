"""Chinese, reproducible delivery of frozen v48 results; no selection here."""
from common48 import *
from run48 import signal_frame
import re,zipfile

NAMES={'old':'旧模型单独','current':'当前模型四日重训','fusion':'学习型融合','confirm':'旧收益信号＋融合确认','union':'旧信号优先＋新信号补充'}
ORDER=['old','current','fusion','confirm','union']

def table(f,columns):
    def cell(v):
        if pd.isna(v):return '—'
        if isinstance(v,(float,np.floating)):return f'{v:,.2f}'.rstrip('0').rstrip('.')
        return str(v)
    rows=['|'+'|'.join(columns)+'|','|'+'|'.join(['---']*len(columns))+'|']
    rows+=['|'+'|'.join(cell(v) for v in vals)+'|' for vals in f[columns].itertuples(index=False,name=None)]
    return '\n'.join(rows)

def retention(f,selected):
    oldt=pd.read_parquet(OUT/'runs/old_final_base_trades.parquet');rows=[]
    for cfg in selected:
        if cfg['family'] not in ['union','confirm']:continue
        s=signal_frame(f,cfg).set_index('ts_ns');stem=cfg['id']+'_final_base'
        t=pd.read_parquet(OUT/'runs'/f'{stem}_trades.parquet');curve=pd.read_parquet(OUT/'runs'/f'{stem}_curve.parquet')
        for a in oldt.itertuples():
            g=curve[(curve.day==a.trade_date)&(curve.ts_ns<=a.decision_ns)]
            prior=curve[curve.day<a.trade_date];start=float(prior.cash_cny.iloc[-1]) if len(prior) else 0.
            row=s.loc[a.decision_ns];passed=row.pred_short>0 if a.direction==-1 else row.pred_long>0
            rows.append(dict(family=cfg['family'],day=a.trade_date,decision_ns=a.decision_ns,old_net=a.net_cny,
                signal_pass=bool(passed),same_entry=bool(t.decision_ns.eq(a.decision_ns).any()),
                min_day_equity_before=float(g.equity_cny.min()-start),equity_at_signal=float(g.equity_cny.iloc[-1]-start),position_at_signal=int(g.positions.iloc[-1])))
    result=pd.DataFrame(rows);csv(OUT/'old_entry_retention.csv',result);return result

def main():
    audit=read(OUT/'audit.json');assert audit['passed']
    selection=read(OUT/'before_final_freeze.json');done=read(OUT/'completion.json')
    results=pd.read_csv(OUT/'final_results.csv');days=pd.read_csv(OUT/'all_daily_results.csv');metrics=pd.read_csv(OUT/'prediction_metrics.csv')
    previous=pd.read_csv(OUT/'old_direction_metrics.csv');regold=pd.read_csv(OUT/'old_regression_metrics.csv');conv=pd.read_csv(OUT/'convergence.csv')
    summary=results[results.scenario.eq('base')].set_index('family').loc[ORDER].reset_index()
    for scenario in ['slip1','latency500']:
        look=results[results.scenario.eq(scenario)].set_index('family')
        for c in ['net_cny','entries_by_day','net_per_lot','mtm_drawdown']:summary[scenario+'_'+c]=summary.family.map(look[c])
    summary['方案']=summary.family.map(NAMES)
    rename=dict(entries_by_day='22／23／24日手数',net_cny='净收益元',net_per_lot='单手净收益元',mtm_drawdown='浮动回撤元',slip1_net_cny='每边一跳净收益元',latency500_net_cny='500ms净收益元')
    readable=summary.rename(columns=rename);cols=['方案',*rename.values()]
    csv(OUT/'方案回测对照.csv',readable[cols])
    daily=days[(days.phase=='final')&(days.scenario=='base')].copy();daily['方案']=daily.family.map(NAMES)
    daily=daily.rename(columns=dict(day='日期',entries='开仓手数',net_cny='净收益元',net_per_lot='单手净收益元',mtm_drawdown='浮动回撤元'))
    ranking=pd.read_csv(OUT/'internal_ranking.csv');ranking['方案']=ranking.family.map(NAMES)
    chosen=ranking[ranking.id.isin([c['id'] for c in selection['selected']])]
    stats=metrics[(metrics.day=='ALL')&(metrics.task=='direction10')].set_index('model')
    direction=[dict(模型='旧方向模型（8秒）',样本数=int(previous[previous.day.eq('ALL')].samples.iloc[0]),准确率='41.42%',类别基准='36.28%')]
    for key,title in [('current','当前模型（10秒）'),('fusion','学习型融合（10秒）')]:
        r=stats.loc[key];direction.append(dict(模型=title,样本数=int(r.samples),准确率=f'{r.accuracy:.2%}',类别基准=f'{r.class_baseline:.2%}'))
    f=pd.read_parquet(OUT/'predictions/fused_final.parquet');retain=retention(f,selection['selected'])
    lineage=pd.read_csv(OUT/'trade_lineage.csv');trades=pd.read_parquet(OUT/'all_final_trades.parquet')
    pair=stats.loc['fusion'].accuracy-stats.loc['current'].accuracy
    opportunity=metrics[(metrics.day=='ALL')&metrics.task.str.startswith('within10')].copy()
    opportunity['模型']=opportunity.model.map(dict(current='当前模型',fusion='学习型融合'));opportunity['方向']=opportunity.task.map(lambda x:'空头' if x.endswith('short') else '多头')
    for c,n in [('accuracy','准确率'),('class_baseline','全预测无机会基准')]:opportunity[n]=opportunity[c].map(lambda v:f'{v:.2%}')
    opportunity['AP']=opportunity.ap.round(4)
    regression=metrics[(metrics.day=='ALL')&metrics.rmse.notna()].copy()
    regression['目标']=regression.task.map(dict(return10_bps='十秒末收益',max_up10_bps='十秒内最大上涨幅度',max_down10_bps='十秒内最大下跌幅度',rv10_bps='十秒实现波动率'))
    regression=regression.rename(columns={'rmse':'RMSE（bps）','r2':'R²'})
    b=joblib.load(OUT/'models/fusion_final.joblib');nfit=len(b['fit_ts'])
    report=f'''# v48：旧模型与当前模型融合，前四天训练、后三天回测

按本轮新要求完成融合实验。训练为 **2026-06-15、16、17、18**，回测为 **06-22、23、24**；后三日使用同一组冻结模型。

**融合已经实现，但本轮没有超过旧模型。** 旧版仍复现 +2,000 元；旧收益信号加融合确认仅一笔 +280 元，其他三组亏损。研究阶段选出的对照本来就是旧模型，这个选择发生在后三日回测之前。正式研究策略仍为 `cash`。

## 五组回测结果

{table(readable,cols)}

所有组统一使用旧版执行器、净止盈 200 元、净止损 1,000 元、决策后 60 秒上限；这次将模型差异与执行规则差异分开。每次开平委托一手，实际与待开仓合计最多一手，满足最多十手的限制；平仓后冷却 2 秒，撤单处理完成后允许重试，每日最多 30 手。日内浮亏达到 2,000 元停止新开仓；这是停开门槛，不保证最终亏损精确封顶 2,000 元。

基础固定成本仍是 **120 元／手**：开仓手续费 20、平仓 0、每边半跳滑点各 50。多头 ask 开 bid 平，空头 bid 开 ask 平，价差已经进入实际报价收益。最小跳动 0.1、每手每跳 100 元。成交延迟基准 100ms，不能使用 mid_price 成交。

每边一跳场景是每边滑点合计 1 跳，固定成本 220 元；500ms 场景保留基础滑点。两种压力都完整重放，包含触发点与交易次数变化。完整逐日压力手数、单手收益和浮动回撤在 Excel 中，不能将固定减费等同压力回放。

## 融合具体如何做

|方案|入场逻辑|四日内部冻结参数|
|---|---|---|
|旧模型单独|旧收益融合分数选较高且为正的一侧，再要求旧 8 秒同向概率 > 0.5|保留原参数|
|当前模型四日重训|新方向、5／8／10 秒机会概率平均，再要求五因子至少三票同向|方向 ≥ 0.5、机会 ≥ 0.25|
|学习型融合|将旧方向概率、旧收益分数和事件概率、新方向、机会、幅度及波动率一起输入有 L2 正则的逻辑回归|融合方向 ≥ 0.45、融合机会 ≥ 0.25，至少三票支持融合方向|
|旧收益信号＋融合确认|保留旧模型“较高且为正的收益分数”一侧，以融合方向和机会替换原方向确认|融合方向 ≥ 0.45、融合机会 ≥ 0.10|
|旧信号优先＋新信号补充|先采用原旧信号；没有旧信号时补充当前信号；融合模型强烈反对时否决|新方向 ≥ 0.5、新机会 ≥ 0.25；反向融合概率 ≥ 0.75 否决|

学习型融合有 {len(b['columns'])} 个输入，分别训练十秒涨／平／跌、十秒区间多头机会、十秒区间空头机会三个分类头。旧 8 秒方向仅作为输入，融合输出有自己的十秒标签，没有把不同期限概率直接平均后当成同一任务。

机会任务仍是 **5／8／10 秒区间内是否曾达到成本门槛**。当前机会分支同时学习 1.2／1.5／1.7 倍成本档位；本轮策略取 1.5 倍档位，学习型融合确认使用十秒档位。方向任务是十秒末涨／平／跌，与区间机会含义不同。

旧模型可用输入覆盖最终 {int(f.old_available.sum()):,}／{len(f):,} 个决策点。缺少旧模型历史窗口的点不向过去或未来借值，融合输出退回当前模型；旧模型单独组在这些点保持无信号。

## 训练和选择边界

当前 v45／v47 的原模型已训练过 22 日，所以本轮没有直接用它回测 22 日。保留其任务分工，重新拟合当前模型的六个包：CatBoost 方向、XGBoost 十秒收益及上下行幅度、LightGBM 波动率、XGBoost 多期限区间机会。每个最终模型均包含 15—18 日样本。

方向与四个回归头各用 3,746 个有效训练点，四日分别为 887／798／1,075／986；机会包先取四日各 1,600 个锚点，再按期限和方向的有效标签训练。特征沿用因果 515 因子及过去五秒统计，共 2,060 列。预测温度和回归偏差只用 17、18 日的历史前推预测校准，原模型的训练和校准均早于对应预测日。

旧 CatBoost 方向和 v18 收益融合保持历史权重；已重载核验。旧收益融合上游的 CatBoost／完整 60 秒 GRU 使用保存的冻结预测，没有重新训练网络。旧方向最终训练覆盖四天，旧收益融合层使用 17、18 日基础模型的前推预测。

两套模型共同可用的融合训练数据只有 18 日的前推预测。为避免融合层看过选参标签，将该日按时间切成前后两段：前段拟合临时融合层，后段比较 19 个预先限定的信号参数组合，中间剔除至少 180 秒输入间隔与标签结束后 10 秒。切点为 **{selection['internal_split']['policy_boundary_beijing']}**；按数据交易日归属，18 日包含此前夜盘。无随机切分。

最终融合层使用 18 日全部合格前推锚点，共 **{nfit:,} 行**重训，参数网格与选择结果保持冻结；随后才评价 22—24 日。模型数为六个基础包加两个融合包，两个融合包各含三个分类头。

|内部已选候选|成交手数|净收益元|浮动回撤元|
|---|---:|---:|---:|
'''
    for r in chosen.itertuples():report+=f'|{NAMES[r.family]}|{r.trades}|{r.net_cny:,.0f}|{r.mtm_drawdown:,.0f}|\n'
    report+='''
选择按“有成交优先，再比较净收益减 0.25 倍浮动回撤”排序，逐方案冻结一个参数组。旧模型内部仅三笔，互补方案内部五笔但两个压力场景均为 −1,000 元，均没有通过本轮至少五笔、基础及两种压力净收益为正的正式准入。融合确认组内部无成交，表中参数只是预设规则下的平局选择，不能解释成通过验证的最佳参数。

历史基础架构曾用 17、18 日选择，后三日也早已参与以往研究。因此这是受限的历史开发对照，既不能将内部切分称为完全独立验证，也不能将后三日称为从未见过的新数据；本轮未用后三日结果反向修改权重、阈值或策略。

## 融合为什么没有改善交易

“旧信号优先”并不保证最后保留旧版的所有成交。该组最终仅两笔与旧版开仓时间、方向一致，贡献 +860 元；另外十一笔合计 −5,120 元，最终 −4,260 元。

24 日的三笔原旧信号在互补方案里都仍然通过信号门槛，但它此前已亏损并触发日内停止开仓。当这三笔信号出现时，日内资金为 −2,080 元，此前浮亏最低 −2,180 元，因而无法再成交。新增交易消耗了风控预算，旧版这三笔原本 +1,140 元的机会也被跳过。这是交易路径相互影响，不是简单把两套收益相加。

确认融合组过滤了全部五个旧版原开仓时刻，在另一个时刻产生一笔 +280 元的交易；不能说它精准保留了一笔旧盈利交易。学习型融合放宽了可交易点，三日成交 40 手，但单手净亏 175 元。增加交易次数或改善分类排序都没有证明可执行净收益改善。

## 预测指标

'''
    report+=table(pd.DataFrame(direction),['模型','样本数','准确率','类别基准'])+'\n\n'
    report+=f'''学习型融合相对当前四日模型只提高 **{pair*100:.2f} 个百分点**方向准确率。旧版是八秒任务、当前与融合是十秒任务，有效样本集合也不同，不能直接用这三个准确率排名。类别基准为训练多数类常量预测在相应回测样本上的准确率。

{table(opportunity,['模型','方向','准确率','全预测无机会基准','AP'])}

机会准确率以 0.5 概率阈值评分，交易门槛另列。AP 是稀有机会的排序指标；融合空头 AP 从 0.1399 提升到 0.1607、多头从 0.1307 提升到 0.1509，但没有转换成回测盈利。旧融合收益分数与当前机会概率的目标和成本校准方式不同，不能按数值直接相加。

{table(regression,['目标','RMSE（bps）','R²'])}

旧收益融合按历史保存的 120 元成本、八秒执行标签评价，多头／空头 RMSE 为 4.0869／3.9577 跳，R² 为 −3.3610／−3.1411。旧模型少数成交盈利不代表其全样本收益拟合可靠。全部模型逐日分类和回归指标、类别基准及 5／8／10 秒机会评分均保存在 Excel。

## 逐日基础结果

{table(daily,['方案','日期','开仓手数','净收益元','单手净收益元','浮动回撤元'])}

## 核验与收敛

完成 **{done['total_replays']} 次回放**：内部 19 次基础筛选与 10 次压力回放，后三日 5 组 × 3 场景共 15 次。每次交易均与独立执行实现逐笔一致；旧版五笔成交再次精确匹配历史 +2,000 元。

模型重载重算覆盖 **{audit['model_rows_recomputed']:,} 行模型输出**；独立账本覆盖 **{audit['independent_ledger_points']:,} 个行情点**，核对成交报价、纳秒时间、延迟、手续费、滑点、盘口数量、持仓上限和浮动回撤。每组没有遗留仓位。19 组信号进行了 38 次前缀不变性核验，输入不包含未来标签。

临时及最终融合共六个分类头均已收敛，独立重算目标梯度最大绝对值 **{audit['maximum_fusion_gradient']:.3g}**，小于 1e-6；没有把未收敛模型作为完成结果。树模型按固定预算拟合，没有根据后三日早停。历史输入与冻结模型哈希保持一致。

## 后续方向

本轮保留旧模型作为研究基线，不将亏损融合或仅一笔盈利的确认方案替代它。更有依据的下一步是扩大按时间排序的数据，积累更多日期的双模型前推预测，针对“加入新交易后能否覆盖费用、是否占用旧机会和日内风险预算”训练机会质量，而不只优化方向准确率。可将旧策略风险预算与补充交易分开做预注册对照，但不能用本次后三日逐笔结果反向挑选补充信号。

当前三日成绩只证明这批历史数据上的结果，不足以证明稳定实盘盈利；正式研究状态仍是空仓。

## 交付

- [完整 Excel：各模型、逐日收益、压力与成交](../../04_实验结果/v48_四日训练旧新模型融合/四日训练_旧新模型融合回测.xlsx)
- [结果与审计入口](../../04_实验结果/v48_四日训练旧新模型融合/README.md)
- [运行代码及方法](../../05_代码/运行根目录/research_v48/README.md)
- [冻结候选与内部选择](../../04_实验结果/v48_四日训练旧新模型融合/before_final_freeze.json)
- [旧开仓机会为何未成交](../../04_实验结果/v48_四日训练旧新模型融合/old_entry_retention.csv)
'''
    report_path=DOC/'四日训练旧新模型融合回测报告.md';report_path.write_text(report)
    info=pd.DataFrame([('训练日期','15、16、17、18日'),('回测日期','22、23、24日；同一冻结模型'),('本轮新训练','六个基础模型包；两个融合包含六个已收敛分类头'),('选参','仅18日前推预测的后段；临时融合拟合前段，最终融合重训18日'),('固定成本','基础120元；每边一跳220元；价差由bid/ask成交体现'),('仓位','每单一手、同时最多一手含待成交'),('正式研究状态','cash；旧模型为内部选定研究对照'),('限制','全为历史开发数据；融合没有改善旧模型收益')],columns=['项目','内容'])
    wb=OUT/'四日训练_旧新模型融合回测.xlsx'
    sheets=[('说明',info),('方案比较',readable[cols]),('全部压力结果',results),('逐日基础',daily),('全部逐日',days),
        ('当前与融合预测',metrics),('旧方向预测',previous),('旧收益回归',regold),('训练样本',pd.read_csv(OUT/'training_rows.csv')),
        ('融合收敛',conv),('内部候选排名',ranking),('内部压力',pd.read_csv(OUT/'internal_stress.csv')),('逐笔成交',trades),('旧机会保留',retain),('成交来源',lineage)]
    import openpyxl
    from openpyxl.styles import Font,PatternFill
    with pd.ExcelWriter(wb,engine='openpyxl') as writer:
        for name,data in sheets:
            data=data.copy()
            for col in data:
                if col.endswith('_ns'):data[col]=data[col].map(lambda v:str(int(v)) if pd.notna(v) else '')
            data.to_excel(writer,sheet_name=name,index=False);ws=writer.sheets[name];ws.freeze_panes='B2';ws.auto_filter.ref=ws.dimensions
            for cell in ws[1]:cell.font=Font(bold=True,color='FFFFFF');cell.fill=PatternFill('solid',fgColor='245570')
            for j,col in enumerate(data,1):ws.column_dimensions[openpyxl.utils.get_column_letter(j)].width=32 if ('beijing' in col or col=='方案') else max(16,min(28,len(col)+3))
        writer.sheets['说明'].column_dimensions['B'].width=95
    with zipfile.ZipFile(wb) as archive:assert archive.testzip() is None
    book=openpyxl.load_workbook(wb,read_only=True,data_only=True)
    assert book['方案比较'].max_row==6 and book['逐日基础'].max_row==16 and book['逐笔成交'].max_row==len(trades)+1
    assert book['方案比较']['C2'].value==2000
    book.close()
    dump(OUT/'delivery.json',dict(report=str(report_path),workbook=str(wb),report_hash=digest(report_path),workbook_hash=digest(wb),
        sheets=len(sheets),audit_passed=True,official=selection['official'],
        source_hashes={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')}))
    print('DELIVERY',report_path,wb,flush=True)

if __name__=='__main__':main()
