"""Generate the Chinese research report, editable workbook and inspectable plots."""
from common38 import *
from evaluate38 import prediction
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score,balanced_accuracy_score,log_loss


def diagnostics(meta,labels,models):
    rows=[];conditional=[]
    for phase in PHASES:
        test=np.flatnonzero(meta.trade_date.isin(FOLDS[phase][1]));truth=labels.iloc[test].reset_index(drop=True)
        for model in models:
            pred=prediction(model,phase);p=pred[PROBS].to_numpy();sign=p.argmax(1)
            chosen=np.where(sign==2,pred.net8_long_bps,pred.net8_short_bps)
            raw=np.where(sign==2,pred.raw_net8_long_bps,pred.raw_net8_short_bps)
            for side in ['long','short']:
                col=f'net8_{side}_bps';net=pred[col].to_numpy();r=pred['raw_'+col].to_numpy()
                active=(net>0)&(r>0);good=active&truth[col].notna().to_numpy()
                rows.append(dict(model=model,phase=phase,side=side,total=len(pred),raw_positive=int((r>0).sum()),
                    calibrated_positive=int((net>0).sum()),both_positive=int(active.sum()),
                    max_raw_bps=float(r.max()),max_calibrated_bps=float(net.max()),
                    labeled_positive_predictions=int(good.sum()),profitable_precision=float(truth[col].to_numpy()[good].__gt__(0).mean()) if good.any() else np.nan))
            for threshold in [.45,.55,.65]:
                active=(sign!=1)&(p.max(1)>threshold);valid=active&truth.direction.ge(0).to_numpy()
                actual=np.where(sign==2,truth.net8_long_bps,truth.net8_short_bps)
                complete=valid&np.isfinite(actual)
                correct=(sign==truth.direction.to_numpy())
                conditional.append(dict(model=model,phase=phase,threshold=threshold,signals=int(active.sum()),
                    labeled_direction=int(valid.sum()),direction_accuracy=float(correct[valid].mean()) if valid.any() else np.nan,
                    jointly_labeled=int(complete.sum()),actual8s_net_positive=float((actual[complete]>0).mean()) if complete.any() else np.nan,
                    direction_and_net_correct=float((correct[complete]&(actual[complete]>0)).mean()) if complete.any() else np.nan,
                    passes_predicted_net=int((active&(chosen>0)&(raw>0)).sum())))
    return pd.DataFrame(rows),pd.DataFrame(conditional)


def historical_baseline(meta,labels):
    from common34 import prediction_path
    rows=[]
    for phase in PHASES:
        p=pd.read_parquet(prediction_path('cat438_current',phase));test=np.flatnonzero(meta.trade_date.isin(FOLDS[phase][1]))
        np.testing.assert_array_equal(p.ts_ns,meta.ts_ns.iloc[test]);truth=labels.iloc[test].reset_index(drop=True)
        good=truth.direction.ge(0).to_numpy();y=truth.direction.to_numpy()[good];prob=p[PROBS].to_numpy()[good]
        rows.append(dict(model='legacy_cat438_n300_lr.04',phase=phase,accuracy=accuracy_score(y,prob.argmax(1)),
                         balanced_accuracy=balanced_accuracy_score(y,prob.argmax(1)),logloss=log_loss(y,prob,labels=[0,1,2]),n=len(y)))
    return pd.DataFrame(rows)


def table(frame):
    return frame.to_markdown(index=False,floatfmt='.4f')


def main():
    meta,labels,full,x=load();selection=read(OUT/'selection.json');ms=read(OUT/'model_selection.json');audit=read(OUT/'audit.json')
    models=[*CONFIGS,'blend','route']
    scores=pd.concat([pd.read_csv(OUT/'checkpoints'/f'{m}_{p}_scores.csv') for m in models for p in PHASES],ignore_index=True)
    csv(OUT/'prediction_metrics.csv',scores)
    gate,conditional=diagnostics(meta,labels,models);csv(OUT/'economic_gate_diagnostics.csv',gate);csv(OUT/'conditional_accuracy.csv',conditional)
    old=historical_baseline(meta,labels);csv(OUT/'historical_baseline.csv',old)
    windows=[]
    for m in [c['id'] for c in NEURAL]+[c['id'] for c in TREE]+['blend','route']:
        for phase in ['early','final']:
            s=scores[(scores.model==m)&scores.day.eq('all')&(scores.phase.eq('final') if phase=='final' else scores.phase.ne('final'))]
            get=lambda target,col:float(s[s.target.eq(target)][col].mean())
            config=CONFIGS.get(m,{})
            windows.append(dict(model=m,phase=phase,seconds=config.get('seconds',0 if m in CONFIGS else -1),
                accuracy=get('direction','accuracy'),balanced_accuracy=get('direction','balanced_accuracy'),logloss=get('direction','logloss'),
                long_rmse_bps=get('net8_long_bps','rmse_bps'),short_rmse_bps=get('net8_short_bps','rmse_bps'),
                range_rmse_ratio=get('range60_bps','relative_rmse'),rv_rmse_ratio=get('rv60_bps','relative_rmse')))
    window=pd.DataFrame(windows);csv(OUT/'window_comparison.csv',window)
    early=pd.read_csv(OUT/'strategies_early.csv');final=pd.read_csv(OUT/'strategies_final.csv')
    ablation=pd.concat([pd.read_csv(OUT/f'ablations_{p}.csv') for p in ['early','final']],ignore_index=True)
    records=pd.concat([early,final,ablation],ignore_index=True)
    daily=[];ledgers=[];exit_counts=[]
    for r in records.itertuples(index=False):
        d=pd.read_csv(OUT/'runs'/f'{r.tag}_daily.csv');d.insert(0,'tag',r.tag);daily.append(d)
        t=pd.read_parquet(OUT/'runs'/f'{r.tag}.parquet')
        if len(t):
            t.insert(0,'tag',r.tag);ledgers.append(t)
            for reason,g in t.groupby('exit_reason'):
                exit_counts.append(dict(tag=r.tag,phase=r.phase,stress=r.stress,reason=reason,trades=len(g),net_cny=g.net_cny.sum()))
    daily=pd.concat(daily,ignore_index=True);ledger=pd.concat(ledgers,ignore_index=True);exits=pd.DataFrame(exit_counts)
    csv(OUT/'daily_entries.csv',daily);csv(OUT/'all_trade_ledger.csv',ledger);csv(OUT/'exit_reasons.csv',exits)
    concentration=ledger.groupby(['tag','trade_date','session_id']).agg(entries=('entry_ns','size'),
        net_cny=('net_cny','sum'),first_decision_ns=('decision_ns','min'),last_decision_ns=('decision_ns','max')).reset_index()
    concentration['entry_span_minutes']=(concentration.last_decision_ns-concentration.first_decision_ns)/(60*NS)
    csv(OUT/'trade_concentration.csv',concentration)
    checkpoints=[read(OUT/'checkpoints'/f'{m}_{p}.json') for m in CONFIGS for p in PHASES]
    fits=pd.DataFrame([{k:v for k,v in c.items() if k!='files'} for c in checkpoints])
    csv(OUT/'training_summary.csv',fits)
    resources=[]
    for phase in ['early','final']:
        r=pd.read_csv(LOG/f'resources_{phase}.csv');g=r.gpu.str.split(',',expand=True).astype(float)
        resources.append(dict(phase=phase,samples=len(r),cpu_mean_pct=r.cpu_percent.mean(),cpu_max_pct=r.cpu_percent.max(),
            min_available_ram_gb=r.available_gb.min(),gpu_mean_pct=g[0].mean(),gpu_max_pct=g[0].max(),gpu_peak_mib=g[1].max()))
    resources=pd.DataFrame(resources);csv(OUT/'resource_summary.csv',resources)
    base=final[final.stress.eq('base')];diag=base[base.id.eq(selection['diagnostic'])].iloc[0]
    ab=ablation[ablation.phase.eq('final')&ablation.stress.eq('base')]
    strict_early=early[early.stage.ne('direction')];strict_final=base[base.stage.ne('direction')]
    finaldir=scores[scores.phase.eq('final')&scores.day.eq('all')&scores.target.eq('direction')].set_index('model')
    current=finaldir.loc['cat438'];oldfinal=old[old.phase.eq('final')].iloc[0]
    wf=window[window.phase.eq('final')].copy();wf['accuracy_pct']=wf.accuracy*100
    window_display=wf[['model','seconds','accuracy_pct','long_rmse_bps','short_rmse_bps','range_rmse_ratio','rv_rmse_ratio']]
    ret=scores[(scores.model=='route')&scores.phase.eq('final')&scores.day.eq('all')&scores.target.ne('direction')]
    detailcols=['id','trades','net_cny','mtm_drawdown','mean_daily_entries','long_trades','short_trades','model_exits']
    known=pd.DataFrame([
        ['旧方向模型','CatBoost438当前因子；300轮、depth4、lr0.04、L2=30；输入1条因子快照'],
        ['旧v37经济模型','438/64因子；CatBoost600/800轮、lr0.025/0.02；60/120秒政策每手净金额与盈利概率'],
        ['新输入','515因子，每个窗口保留所有快照；0/5/10/15/20/30/45/60秒；共同180512决策点'],
        ['新输出','8秒三分类方向；多空8秒净收益率；60秒振幅/RV；多空继续持有8秒的增量收益率'],
        ['净收益率单位','相对决策时点已知中价×1000的名义金额；模型存储bps，1bps=0.01%；不是保证金收益率'],
        ['交易成本','开20元、平0元、开平各半跳50元；固定往返120元；bid/ask价差额外计入'],
        ['交易约束','每个合格点开1手；多空和待开仓合计最多10手；逐手风控；每日最多20个开仓成交'],
        ['时间验证','15/16训练评17；15-17训练评18；仅此前选择，再用15-18训练评22-24；七日重复研究'],
        ['新方向选择',ms['route']['direction']],['新收益选择',ms['route']['net8_long_bps']],
        ['新振幅选择',ms['route']['range60_bps']],['正式策略',selection['official']],
    ],columns=['项目','确认结果'])
    sheets={'模型确认':known,'模型训练':fits,'窗口对照':window,'全部预测指标':scores,'旧方向对照':old,
        '515因子':pd.read_csv(OUT/'feature_catalog.csv'),'窗口快照数':pd.read_csv(OUT/'window_coverage.csv'),
        '标签覆盖率':pd.read_csv(OUT/'label_coverage.csv'),'成本过滤诊断':gate,'方向成本条件准确率':conditional,
        '早期策略':early,'冻结最终策略':final,'持仓管理消融':ablation,'每日开仓':daily,'逐手账本':ledger,
        '退出原因':exits,'交易集中度':concentration,'资源使用':resources,'核验':pd.DataFrame([audit])}
    excel=OUT/'多任务多窗口_预测与策略完整实验.xlsx'
    with pd.ExcelWriter(excel,engine='openpyxl') as writer:
        for name,frame in sheets.items():
            exported=frame.copy()
            for column in exported.columns:
                if column.endswith('_ns'):
                    exported[column]=exported[column].map(lambda v:str(int(v)) if pd.notna(v) else None)
            exported.to_excel(writer,sheet_name=name,index=False)
            ws=writer.sheets[name];ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
            from openpyxl.styles import Alignment,Font,PatternFill
            for cell in ws[1]:
                cell.font=Font(bold=True,color='FFFFFF')
                cell.fill=PatternFill('solid',fgColor='286879')
                cell.alignment=Alignment(wrap_text=True,vertical='center')
            ws.row_dimensions[1].height=30
            for column in ws.columns:
                letter=column[0].column_letter
                ws.column_dimensions[letter].width=min(54,max(12,max(len(str(c.value or '')) for c in list(column)[:150])+2))
            if name=='模型确认':
                ws.column_dimensions['B'].width=100
                for row in ws.iter_rows(min_row=2):
                    ws.row_dimensions[row[0].row].height=45
                    for cell in row:cell.alignment=Alignment(wrap_text=True,vertical='center')
    from openpyxl import load_workbook
    book=load_workbook(excel,read_only=True,data_only=True)
    assert set(book.sheetnames)==set(sheets)
    for name,frame in sheets.items():assert book[name].max_row==len(frame)+1
    book.close()
    # Figures have literal metric units and do not relabel improvement as profit.
    fig,axes=plt.subplots(1,2,figsize=(12,4.2),layout='constrained')
    for phase,color in [('early','#287d8e'),('final','#b94b54')]:
        w=window[(window.model.isin([f'gru_{s}s' for s in WINDOWS]))&window.phase.eq(phase)].sort_values('seconds')
        axes[0].plot(w.seconds,w.accuracy*100,marker='o',color=color,label=phase)
        axes[1].plot(w.seconds,(w.long_rmse_bps+w.short_rmse_bps)/2,marker='o',color=color,label=phase)
    axes[0].set(title='Same GRU, full snapshot windows',xlabel='History (seconds)',ylabel='8s direction accuracy (%)')
    axes[1].set(title='Cost-adjusted 8s return error',xlabel='History (seconds)',ylabel='Mean long/short RMSE (bps)')
    for ax in axes:ax.grid(alpha=.2);ax.legend()
    fig.savefig(OUT/'plots/window_comparison.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4.5),layout='constrained')
    for manage,color in [('price','#287d8e'),('reverse','#d28a24'),('value','#a34560')]:
        row=ab[(ab.manage==manage)&ab.space.eq(0)].iloc[0]
        t=pd.read_parquet(OUT/'runs'/f'{row.tag}.parquet')
        ax.plot(np.arange(len(t)+1),np.r_[0,t.net_cny.cumsum()],label=f'{manage}: {row.net_cny:.0f} CNY',color=color)
    ax.axhline(0,color='#777777',linewidth=.8);ax.grid(alpha=.2)
    ax.set(title='Frozen direction-entry controls: realized NET P&L',xlabel='Closed lots',ylabel='CNY, fees and slippage included');ax.legend()
    fig.savefig(OUT/'plots/exit_ablation.png',dpi=170);plt.close(fig)
    ab_days=daily[daily.tag.isin(ab.tag)][['tag','day','entries','net_cny']]
    concentration_diag=concentration[concentration.tag.eq(diag.tag)][['trade_date','session_id','entries','net_cny','entry_span_minutes']]
    report=f'''# v38 多任务、多窗口预测与滚动持仓实验

日期：2026-09-22。全部45个模型包、早期选择和后三日评价已完成。数据仍是反复研究过的7个交易日，后三日为时间在后评价，不是新的独立测试。正式策略：**{selection['official']}**。

## 结论先行

本轮没有实现“每天10至20次建仓且盈利”。严格方向、八秒净收益为正、未来一分钟有波动空间的联合门槛，早期{len(strict_early)}次回放合计{int(strict_early.trades.sum())}笔，冻结后{len(strict_final)}个基准对照合计{int(strict_final.trades.sum())}笔。零成交的原因可以在原始及校准净收益预测中复核，不能把空仓的零收益称为模型盈利。

提前选定的仅方向诊断候选是`{selection['diagnostic']}`，后三日{int(diag.trades)}笔，**实际净收益{diag.net_cny:,.0f}元**，账户浮动回撤{diag.mtm_drawdown:,.0f}元。它不符合正净收益预测入场要求，不能作为满足用户全部条件的策略。

旧438因子CatBoost八秒方向准确率{oldfinal.accuracy:.3%}；新训练并按早期选择的CatBoost为{current.accuracy:.3%}，变化{(current.accuracy-oldfinal.accuracy)*100:+.3f}个百分点。其余结果见下表，未使用最终分数重新挑正式模型。

本轮并未用新模型替换原方向模型或启用实盘交易。旧模型对照与新模型在训练保留/校准规则上也有差异，不能将跨版本准确率变化全部归因于某个因子或窗口。新cat438与cat_expanded在本轮内使用相同拟合规则，可用于更直接的特征扩展对照。

## 目前模型到底是什么

{table(known)}

原来单时点输入是当前的一条438因子向量，里面已经包含历史统计；不代表模型只看原始单tick。v37方向模型和经济模型是独立的。v37经济标签是特定60/120秒止盈止损政策的每手净金额，不能称作当前新增的八秒名义净收益率，也没有本轮新增的一分钟振幅/RV联合预测。

## 本轮实验原理

1. 先完成特征工程，再读取和构造未来标签。438项保留并沿用已核验的新成本修正，新增77项得到515项。已有夜盘/早盘/午盘标记和session_progress继续保留；新增已知日历的距开收盘时间、周期时间、周内时间、时段边界、成交/盘口/趋势/风险交互，以及15/60秒因果统计。不会用当天事后首末报价推算开收盘。
2. 输入0、5、10、15、20、30、45、60秒全部在180,512个共同决策点上比较。历史窗口逐条保留515因子快照，另加相对时间、间隔和有效掩码。0秒只含当前快照，其因子仍含历史统计。本轮没有下采样或静默截断长窗口。样本共同要求已有120秒完整历史，因此尚未评价刚开盘的前120秒交易。
3. 八秒方向：中价上涨至少一跳为涨、下跌至少一跳为跌，否则平。多/空八秒净收益使用100ms延迟后的真实ask/bid开平价，扣固定120元；除以决策时已知名义金额。零成交订单记零。未来一分钟振幅为中价最高减最低；RV为该分钟内逐快照中价变动平方和开根。两者是市场空间预测，不承诺可获得全部振幅，RV没有年化。
4. 持仓价值目标：假设已有多/空仓，八秒后可执行平仓相对现在可执行平仓的增量收益。同一平仓费和开仓沉没成本在差分中抵消，避免重复扣开仓成本。它是市场条件下的通用继续价值模型，并非单独按每种实际持仓年龄重新训练的策略价值模型；策略另使用已知持仓年龄和已发生的价格变动。
5. 各任务独立缺失掩码。八秒标签沿用原先两秒缺口质量规则；新增60秒/继续价值目标要求同一时段、端点可观察且未来无超过五秒报价缺口。这些未来有效性规则只用于训练和评分，绝不控制回测是否能开仓。不同任务的有效标签域不同，不把指标差异误当成纯模型提升。
6. 两个CPU进程各6线程训练5类树配置：CatBoost原438、扩展515、训练内筛选96；LightGBM深度3/5。低学习率0.008至0.02、900至1600轮上限，内部时间验证早停。10种GPU网络包括8种窗口GRU、60秒TCN，以及宽度64、学习率0.0002、45轮上限的GRU；其余网络宽度32、lr0.0005、30轮上限。训练曲线和实际选中轮数均保存。
7. 训练锚点是每个2秒桶的首个合格决策，先取锚点再应用任务掩码。历史后20%用来早停及校准，拟合段清除120秒边界和标签结束后10秒重叠，不在校准后重新全量拟合。特征标准化、回归量纲缩放、96因子排名和相关性筛选只使用拟合段。方向温度校准，回归均值残差校准，同时保留原始预测。
8. 仅用17/18日预测指标确定树模型、序列模型、等权融合，以及每任务路由。树选中`{ms['tree']}`，序列选中`{ms['neural']}`；方向路由`{ms['route']['direction']}`，净收益/继续价值路由LightGBM浅树，振幅路由`{ms['route']['range60_bps']}`，RV路由`{ms['route']['rv60_bps']}`。融合不是预先假设一定比单模型好。

## 各窗口和模型结果

以下为22至24日共同样本的描述结果。accuracy_pct单位为百分比；收益误差单位bps；振幅/RV误差比小于1才优于拟合期均值基准。树模型seconds=0；融合-1表示使用各自已选输入。相同GRU窗口对照与宽度/学习率变体分开标名。

{table(window_display)}

路由模型的各回归目标结果：

{table(ret[['target','n','rmse_bps','baseline_rmse_bps','relative_rmse','correlation']])}

![窗口对照](../../04_实验结果/v38_多任务多窗口与滚动持仓/plots/window_comparison.png)

不能只报“涨跌预测准确率”而忽略平类、覆盖率、成本和重复时点。Excel包含三分类准确率、平衡准确率、LogLoss、只发涨跌信号时的正确率，以及同一有效标签域上“方向正确且八秒净收益为正”的比例。所有相邻预测样本高度重叠，不能当作独立交易样本。

## 策略和每日建仓数

方向赢家概率阈值0.45/0.55/0.65；逐项加入原始和校准八秒净收益都大于零、一分钟振幅超过当前价差加固定成本的1.25/2倍、RV超过成本的1/2倍。60秒策略净止盈500/止损400元；120秒策略净止盈800/止损500元。不在八秒强制平仓。

开仓后每个新预测继续处理：反向概率大于0.5持续一秒就提交平仓；完整管理另检查持仓至少八秒、已发生的可平仓方向位移不正、继续价值不正持续一秒，提前退出。每手独立，反向条件不会因为入场净收益门槛未通过而被屏蔽。

保持双向和多空加待开仓合计十手，一档量在同一快照共享，先平后开；100ms延迟，未成交两秒超时。时段结束前70秒停止开仓，提前10秒清仓。日成交加待开仓上限20，因果提交间隔30/120秒。最小间隔和日上限控制节奏，但不强行补足十笔，也不按未来全天分数取Top20。未建保证金约束。

早期共{len(early)}次策略回放；选定{len(selection['recipes'])}个诊断/消融方案，最终基准及一手、费用40、单边一跳、延迟500ms压力共{len(final)}次。早期准入要求每天10至20笔、每天净盈利和零未平仓，未有方案通过。

冻结方案后三日基准：

{table(base[detailcols])}

仅方向诊断候选的建仓集中度如下。它达到了每日20手，但集中在单个时段的早段，不能等同于全天均匀出现20个独立机会。没有为了最终收益再改变日预算或时间过滤。

{table(concentration_diag)}

## 持仓管理单独核验

早期严格成本门槛没有交易，因此在查看最终评价前补充冻结六个诊断对照：保持提前选中的方向模型和参数，只改变波动空间过滤与价格/反向/预测未兑现退出。这些方案省略了正八秒净收益入场门槛，只用于测量管理效果，不能替代用户要求的完整联合策略。累计回放{len(ablation)}次。

{table(ab[detailcols])}

{table(ab_days)}

![退出消融](../../04_实验结果/v38_多任务多窗口与滚动持仓/plots/exit_ablation.png)

表中net_cny始终是实际扣成本收益。不同退出规则可能改变占仓和重新入场，不能将不同交易集合的收益差全部归因于单笔止损；逐手原始账本保留供配对。手续费或滑点提高的压力结果位于Excel，不从最终结果里重新选择赢家。

## 算力、核验与限制

实际使用NVIDIA RTX5060Ti、16GB显存；PyTorch2.13.0/CUDA13.0已完成训练。CPU两个独立进程和GPU进程同时运行。为避免16GB系统内存压力，完整因子用mmap，序列先投影快照再构造窗口。小样本网络训练很短，GPU没有持续满载；以下为10秒间隔采样实测，不能将显卡型号等同于持续满负荷。

{table(resources)}

8项行为测试通过，另有{audit['random_double_engine_cases']}组随机行情双执行器核对；{audit['models']}个模型包重算{audit['prediction_rows_recomputed']}个预测点，其中GPU模型按原批次形状和TF32设置全量重算，树模型每包抽样64点；新增标签独立比对{audit['label_comparisons']}项。{audit['ledger_runs']}份账本、{audit['independent_final_replays']}个最终独立事件回放和净值重建通过；未平仓回放数{audit['unresolved_runs']}。所有保存预测均检查有限值、日期和概率归一。不同参数组合可能产生相同交易，回放笔数不是互相独立的机会数。

现有样本只有七天，新增时间特征的周内规律尤其容易过拟合，不能据此确认普遍有效。本轮已做到多任务预测、完整窗口比较、模型融合和滚动管理，但净收益预测相对常数基准的提升不足以支撑正预期开仓。后续最有价值的验证是新增未使用交易日，并比较独立的60/120秒政策净收益目标；那是新增入场经济目标，不能悄悄替换本轮八秒净收益定义。

## 文件入口

- [完整可编辑Excel](../../04_实验结果/v38_多任务多窗口与滚动持仓/多任务多窗口_预测与策略完整实验.xlsx)
- [逐手总账](../../04_实验结果/v38_多任务多窗口与滚动持仓/all_trade_ledger.csv)
- [模型与策略冻结选择](../../04_实验结果/v38_多任务多窗口与滚动持仓/selection.json)
- [独立核验](../../04_实验结果/v38_多任务多窗口与滚动持仓/audit.json)
- [代码说明](../../05_代码/运行根目录/research_v38/README.md)
'''
    (DOC/'第三十八版多任务多窗口与滚动持仓研究.md').write_text(report,encoding='utf-8')
    (OUT/'README.md').write_text('# v38 结果入口\n\n[完整报告](../../02_研究文档/v38/第三十八版多任务多窗口与滚动持仓研究.md) · [Excel](多任务多窗口_预测与策略完整实验.xlsx)\n\n45个模型包、515因子、8个完整历史窗口；全部结果已经核验。详细结论以报告为准，正式策略仍为空仓。\n\n- `models/`：训练模型和校准参数。\n- `predictions/`：所有合格时点的预测，包含无未来有效标签时点。\n- `runs/`：逐手账本、每日结果和哈希。\n- `curves/`：最终候选及压力测试的账户净值。\n- `plan.json`、`model_selection.json`、`execution_plan.json`、`selection.json`、`ablation_plan.json`：分阶段冻结。\n- `economic_gate_diagnostics.csv`：无交易原因及预测范围。\n- `conditional_accuracy.csv`：方向与成本联合正确率。\n- `audit.json`：独立核验范围。\n',encoding='utf-8')
    summary=dict(models=len(checkpoints),features=x.shape[1],windows=WINDOWS,runs=len(records),
                 old_direction_accuracy=float(oldfinal.accuracy),new_direction_accuracy=float(current.accuracy),
                 diagnostic=diag.to_dict(),strict_final_trades=int(strict_final.trades.sum()),official=selection['official'])
    dump(OUT/'summary.json',summary)
    print('REPORT',summary,flush=True)


if __name__=='__main__':main()
