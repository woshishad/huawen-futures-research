"""Reviewable report, editable workbook, charts, and a navigable experiment index."""
from common43 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def table(frame):return frame.to_markdown(index=False,floatfmt='.4f')

def main():
    audit=read(OUT/'audit.json');assert audit['passed']
    window=read(OUT/'window_selection.json');sel=read(OUT/'strategy_selection.json')
    early=pd.read_csv(OUT/'model_scores_early.csv');final=pd.read_csv(OUT/'model_scores_final.csv')
    strategies=pd.read_csv(OUT/'strategies_final.csv');eb=pd.read_csv(OUT/'strategies_early.csv');coverage=pd.read_csv(OUT/'data_coverage.csv')
    base=strategies[strategies.stress.eq('base')].copy();primary=base[base.id.eq(sel['diagnostic'])].iloc[0]
    summary=final.merge(base[['model','trades','net_cny','max_drawdown','win_rate','mean_holding_seconds','over10s','reverse_exits','max_open_lots','gate','policy','spacing']],on='model')
    summary['cost_ap_mean']=(summary.cost_ap_short+summary.cost_ap_long)/2
    summary['fixed_fill_slip1_net_cny']=summary.net_cny-summary.trades*100
    meta,labels=load();future=meta.trade_date.isin(FOLDS['final'][1])&labels.valid
    majority={}
    for model in FAMILIES:
        b=joblib.load(OUT/'models'/f'{model}_final.joblib');majority[model]=float((labels.loc[future,'direction']==np.argmax(b['baseline']['direction'])).mean())
    majority.update({k:majority['lightgbm'] for k in ['blend_equal','blend_stacked']})
    summary['direction_fit_majority_accuracy']=summary.model.map(majority)
    csv(OUT/'model_and_strategy_summary.csv',summary)
    rows=[];daily=[]
    for cp in sorted((OUT/'runs').glob('*.json')):
        r=read(cp)['result'];t=pd.read_parquet(cp.with_suffix('.parquet'))
        for k in ['model','phase','stress','id']:t[k]=r[k]
        rows.append(t)
        d=pd.read_csv(cp.with_name(cp.stem+'_daily.csv'))
        for k in ['model','phase','stress','id']:d[k]=r[k]
        daily.append(d)
    trades=pd.concat(rows,ignore_index=True);days=pd.concat(daily,ignore_index=True)
    csv(OUT/'all_trades.csv',trades);csv(OUT/'all_daily_results.csv',days)
    diagnostics=[]
    for phase in PHASES:
        for model in FAMILIES:
            b=joblib.load(OUT/'models'/f'{model}_{phase}.joblib')
            for i,m in enumerate(b['classifiers']+b['regressors']):
                module=type(m).__module__
                if getattr(m,'n_iter_',None) is not None and hasattr(m,'max_iter') and any(z in module for z in ['linear_model','svm']):
                    n=int(np.asarray(m.n_iter_).max());limit=int(m.max_iter)
                    diagnostics.append(dict(model=model,phase=phase,head=i,estimator=type(m).__name__,iterations=n,budget=limit,hit_limit=n>=limit))
    optimization=pd.DataFrame(diagnostics);csv(OUT/'optimization_diagnostics.csv',optimization)
    hit=int(optimization.hit_limit.sum()) if len(optimization) else 0
    weights=[]
    for ph in PHASES:
        w=read(OUT/'models'/f'blend_stacked_{ph}.json')
        weights.extend(dict(phase=ph,model=m,weight=v) for m,v in zip(w['members'],w['weights']))
    ws=pd.read_csv(OUT/'window_scores.csv')
    # Standalone figures, English labels avoid missing CJK font dependencies.
    fig,ax=plt.subplots(figsize=(10,4.6));rank=ws.groupby('model').selection_loss.mean();order=[f'window{s}' for s in WINDOWS]
    ax.bar([str(s) for s in WINDOWS],rank.loc[order],color=['#167b8c' if s==window['seconds'] else '#91bbc3' for s in WINDOWS]);ax.set_ylim(.8,1.02)
    ax.axhline(1,color='#c55545',ls='--',lw=1,label='Fit-only constant baseline');ax.set_xlabel('Additional observation window (seconds)');ax.set_ylabel('Mean normalized loss, lower is better');ax.legend();fig.tight_layout();fig.savefig(OUT/'plots/window_selection.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,5));ax.bar(summary.model,summary.net_cny,color=np.where(summary.net_cny>=0,'#167b8c','#bf5b53'));ax.axhline(0,color='black',lw=.8);ax.tick_params(axis='x',rotation=40)
    ax.set_ylabel('Net P&L (CNY)');ax.set_title('June 22-24: per-model policy selected on June 17-18');fig.tight_layout();fig.savefig(OUT/'plots/model_pnl.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,4.5))
    for stress in ['base','slip1','latency500','cap1']:
        p=OUT/'runs'/f"{sel['diagnostic']}_final_{stress}_equity.parquet"
        if p.exists():
            f=pd.read_parquet(p);ax.plot(np.arange(len(f)),f.equity_cny,label=stress,lw=1)
    ax.set_xlabel('Chronological quote event');ax.set_ylabel('Liquidation equity P&L (CNY)');ax.set_title('Frozen diagnostic policy: mark-to-market equity');ax.legend();fig.tight_layout();fig.savefig(OUT/'plots/diagnostic_equity.png',dpi=170);plt.close(fig)
    excel=OUT/'十秒内1.5倍成本_模型与十手策略回测.xlsx'
    sheets={'模型与策略总览':summary,'早期模型评分':early,'最终模型评分':final,'窗口选择':ws,'标签与覆盖':coverage,
        '最终策略与压力':strategies,'早期全部策略':eb,'逐日损益':days,'逐手成交':trades,'融合权重':pd.DataFrame(weights),'单点推断耗时':pd.read_csv(OUT/'inference_timing.csv'),'优化迭代检查':optimization,'核验':pd.DataFrame([dict(check=k,value=str(v)) for k,v in audit.items()])}
    with pd.ExcelWriter(excel,engine='openpyxl') as writer:
        for name,frame in sheets.items():
            frame=frame.copy()
            # Excel cannot represent nanosecond integers exactly; preserve them as text.
            for c in frame.columns:
                if c.endswith('_ns'):frame[c]=frame[c].astype('string')
            frame.to_excel(writer,sheet_name=name,index=False)
            sheet=writer.sheets[name];sheet.freeze_panes='A2';sheet.auto_filter.ref=sheet.dimensions
            for col in sheet.columns:
                letter=col[0].column_letter;sheet.column_dimensions[letter].width=min(42,max(13,len(str(col[0].value))+3))
    final_days=coverage[coverage.day.isin(FOLDS['final'][1])];valid=int(final_days.valid.sum());opp=int(final_days.opportunities.sum())
    display=summary[['model','direction_accuracy','cost_ap_mean','rv10_bps_r2','trades','net_cny','max_drawdown','max_open_lots']].rename(columns={
        'model':'模型','direction_accuracy':'方向准确率','cost_ap_mean':'多空平均AP','rv10_bps_r2':'波动率R2','trades':'成交手数','net_cny':'净损益元','max_drawdown':'盯市回撤元','max_open_lots':'最多同时持仓'})
    pdays=days[(days.id==sel['diagnostic'])&(days.phase=='final')&(days.stress=='base')][['day','trades','net_cny','mtm_drawdown']]
    stresses=strategies[strategies.id.eq(sel['diagnostic'])][['stress','trades','net_cny','max_drawdown','mean_holding_seconds','max_open_lots']]
    formal='没有候选通过早期准入条件，正式研究结论为空仓。' if sel['official']=='cash' else f"早期准入选中 `{sel['official']}`。"
    report=f'''# v43 十秒内机会标签、传统机器学习与十手策略实验

已完成八档窗口筛选、11 类模型的三折训练（33 个新基础模型包）、每折两种融合，以及 {audit['replays_checked']} 次实际事件回放。{formal}以下诊断候选在查看后三日之前已选定，不能把后三日表内事后最优者当成提前选择的赢家。

## 本轮定义与执行

成本标签是**未来十秒内是否曾有超过 1.5 倍往返总成本的上涨/下跌空间**。用十秒内最高/最低中间价相对当前价格分别计算，两边可能同时为正；十秒末回落不会取消曾经达标的标签。方向标签仍预测十秒末涨/平/跌，波动率预测未来十秒整段对数收益平方和开方。区间极值只用于训练标签，实际平仓不能预知最高点。

每手开仓手续费 20 元、平仓 0 元，开平各半跳滑点，固定往返 120 元；一跳 100 元。机会标签用当前价差加 120 元估计总成本：一跳价差时总成本 220 元，1.5 倍毛价格变动门槛为 330 元。实际成交按 ask 买/bid 卖并扣 120 元，不重复扣价差。中间价空间并不保证延迟盘口成交也能兑现相同净利润。

**多空实际持仓加待成交开仓合计最多十手；每笔委托严格一手。** 每个预测点最多提交一笔开仓；反向时可对各手分别提交一手平仓委托，每手独立止盈、止损、反向与期限管理。同一报价所有订单共享显示量，平仓优先。方向与成本机会两项通过才允许开仓；也比较同方向区间最大幅度回归超过门槛的方案。开仓门槛不用于阻止反向平仓。

每手的波动率风控阈值由入场时预测确定；持仓后每个新预测点继续判断反向，同时每个报价检查止盈止损，移动止盈随已见最高浮盈更新。十秒不是平仓期限；安全上限比较 60/120/300 秒。反向概率 0.55，移动止盈配置持续一秒确认，其他配置立即触发。订单延迟 100ms；另测 500ms。每日至多开 30 手，日内盯市亏损达到 2000 元后停止新开仓。安全上限、风险触发金额不保证真实成交时损失恰好止于该水平。

## 窗口与模型

保留 515 项既有因子，在当前、5/10/15/20/30/45/60 秒附加观察窗口中，前两个验证日的共同探针选择 **{window['seconds']} 秒**。输入为所有因子的当前、窗口均值、标准差和首尾变化，共 {window['feature_count']} 列。统计使用窗口内每一条快照，不是仅取窗口首末两点。5 秒与当前/10 秒的综合误差差距很小，这只是本次预算和验证日期下的选择。部分既有因子内部仍有 120/180 秒统计及日内累计信息。

方向、双侧机会分别分类，同时回归方向收益、区间最大上涨、最大下跌和波动率。包含 Ridge、ElasticNet、Huber、逻辑回归、线性 SVM、精确 RBF SVM、随机森林、ExtraTrees、直方图梯度提升、LightGBM、CatBoost、XGBoost；再做等权及历史校准段非负加权融合。RBF 使用最多 5000 条按时间均匀抽取的拟合样本及训练期 48 维 PCA；不是全量核 SVM。其余模型使用全部两秒拟合样本，未来所有因子就绪点均预测。

训练使用历史后 20% 时间段校准，拟合段与校准段隔离至少 180 秒并清除标签重叠。15–16 日预测 17 日、15–17 日预测 18 日用于选择；15–18 日训练预测 22–24 日用于固定方案评价。没有按后三日再次调整模型、门槛和策略。共有 {hit} 个线性/支持向量/稳健估计器达到预设迭代上限，详见优化检查表；本轮是固定预算模型比较，不声称每个优化问题都已充分收敛或参数已全局最优。

![窗口选择](../../04_实验结果/v43_传统机器学习十秒三任务/plots/window_selection.png)

## 后三日结果

共有 {int(final_days.points.sum()):,} 个推断点，其中 {valid:,} 个满足十秒路径质量要求，可评分点中 {opp:,} 个有至少一侧达标机会，占 {opp/valid:.2%}。无效未来路径只排除训练评分，不从实时预测和持仓管理中删掉。机会点高度重叠，不能视为独立交易次数；AP 是机会排序指标，也不是交易胜率。完整模型表另列训练期多数类方向基线准确率，以及多空各自的机会基准率，避免将不平衡标签下的高准确率误认为优势。

{table(display)}

表中成交手数指已完成一次开平仓的一手交易，两笔委托各一手。每个模型的策略参数均由前两个验证日选定，允许各模型选择不同退出规则；不能据此将损益差全部归因于预测器。全部人民币损益均已扣实际模拟费用和滑点，未提供资金和保证金，因此不虚构年化收益率。

![各模型提前选定策略损益](../../04_实验结果/v43_传统机器学习十秒三任务/plots/model_pnl.png)

## 提前选定诊断方案

`{sel['diagnostic']}`。后三日共 **{int(primary.trades)} 手，净损益 {primary.net_cny:,.0f} 元，最大盯市回撤 {primary.max_drawdown:,.0f} 元**；其中 {int(primary.over10s)} 手持仓超过十秒，{int(primary.reverse_exits)} 手因反向预测退出，最多同时持仓 {int(primary.max_open_lots)} 手。

{table(pdays)}

{table(stresses)}

`base` 为基础成本；`slip1` 为每边一跳滑点；`latency500` 为 500ms 延迟；`cap1` 为最多一手；`fixed10` 和 `no_reverse` 分别为十秒退出、关闭反向退出对照。十秒对照仍保留各自价格风控。分类器压力情景保留原成本标签概率，回归门槛按压力成本更新；这是整套策略敏感性测试，不是固定成交逐笔扣费。开平仓占用和重新开仓随规则变化，不作纯退出因果效应解释。另在模型总表列出固定基准成交、仅增加双边滑点费用的损益，计算为基础净损益减去每手 100 元，便于区分纯成本影响与策略路径变化。

![诊断方案资金曲线](../../04_实验结果/v43_传统机器学习十秒三任务/plots/diagnostic_equity.png)

## 核验与边界

{audit['behavior_tests']} 项行为测试通过，包含“期间上涨后回落仍标机会”、多空同时达标、反向平仓不受开仓门槛限制、十秒后可继续持仓、十手上限、单笔一手及共享盘口量。原始报价独立核对 {audit['direct_quote_path_labels_checked']} 条路径标签；检查 {audit['prediction_rows_checked']:,} 行模型与融合预测，重载 {audit['serialized_models_replayed']} 个基础模型复算 {audit['replayed_prediction_rows']:,} 行；核对全部 {audit['replays_checked']} 次回放及 {audit['trade_rows_checked']:,} 条跨策略成交记录，未平仓回放 {audit['unresolved_replays']} 个。跨策略成交记录会重复使用相同历史行情，不代表相同数量的独立交易。

七个交易日均已反复参与前序研究，当前结果是历史时间前推实验，尚非新增独立样本或实盘检验。撮合使用逐快照显示量和固定滑点，未重建订单队列及自身下单对市场的冲击。Excel 另有单点模型推断耗时实测，不含因子更新与网络发单；100ms 回测延迟仍是执行假设，不能视作已验证的实盘端到端延迟。完整方案、每个模型包、逐点预测、策略参数、逐日和逐手账本均保留，下一步实盘前仍需新增日期验证与实际手续费/滑点核实。

## 交付

- [完整可编辑 Excel](../../04_实验结果/v43_传统机器学习十秒三任务/{excel.name})
- [实验方案](实验方案.md)
- [模型与策略 CSV](../../04_实验结果/v43_传统机器学习十秒三任务/model_and_strategy_summary.csv)
- [核验结果](../../04_实验结果/v43_传统机器学习十秒三任务/audit.json)
- [代码及运行方式](../../05_代码/运行根目录/research_v43/README.md)
'''
    (DOC/'训练与回测报告.md').write_text(report)
    (OUT/'README.md').write_text(f'# v43 十秒内机会与十手策略\n\n{formal}\n\n[完整报告](../../02_研究文档/v43/训练与回测报告.md) · [Excel]({excel.name}) · [模型总览](model_and_strategy_summary.csv) · [逐手账本](all_trades.csv) · [逐日损益](all_daily_results.csv) · [核验](audit.json)\n\n提前选定诊断候选后三日 {int(primary.trades)} 手，净损益 {primary.net_cny:,.0f} 元。\n')
    p=WORKSPACE/'README.md';text=p.read_text();block=f'''<!-- v43-current -->
最新 v43 按“十秒内曾出现 1.5 倍成本空间”重建双侧标签，保留 515 因子，前段比较八档窗口选中 {window['seconds']} 秒，完成 11 类传统机器学习模型三折训练、两种融合及 {audit['replays_checked']} 次回放。多空与待成交合计最多十手，每笔开平仓均一手，逐点反向与独立风控。{formal}提前选定诊断方案后三日 {int(primary.trades)} 手、净损益 {primary.net_cny:,.0f} 元。

[完整报告](02_研究文档/v43/训练与回测报告.md) · [实验方案](02_研究文档/v43/实验方案.md) · [完整 Excel](04_实验结果/v43_传统机器学习十秒三任务/{excel.name}) · [结果入口](04_实验结果/v43_传统机器学习十秒三任务/README.md)
<!-- /v43-current -->

'''
    if '<!-- v43-current -->' in text:
        start=text.index('<!-- v43-current -->');end=text.index('<!-- /v43-current -->')+len('<!-- /v43-current -->');text=text[:start]+block.rstrip()+text[end:]
    else:
        first,rest=text.split('\n',1);text=first+'\n\n'+block+rest.lstrip('\n')
    p.write_text(text)
    intro=f'本轮 v43 已完成：515 因子、5 秒附加窗口、十秒内 1.5 倍成本双侧机会、33 个基础模型包及融合、多空与待成交合计最多十手，每笔委托一手。{formal}提前选定诊断候选后三日 {int(primary.trades)} 手、净损益 {primary.net_cny:,.0f} 元。'
    for rel,link in [
        ('01_研究总览/当前研究结论.md','../02_研究文档/v43/训练与回测报告.md'),
        ('02_研究文档/README.md','v43/训练与回测报告.md'),
        ('04_实验结果/README.md','v43_传统机器学习十秒三任务/README.md'),
        ('05_代码/README.md','运行根目录/research_v43/README.md')]:
        index=WORKSPACE/rel;old=index.read_text();entry='<!-- v43-current -->\n'+intro+'\n\n[查看 v43 完整交付]('+link+')\n<!-- /v43-current -->\n\n'
        if '<!-- v43-current -->' in old:
            a=old.index('<!-- v43-current -->');b=old.index('<!-- /v43-current -->')+len('<!-- /v43-current -->');old=old[:a]+entry.rstrip()+old[b:]
        else:
            heading,body=old.split('\n',1);old=heading+'\n\n'+entry+body.lstrip('\n')
        index.write_text(old)
    dump(OUT/'completion.json',dict(complete=True,official=sel['official'],diagnostic=sel['diagnostic'],diagnostic_final=dict(trades=int(primary.trades),net_cny=float(primary.net_cny),max_drawdown=float(primary.max_drawdown)),reports={str(p.relative_to(WORKSPACE)):digest(p) for p in [excel,DOC/'训练与回测报告.md',OUT/'model_and_strategy_summary.csv']}))
    print('REPORT_COMPLETE',dict(primary=sel['diagnostic'],trades=int(primary.trades),net=float(primary.net_cny)),flush=True)
if __name__=='__main__':main()
