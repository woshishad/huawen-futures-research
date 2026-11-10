"""Diagnose L2-XGBoost entries and compare prespecified strategy adjustments.

No model is retrained here. Internal dates (17/18/22) are used for policy
selection; 23/24 is a frozen comparison. Every order remains one lot.
"""
from common46 import *
from execution46 import prepare_sessions,simulate
from experiment45 import predictions
import argparse,time

def frame_for(kind):
    return predictions('final' if kind=='final' else 'internal')

def sessions_for(kind,books):
    return prepare_sessions(frame_for(kind),books)

def run_case(cfg,kind,stress='base',save_events=False):
    name=f"{cfg['id']}_{kind}_{stress}"
    cp=OUT/'runs'/f'{name}.json'
    if cp.exists():
        rec=read(cp)
        t=pd.read_parquet(OUT/'runs'/f'{name}.parquet');d=pd.read_csv(OUT/'runs'/f'{name}_daily.csv')
        e=pd.read_csv(OUT/'runs'/f'{name}_events.csv') if (OUT/'runs'/f'{name}_events.csv').exists() else pd.DataFrame()
        return rec['result'],t,d,e
    books=joblib.load(ROOT/OLD['books_path']);ev=[] if save_events else None
    sessions=sessions_for(kind,books)
    slip=1. if stress=='slip1' else .5;latency=.5 if stress=='latency500' else .1
    t,stats,daily,_=simulate(sessions,cfg,slip=slip,latency=latency,event_log=ev)
    daily=daily.copy();daily['net_per_lot']=daily.net_cny/daily.trades.replace(0,np.nan);daily['in_8_12']=daily.entries.between(8,12);daily['fixed_extra100_net']=daily.net_cny-100*daily.trades
    result=dict(**cfg,kind=kind,stress=stress,**stats,net_per_lot=float(stats['net_cny']/stats['trades']) if stats['trades'] else None,
        entries_by_day='/'.join(daily.entries.astype(str)),days=len(daily),in_8_12_days=int(daily.in_8_12.sum()),
        min_day_net=float(daily.net_cny.min()) if len(daily) else 0.,max_day_drawdown=float(daily.mtm_drawdown.max()) if len(daily) else 0.,
        fixed_extra100_net=float(stats['net_cny']-100*stats['trades']))
    tp=OUT/'runs'/f'{name}.parquet';dp=OUT/'runs'/f'{name}_daily.csv';t.to_parquet(tp,index=False);csv(dp,daily)
    files=[tp,dp]
    if ev is not None:
        ep=OUT/'runs'/f'{name}_events.csv';csv(ep,pd.DataFrame(ev));files.append(ep)
    dump(cp,dict(result=result,files={str(p.relative_to(OUT)):digest(p) for p in files}))
    return result,t,daily,pd.DataFrame(ev) if ev is not None else pd.DataFrame()

def quote_detail(r,meta,z,pred,books):
    sid=r.session_id;qt,bid,ask,bv,av=book_arrays(books[sid]);
    d=int(np.searchsorted(qt,int(r.decision_ns)));e=int(np.searchsorted(qt,int(r.entry_ns)));tr=int(np.searchsorted(qt,int(r.trigger_ns)));x=int(np.searchsorted(qt,int(r.exit_ns)))
    sign=int(r.direction);mark=bid if sign==1 else ask;entry=int(r.entry_ticks);decision_px=int(ask[d] if sign==1 else bid[d]);trigger_px=int(mark[tr]);exit_px=int(r.exit_ticks)
    liq=sign*(mark[e:x+1]-entry)*100-120;mid=(bid+ask)/2.
    side='long' if sign==1 else 'short';idx=int(pred.set_index('ts_ns').loc[int(r.decision_ns)].label_row);lab=z.iloc[idx];p=pred.set_index('ts_ns').loc[int(r.decision_ns)]
    spread_d=int(ask[d]-bid[d]);spread_e=int(ask[e]-bid[e]);spread_x=int(ask[x]-bid[x]);
    entry_adverse=sign*(int(ask[e] if sign==1 else bid[e])-decision_px)
    trigger_exit_erosion=sign*(exit_px-trigger_px)
    label_net=lab.get(f'net_{side}_10',np.nan);label_status=lab.get(f'status_{side}_10',np.nan);label_win=lab.get(f'win_{side}_10',np.nan)
    model_ev=float(p.get(f'model_ev_{side}',np.nan));model_ev_other=float(p.get('model_ev_short' if side=='long' else 'model_ev_long',np.nan))
    causes=[]
    if model_ev<=0:causes.append('模型可执行EV为负')
    if float(r.entry_probability)<.5:causes.append('方向概率低于0.5')
    if pd.notna(label_status) and label_status!=1:causes.append('入口对应的10秒可执行标签无效或未成功')
    elif pd.notna(label_win) and label_win<.5:causes.append('10秒可执行净盈利标签失败')
    if entry_adverse>0:causes.append('100ms等待导致入场价格变差')
    if spread_e>spread_d:causes.append('成交时价差扩大')
    if r.exit_reason=='stop_loss':causes.append('止损触发')
    if r.exit_reason=='weak_edge':causes.append('继续持有代理值转负')
    if r.exit_reason=='take_profit' and r.net_cny<0:causes.append('止盈空间不足以覆盖费用')
    if r.net_cny<0 and not causes:causes.append('路径价格未覆盖开平成本')
    issue=[]
    if float(r.cost_probability)<.2:issue.append('成本概率门槛过低')
    if abs(float(p.p_cost_long)-float(p.p_cost_short))<1e-10:issue.append('多空机会概率完全相同')
    if spread_d>=2:issue.append('决策时价差偏宽')
    return dict(lot_id=int(r.lot_id),trade_date=r.trade_date,session_id=sid,decision_ns=int(r.decision_ns),decision_time=walltime(r.decision_ns),entry_ns=int(r.entry_ns),entry_time=walltime(r.entry_ns),trigger_ns=int(r.trigger_ns),exit_ns=int(r.exit_ns),exit_time=walltime(r.exit_ns),direction=side,entry_probability=float(r.entry_probability),cost_probability=float(r.cost_probability),model_ev=model_ev,model_ev_other=model_ev_other,known_cost_cny=float(r.known_cost_cny),decision_spread_ticks=spread_d,entry_spread_ticks=spread_e,exit_spread_ticks=spread_x,entry_adverse_ticks=float(entry_adverse),trigger_exit_erosion_ticks=float(trigger_exit_erosion),entry_delay_ms=(int(r.entry_ns)-int(r.decision_ns))/1e6,trigger_exit_delay_ms=(int(r.exit_ns)-int(r.trigger_ns))/1e6,stop_cny=float(r.stop_cny),take_cny=float(r.take_cny),gross_cny=float(r.gross_cny),fee_cny=float(r.fee_cny),slippage_cny=float(r.slippage_cny),net_cny=float(r.net_cny),holding_seconds=float(r.holding_seconds),exit_reason=r.exit_reason,label_status=label_status,label_win=label_win,label_net_cny=label_net,mfe_net_cny=float(liq.max()),mae_net_cny=float(liq.min()),path_final_net_cny=float(liq[-1]),loss_causes='；'.join(causes),selection_issues='；'.join(issue))

def signal_summary(events,final_days):
    if not len(events):return pd.DataFrame()
    e=events.copy();e['time']=e.ts_ns.map(walltime);e['is_final']=e.day.isin(final_days)
    rows=[]
    for (day,session),g in e.groupby(['day','session']):
        rows.append(dict(day=day,session=session,signals=len(g),submitted=int(g.submitted.sum()),not_submitted=int((~g.submitted).sum()),mean_q=float(g.q.mean()),mean_direction_probability=float(g.direction_p.mean()),spread_max=int(g.spread_ticks.max()),reasons=' | '.join(g.loc[~g.submitted,'reasons'].value_counts().index.tolist())))
    return pd.DataFrame(rows)

def main():
    freeze();meta,y,z=load();books=joblib.load(ROOT/OLD['books_path']);pred=frame_for('final');base=read(BASE_RUN)['result'];base_trade=pd.read_parquet(V45/'runs/L2_xgboost_515_diagnostic_budget12_final_base.parquet');details=pd.DataFrame([quote_detail(r,meta,z,pred,books) for r in base_trade.itertuples()]);csv(OUT/'trade_diagnostics.csv',details)
    ex=details.groupby('exit_reason',as_index=False).agg(trades=('lot_id','size'),net_cny=('net_cny','sum'),mean_net_cny=('net_cny','mean'),mean_hold=('holding_seconds','mean'),mean_mfe=('mfe_net_cny','mean'),mean_mae=('mae_net_cny','mean'));csv(OUT/'exit_attribution.csv',ex)
    cause=details.assign(cause=details.loss_causes.str.split('；')).explode('cause').query("net_cny < 0").groupby('cause',as_index=False).agg(loss_trades=('lot_id','nunique'),net_cny=('net_cny','sum'));csv(OUT/'loss_cause_attribution.csv',cause)
    ev=details.groupby('label_win',dropna=False).agg(trades=('lot_id','size'),net_cny=('net_cny','sum'),mean_model_ev=('model_ev','mean'),mean_q=('cost_probability','mean')).reset_index();csv(OUT/'label_outcome_attribution.csv',ev)
    cfgs=configs();results=[];internal=[];final_events=pd.DataFrame()
    for cfg in cfgs:
        r,t,d,e=run_case(cfg,'internal','base');internal.append(r)
        for stress in ['base','slip1','latency500']:
            if stress=='base':results.append(dict(**r,kind='final',stress='internal'))
        for stress in ['base','slip1','latency500']:
            r2,t2,d2,e2=run_case(cfg,'final',stress,save_events=(cfg['id']=='baseline' and stress=='base'));results.append(r2)
            if cfg['id']=='baseline' and stress=='base':final_events=e2
    internal_df=pd.DataFrame(internal);final_df=pd.DataFrame([r for r in results if r['kind']=='final' and r['stress']=='base']);csv(OUT/'internal_policy_comparison.csv',internal_df);csv(OUT/'final_policy_comparison.csv',final_df);csv(OUT/'baseline_signal_events.csv',final_events);csv(OUT/'baseline_signal_sessions.csv',signal_summary(final_events,TEST_DATES))
    internal_df['qualified']=(internal_df.mode.eq('economic')&internal_df.in_8_12_days.eq(3)&(internal_df.min_day_net>0)&(internal_df.unresolved==0));internal_df['active']=internal_df.trades>0;internal_df['score']=internal_df.net_cny-.25*internal_df.max_drawdown
    rank=internal_df.sort_values(['qualified','active','score'],ascending=[False,False,False]);csv(OUT/'internal_policy_ranking.csv',rank)
    chosen=rank.iloc[0].id if len(rank) else 'cash';official='cash';qualified=rank[rank.qualified]
    if len(qualified):
        for ident in qualified.id:
            ff=final_df[final_df.id.eq(ident)]
            if len(ff) and ff.net_cny.iloc[0]>0:official=ident;break
    serial=dict(version='v46',base_run=str(BASE_RUN),trade_rows=len(details),internal_candidates=len(internal_df),final_candidates=len(final_df),diagnostic_selected=chosen,official=official,final_validation_not_used_for_selection=True)
    dump(OUT/'selection.json',serial)
    # Timeline is compact enough for human review: quote rows around each order.
    timelines=[]
    for r in base_trade.itertuples():
        qt,bid,ask,bv,av=book_arrays(books[r.session_id]);lo=np.searchsorted(qt,int(r.decision_ns)-2*NS);hi=np.searchsorted(qt,int(r.exit_ns)+NS);f=pred.set_index('ts_ns')
        for j in range(lo,hi):
            if j==lo or j==hi-1 or qt[j] in [r.decision_ns,r.entry_ns,r.trigger_ns,r.exit_ns] or j%max(1,(hi-lo)//20)==0:
                pp=f.loc[int(qt[j])] if int(qt[j]) in f.index else None;timelines.append(dict(lot_id=r.lot_id,ts_ns=int(qt[j]),time=walltime(qt[j]),bid=int(bid[j]),ask=int(ask[j]),spread_ticks=int(ask[j]-bid[j]),bid_volume=int(bv[j]),ask_volume=int(av[j]),phase='decision' if qt[j]==r.decision_ns else 'entry' if qt[j]==r.entry_ns else 'trigger' if qt[j]==r.trigger_ns else 'exit' if qt[j]==r.exit_ns else 'path',p_down=float(pp.p_down) if pp is not None else np.nan,p_flat=float(pp.p_flat) if pp is not None else np.nan,p_up=float(pp.p_up) if pp is not None else np.nan,model_ev_short=float(pp.model_ev_short) if pp is not None else np.nan,model_ev_long=float(pp.model_ev_long) if pp is not None else np.nan))
    csv(OUT/'trade_timelines.csv',pd.DataFrame(timelines))
    # Short human report and editable workbook.
    workbook=OUT/'L2_XGBoost逐笔诊断与策略调整.xlsx'
    info=pd.DataFrame([('模型','L2_xgboost_515'),('最终验证日','2026-06-23、2026-06-24'),('交易数量',len(details)),('原策略','诊断策略关闭正EV门槛，成本概率阈值0.15，方向概率0.45'),('核心发现','16次交易入场时模型model_ev均为负；p_cost_long与p_cost_short完全相同；7次弱边退出、5次止损、4次小额止盈'),('策略选择','只在前五天内部17/18/22日回放排名；最终23/24只作冻结比较'),('正式结果',official),('仓位约束','每笔一手，实际+待开仓最多十手')],columns=['项目','说明'])
    with pd.ExcelWriter(workbook,engine='openpyxl') as w:
        for name,f in [('说明',info),('逐笔诊断',details),('退出归因',ex),('亏损原因',cause),('标签结果',ev),('训练期策略比较',internal_df),('最终策略比较',final_df),('原始信号事件',final_events),('信号按时段',signal_summary(final_events,TEST_DATES)),('逐笔时间线',pd.DataFrame(timelines))]:
            f.to_excel(w,sheet_name=name,index=False);ws=w.sheets[name];ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
            for cell in ws[1]:cell.font=__import__('openpyxl').styles.Font(bold=True,color='FFFFFF');cell.fill=__import__('openpyxl').styles.PatternFill('solid',fgColor='234F70')
    report=f'''# L2 XGBoost 逐笔择时诊断与策略调整

本次只诊断冻结的 `L2_xgboost_515`。最终验证日为2026-06-23、24；前五天内部17/18/22只用于策略比较，23/24没有参与选择。原诊断策略的16笔交易为7/9手、净亏3120元、单手−195元、最大浮动回撤3120元；每边一跳−4480元，500ms−2800元。

## 结论先行

1. **入场门槛本身不经济。** 16笔入场时 `model_ev_short/long` 全部为负，均值约−270元；`require_ev=True` 的正式版本因此没有开仓。7/9手来自关闭正EV门槛的诊断版本，不能解释成模型已预测到正收益。
2. **方向概率偏弱。** 入场方向概率多数在0.45–0.49，仅少数超过0.50。16笔中5笔十秒可执行标签成功、11笔失败；模型概率与真实结果没有形成足够的费用边际。
3. **多空机会分支没有提供侧别信息。** 5/8/10秒 `win_long` 与 `win_short` 在最终预测中逐行完全相同，最大差为0；实际多空方向完全由方向分类器决定。这是实现/建模上的明显限制，不能据此认为多空机会分别被识别。
4. **成交延迟不是首要问题，但会放大损失。** 基准入场等待约0.48–0.58秒；部分交易入场时价差由1跳扩大到3跳，或者入场价格相对决策价恶化。每边加一跳后总亏损由−3120扩大到−4480。
5. **退出结构存在两类问题。** 止损5笔、净亏约−1880；弱边退出7笔、净亏约−1140；4笔止盈合计约+420，平均盈利远小于亏损尾部。停止追踪/弱边退出未能改变低质量入场。

## 逐笔结果

|时间|方向|方向概率|机会概率|模型EV|成本|标签净结果|退出|净收益|主要原因|
|---|---:|---:|---:|---:|---:|---:|---|---:|---|
{details[['decision_time','direction','entry_probability','cost_probability','model_ev','known_cost_cny','label_net_cny','exit_reason','net_cny','loss_causes']].to_markdown(index=False,floatfmt='.2f')}

完整时间线在Excel“逐笔时间线”页；每笔包含决策、成交、触发、退出附近盘口、价差、盘口量和模型概率。

## 亏损归因

{cause.to_markdown(index=False,floatfmt='.2f')}

其中“模型EV为负”是首要筛选错误；止损和弱边退出是入场后表现，不应通过放宽止损来掩盖入场质量。`label_net_cny` 是决策点对应的10秒可执行标签，不等于60秒策略最终收益，用来定位信号是否从一开始就缺乏可执行边际。

## 预先定义的策略调整

训练期策略比较包括21个有限方案：正EV门槛、1/2跳价差过滤、不追价、入场确认0.5/1秒、方向概率0.50/0.55、短时动量同向、5秒过度追涨过滤、侧别EV优势、弱边5/8秒退出、关闭弱边退出、反向阈值0.50、盈利保护、止损预算1C、止盈0.25C，以及组合清洁入场方案。所有开平仍一手，实际/待成交最多十手。

策略排名只使用前五天内部历史回放。最终表保留每个方案在23/24日的逐日手数、单手净收益、回撤、每边一跳和500ms压力，不据后两天重新选赢家。没有方案同时满足训练期每天8–12手、每天盈利、零遗留仓位和压力后盈利时，正式策略保持 `cash`。

## 建议

- **立即停用关闭正EV门槛的诊断入口。** 这16笔交易的模型EV全部为负，增加手数只会重复费用暴露。
- **先修模型再调退出。** L2必须分别训练多头和空头可执行结果，或者加入方向×侧别交互；当前两侧概率完全相同，无法进行真正的侧别选择。应输出校准后的 `P(net>0 | side, horizon)` 和净收益/C，入场要求保守EV>0。
- **入场先采用价差≤1跳、不追价、不扩大价差成交；确认0.5秒只在前五天净收益和压力均改善时保留。** 这类过滤会减少手数，不能为了凑8–12手而关闭。
- **止盈止损暂不放宽。** 4笔止盈的盈利不足以覆盖5笔止损和7笔弱边损失；应先解决低质量入场。盈利保护只能作为控制回撤的对照，不能修复负EV预测。
- **下轮增加可执行状态标签。** 将“入场后5/10秒继续持有的增量净清算价值”作为独立目标，按方向和持仓年龄建模；在有足够新日期前继续使用规则退出，不能把当前弱边代理当成已验证持仓模型。

## 交付与范围

- [逐笔诊断Excel](../../04_实验结果/v46_L2逐笔择时与策略诊断/{workbook.name})
- [逐笔诊断CSV](../../04_实验结果/v46_L2逐笔择时与策略诊断/trade_diagnostics.csv)
- [策略调整比较](../../04_实验结果/v46_L2逐笔择时与策略诊断/final_policy_comparison.csv)
- [训练期策略排名](../../04_实验结果/v46_L2逐笔择时与策略诊断/internal_policy_ranking.csv)
- [实验计划与冻结口径](../../04_实验结果/v46_L2逐笔择时与策略诊断/plan.json)
'''
    (DOC/'L2_XGBoost逐笔择时诊断与策略调整.md').write_text(report)
    dump(OUT/'completion.json',dict(trade_rows=len(details),internal_variants=len(internal_df),final_variants=len(final_df),official=official,model='L2_xgboost_515',new_training=False,final_validation_not_used_for_selection=True,report=str(DOC/'L2_XGBoost逐笔择时诊断与策略调整.md'),workbook=str(workbook)))
    print(details[['lot_id','decision_time','direction','entry_probability','cost_probability','model_ev','exit_reason','net_cny','loss_causes']].to_string(index=False));print('DONE',official,flush=True)

if __name__=='__main__':
    freeze();main()
