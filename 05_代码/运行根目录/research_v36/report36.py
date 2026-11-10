"""Matched portfolio comparisons, reviewable ledgers, and research report."""
from common36 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from openpyxl.styles import Font, PatternFill, Alignment


NAMES = {
    'fixed8': '8秒强平对照', 'fixed60': '60秒上限+逐手止盈止损',
    'fixed120': '120秒上限+逐手止盈止损', 'trail120': '120秒上限+移动止盈',
    'reverse60_all': '60秒+反向全平', 'reverse60_latest': '60秒+反向平最新一手',
    'reverse120_all': '120秒+反向全平', 'reverse120_latest': '120秒+反向平最新一手',
    'confirm120_all': '120秒+反向确认2秒全平',
    'confirm120_latest': '120秒+反向确认2秒平最新一手',
    'follow120_all': '120秒+移动止盈+确认全平',
    'follow120_latest': '120秒+移动止盈+确认平最新一手',
}
LABELS = dict(model='模型', probability='入场概率门槛', policy='退出规则', cap='总持仓上限',
    trades='成交手数', net_cny='净收益元', gross_cny='毛收益元', fee_cny='手续费元',
    slippage_cny='滑点元', mean_net_cny='每手净收益元', mtm_drawdown='账户最大回撤元',
    win_rate='净盈利比例', mean_holding_seconds='平均持有秒', model_exits='反向平仓手数',
    qualified_signals='满足信号条件点数', submitted_entries='提交开仓单数',
    capacity_blocks='持仓额度阻挡次数', stale_blocks='陈旧报价阻挡次数',
    entry_depth_cancel='开仓量不足取消数', entry_spread_cancel='开仓价差取消数',
    entry_timeout='开仓超时数', exit_depth_waits='平仓等待报价次数',
    max_gross_lots='峰值总持仓', max_reserved_lots='峰值持仓加待开',
    hedged_quote_events='双向持仓报价点数', day='交易日', horizon='最长决策持有秒',
    take='净止盈元', stop='净止损元', arm='移动止盈启动元', back='峰值回撤元',
    scope='反向处置', confirm='反向确认秒', exit_reason='平仓原因')


def table(frame, cols=None):
    if not len(frame):
        return '无记录。'
    frame = frame.copy() if cols is None else frame[cols].copy()
    if 'policy' in frame:
        frame['policy'] = frame.policy.map(NAMES).astype(object)
    if 'win_rate' in frame:
        frame['win_rate'] = frame.win_rate.map(lambda v: f'{v:.2%}' if pd.notna(v) else '无成交')
    if 'scope' in frame:
        frame['scope'] = frame.scope.map(dict(none='不按反向平仓', all='全平', latest='最新一手'))
    if 'exit_reason' in frame:
        frame['exit_reason'] = frame.exit_reason.map(dict(deadline='到期', session_end='时段结束',
            stop_loss='止损', take_profit='止盈', trailing='移动止盈', reverse='即时反向', reverse_confirm='反向确认'))
    return frame.round(2).rename(columns=LABELS).fillna('-').to_markdown(index=False, floatfmt='.2f')


def pair(frame, key, left, right, on, fields):
    a = frame[frame[key].eq(left)][on+fields]
    b = frame[frame[key].eq(right)][on+fields]
    result = a.merge(b, on=on, suffixes=(f'_{left}', f'_{right}'), validate='one_to_one')
    for field in fields:
        result[f'delta_{field}'] = result[f'{field}_{right}']-result[f'{field}_{left}']
    return result


def excel_safe(frame):
    frame = frame.copy()
    for col in frame.columns:
        if col.endswith('_ns'):
            frame[col] = frame[col].map(lambda v: '' if pd.isna(v) else str(int(v)))
    return frame


def chart(choice_id):
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True,
                             gridspec_kw={'height_ratios': [2, 1]}, constrained_layout=True)
    for cap, color in [(1, '#247a73'), (10, '#bb3a52')]:
        curve = pd.read_parquet(OUT / 'curves' / f'{choice_id}_final_cap{cap}.parquet')
        x = np.arange(len(curve))
        axes[0].plot(x, curve.equity_cny, label=f'Cap {cap}', color=color, linewidth=1.1)
        if cap == 10:
            axes[1].plot(x, curve.long_lots, color='#247a73', label='Long lots', linewidth=.8)
            axes[1].plot(x, -curve.short_lots, color='#bb3a52', label='Short lots (negative)', linewidth=.8)
            starts = curve.reset_index().groupby('trade_date', sort=False)['index'].first()
            axes[1].set_xticks(starts.to_numpy(), starts.index)
    axes[0].set_title('Early-selected research candidate: net liquidation equity')
    axes[0].set_ylabel('CNY'); axes[1].set_ylabel('Lots')
    axes[1].set_xlabel('Trading date; quote events in order, overnight gaps omitted')
    for ax in axes:
        ax.axhline(0, color='#777777', linewidth=.5)
        ax.grid(alpha=.18); ax.legend(loc='lower left')
    axes[1].legend(loc='upper right')
    fig.savefig(OUT / 'selected_equity.png', dpi=160)
    plt.close(fig)


def main():
    folders()
    audit = read(OUT / 'audit.json')
    assert audit['passed']
    selection = read(OUT / 'selection.json')
    early = pd.read_csv(OUT / 'strategies_early.csv')
    final = pd.read_csv(OUT / 'strategies_final.csv')
    final['complete'] = final.unresolved_positions.eq(0)
    final['mean_net_cny'] = final.net_cny / final.trades.replace(0, np.nan)
    grid = final[final.cap.eq(10)].copy()
    valid_grid = grid[grid.complete].copy()
    assert valid_grid.groupby(['model', 'probability']).qualified_signals.nunique().eq(1).all()
    selected = final[final.id.isin(selection['ids'])].copy()
    chosen = selection['global_choice']
    main_rows = final[final.id.eq(chosen['id'])].sort_values('cap')
    main10 = main_rows[main_rows.cap.eq(10)].iloc[0]
    main1 = main_rows[main_rows.cap.eq(1)].iloc[0]
    policies = grid[grid.model.eq(chosen['model']) & grid.probability.eq(chosen['probability'])].copy()
    policies['policy'] = pd.Categorical(policies.policy, categories=list(POLICIES), ordered=True)
    policies = policies.sort_values('policy')
    dense = valid_grid[valid_grid.model.eq(chosen['model']) & valid_grid.probability.eq(.5)].copy()
    daily = pd.read_csv(OUT / 'daily_final.csv')
    main_daily = daily[daily.id.eq(chosen['id'])].sort_values(['day', 'cap'])
    fields = ['trades', 'net_cny', 'mean_net_cny', 'mtm_drawdown', 'mean_holding_seconds',
              'max_gross_lots', 'hedged_quote_events', 'capacity_blocks']
    cap_pairs = pair(selected, 'cap', 1, 10, ['id', 'model', 'probability', 'policy'], fields)
    scopes = grid[grid.policy.str.endswith(('_all', '_latest'))].copy()
    scopes[['family', 'scope']] = scopes.policy.str.rsplit('_', n=1, expand=True)
    valid_pairs = scopes.groupby(['model', 'probability', 'family']).complete.transform('all')
    scopes = scopes[valid_pairs]
    scope_pairs = pair(scopes, 'scope', 'all', 'latest', ['model', 'probability', 'family'], fields)
    collected = []
    for row in selected.itertuples(index=False):
        trades = pd.read_parquet(OUT / 'runs' / f'{row.tag}.parquet')
        if len(trades):
            collected.append(trades.assign(id=row.id, model=row.model, probability=row.probability,
                                           policy=row.policy, cap=row.cap))
    all_selected_trades = pd.concat(collected, ignore_index=True)
    main_trades = all_selected_trades[all_selected_trades.id.eq(chosen['id'])].copy()
    for col in ['decision_ns', 'entry_ns', 'trigger_ns', 'exit_ns']:
        main_trades[col.replace('_ns', '_time_shanghai')] = pd.to_datetime(main_trades[col], unit='ns', utc=True).dt.tz_convert('Asia/Shanghai').astype(str)
    reasons = main_trades.groupby(['cap', 'exit_reason'], as_index=False).agg(
        trades=('lot_id', 'size'), net_cny=('net_cny', 'sum'), mean_holding_seconds=('holding_seconds', 'mean'))
    artifacts = {
        '主候选十二种退出.csv': policies, '单手与十手配对.csv': cap_pairs,
        '全平与逐手平配对.csv': scope_pairs, '主候选逐手成交.csv': excel_safe(main_trades),
        '主候选逐日.csv': main_daily, '主候选退出原因.csv': reasons,
        '各模型早期选定候选.csv': selected,
        '同模型低门槛十二种退出.csv': dense,
    }
    for name, frame in artifacts.items():
        csv(OUT / name, frame)
    summary = dict(version='v36', decision=selection['decision'], independent_unseen=False,
        early_runs=len(early), final_runs=len(final), final_grid_candidates=len(grid),
        final_grid_complete=len(valid_grid), final_grid_incomplete=len(grid)-len(valid_grid),
        final_grid_profitable=int(valid_grid.net_cny.gt(0).sum()),
        final_grid_losing=int(valid_grid.net_cny.lt(0).sum()),
        final_grid_no_trades=int(valid_grid.trades.eq(0).sum()),
        final_grid_traded_breakeven=int((valid_grid.trades.gt(0) & valid_grid.net_cny.eq(0)).sum()),
        grid_peak_lots=int(valid_grid.max_gross_lots.max()),
        grid_hedged_combinations=int(valid_grid.hedged_quote_events.gt(0).sum()),
        early_gate_pass=int(pd.read_csv(OUT / 'early_ranking.csv').gate_pass.sum()),
        main_candidate=chosen, main_final=main_rows.where(pd.notna(main_rows), None).to_dict('records'),
        scope_comparisons=len(scope_pairs), scope_latest_better=int(scope_pairs.delta_net_cny.gt(0).sum()),
        scope_latest_worse=int(scope_pairs.delta_net_cny.lt(0).sum()),
        scope_equal=int(scope_pairs.delta_net_cny.eq(0).sum()), audit=audit)
    dump(OUT / 'summary.json', summary)
    chart(chosen['id'])
    policy_def = pd.DataFrame([dict(policy=k, name=NAMES[k], **v) for k, v in POLICIES.items()])
    metric_cols = ['policy', 'trades', 'net_cny', 'mean_net_cny', 'mtm_drawdown',
                   'win_rate', 'mean_holding_seconds', 'max_gross_lots', 'model_exits']
    capital_cols = ['cap', 'trades', 'gross_cny', 'fee_cny', 'slippage_cny', 'net_cny',
                    'mean_net_cny', 'mtm_drawdown', 'win_rate', 'mean_holding_seconds', 'max_gross_lots']
    latest_better = summary['scope_latest_better']; latest_worse = summary['scope_latest_worse']
    lines = [
        '# v36 十手双向逐点加仓回测', '', '运行日期：2026-09-21；标的：SC2608。', '',
        '## 结论', '',
        f"已执行 {len(early):,} 次前两日回放和 {len(final):,} 次后三日回放。"
        f"前两日通过门槛的方案数为 {summary['early_gate_pass']}，正式策略仍为 **{selection['decision']}**。"
        '本版允许每个合格预测点开一手、多空同时持有、多空合计最多十手，每手独立计时、计费及止盈止损。', '',
        f"前两日提前选定的诊断候选为 `{chosen['model']}`、入场概率大于 {chosen['probability']}、"
        f"{NAMES[chosen['policy']]}。十手版本在 22～24 日成交 {int(main10.trades)} 手、"
        f"净收益 {main10.net_cny:,.0f} 元、账户最大回撤 {main10.mtm_drawdown:,.0f} 元；"
        f"同规则一手版本成交 {int(main1.trades)} 手、净收益 {main1.net_cny:,.0f} 元。", '',
        '## 实验思路与原理', '',
        '复用 v34 已冻结的 26 个模型预测，其中包含 v33 的原始基线。438 因子、完整历史窗口、8 秒方向与净收益率目标保持原定义；本轮验证仓位和退出机制，没有重新训练。'
        '将同一模型、同一概率阈值的信号输入不同持仓管理规则，比较改变退出方式以及放开加仓后，成交数量、每手净收益和组合回撤如何变化。', '',
        '26 模型 × 2 入场阈值 × 12 退出规则 = 624 个十手组合。17/18 日选择诊断候选，选择文件在 22～24 日回放前冻结；'
        '每个模型提前选出的一个候选另做一手上限控制，共 26 个。最低筛选要求为前两日合计至少十手、两日分别盈利、无未平仓；'
        '通过门槛后按总净收益减去最大单日回撤的四分之一排序。无人通过时保持空仓，诊断候选不代表获准交易。', '',
        '## 当前入场与账户规则', '',
        '- 每个预测点的上涨或下跌为三分类最大概率且分别超过 0.5/0.6 时，对应方向申请开一手。中性预测不加仓，也不因中性主动平仓。',
        '- 合计上限为多仓手数 + 空仓手数 + 待成交开仓手数 ≤ 10，不是多空各十手。待平仓尚未成交仍占额度。双向持仓不会自动抵销成净仓位。',
        '- 每手有独立编号、原始预测时间、成交时间、入场价格、固定成本与到期时间。价格止盈止损按各手的净可平仓损益触发。',
        '- 不再有平仓后 2 秒冷却、每日 30 笔上限和日亏 2,000 元停开。本次不模拟保证金、资金余额约束及资金收益率。',
        '- 报价和信号必须已发生；陈旧超过 1 秒的报价不用于新开仓。决策价差不超过 3 跳，距离交易时段结束必须超过 20 秒。',
        '- 下单到成交至少 100ms；只在后续报价成交。开仓首次可执行报价若价差过大或可用量不足即取消；等待超 2 秒取消。',
        '- 同个报价内所有订单共享买一、卖一挂单量，先平后开。平仓按触发时间、手编号排队，量不足等后续报价；仅在平仓成交后释放额度。', '',
        '## 费用和退出规则', '',
        'SC 一跳 0.1 元/桶，一手 1,000 桶，一跳价值 100 元。开仓手续费 20 元，平仓 0 元；开和平各扣半跳现金滑点 50 元，每手往返固定成本 120 元。'
        '多头以卖一开、买一平，空头以买一开、卖一平，价差已体现在毛收益内，不包含在固定 120 元内。静态一跳价差下，一手净亏 220 元。', '',
        '除 8 秒强平控制外，固定止盈版本均为每手净浮盈达到 200 元止盈、净浮亏达到 1,000 元止损；移动止盈版本取消固定止盈，'
        '净浮盈达到 200 元后，从净值峰值回撤 200 元触发，仍有 1,000 元止损。阈值只是发出平仓单的条件，延迟和流动性会使实际成交收益不同。', '',
        '持多时后续 `p_down>0.5` 为反向，持空时 `p_up>0.5` 为反向，和入场可能使用的 0.6 门槛分别设置。'
        '“全平”提交所有符合条件的反向持仓平仓单；“最新一手”只提交最新成交的一手，后续每个合格反向预测点继续平一手。'
        '确认版本要求反向持续 2 秒，每次预测间隔不超过 1 秒；中断、失效或陈旧报价重置确认。持续同向则保留，但止盈止损和到期仍有效。', '',
        '最长 60/120 秒从原始开仓决策时点起计，时段结束前 2 秒截断；不是成交后再多算完整 60/120 秒。'
        '同一时间先处理已知到期，再处理报价成交和价格风控，最后读取新预测；已发平仓单不重复发出。', '',
        table(policy_def, ['policy', 'horizon', 'take', 'stop', 'arm', 'back', 'scope', 'confirm']), '',
        '## 同模型同阈值：十二种退出', '',
        f"以下全部使用 `{chosen['model']}`、入场概率大于 {chosen['probability']}、十手合计上限，日期均为 22～24 日。", '',
        table(policies, metric_cols), '',
        '这十二行的信号条件与候选时间点一致。实际交易数仍可能不同：不同退出速度改变占仓时间和剩余额度；平仓单还可能消耗当刻新开仓所需的盘口量。'
        '因此这是相同信号流下的完整账户比较，并非强行固定每一笔实际入场。', '',
        table(policies, ['policy', 'qualified_signals', 'submitted_entries', 'trades', 'capacity_blocks',
                         'entry_depth_cancel', 'entry_spread_cancel', 'entry_timeout', 'exit_depth_waits']), '',
        '同一模型在预设的另一档入场阈值 0.5 下，信号更加密集，下面单独观察十手额度和双向持仓。'
        '这里只在表内比较相同门槛，不将阈值变化误作纯退出效果，也不据此重选正式候选。', '',
        table(dense, ['policy', 'trades', 'net_cny', 'mean_net_cny', 'mtm_drawdown',
                      'max_gross_lots', 'hedged_quote_events', 'capacity_blocks']), '',
        '## 同规则：一手与十手', '',
        table(main_rows, capital_cols), '',
        '这两行除了总持仓上限以外规则完全相同，均取消冷却、日限笔和日亏停开。它们不是原 v35 的直接重印。'
        '成交手数是已平仓的一手交易数，单边开/平成交次数合计为它的两倍。增加开仓数不等于新增独立预测，连续点可能集中在同一行情片段。', '',
        '![提前选定候选的账户净值和双向持仓](../../04_实验结果/v36_十手双向逐点加仓/selected_equity.png)', '',
        table(main_daily, ['day', 'cap', 'trades', 'net_cny', 'mtm_drawdown']), '',
        table(reasons), '',
        '## 全平与只平最新一手', '',
        f"在双方均完整平仓、同模型、同阈值、同其余退出参数的 {len(scope_pairs)} 对比较中，只平最新一手比全平净收益更高 {latest_better} 对，"
        f"更低 {latest_worse} 对，相同 {summary['scope_equal']} 对。包含零交易和未触发反向的情况；这些方案高度相关，不能按独立样本计算显著性。", '',
        '完整配对保存为 `全平与逐手平配对.csv`。上面的十二行是提前选定模型的直观对照；不从各模型分别挑一条高收益结果拼成退出方式优劣表。', '',
        '## 全网格与各模型提前选定结果', '',
        f"后三日 624 个十手组合中，完整平仓 {len(valid_grid)} 个，未完整平仓 {summary['final_grid_incomplete']} 个。有效组合中：盈利 {summary['final_grid_profitable']} 个，亏损 {summary['final_grid_losing']} 个，"
        f"无交易 {summary['final_grid_no_trades']} 个，有交易且净收益为零 {summary['final_grid_traded_breakeven']} 个。"
        '这是完整网格诊断，未用这些日期重新选择正式模型或参数。', '',
        '以下是网格中事后盈利的组合，显示它们的样本数；同一模型的多条退出可能对应同一批交易，不能累加当作多次独立成功。', '',
        table(valid_grid[valid_grid.net_cny.gt(0)].sort_values(['model', 'probability', 'policy']),
              ['model', 'probability', 'policy', 'trades', 'net_cny', 'mtm_drawdown']), '',
        f"有效组合中确实达到过 {summary['grid_peak_lots']} 手总持仓，共 {summary['grid_hedged_combinations']} 个组合出现双向持仓。"
        '主候选信号较少，未必用满额度；允许双向不意味着每个模型都必然同时持多和空。', '',
        table(selected[selected.cap.eq(10)].sort_values('model'), ['model', 'probability']+metric_cols), '',
        '## 核验与证据边界', '',
        f"16 项执行行为测试和 120 组随机行情双实现对照通过；{audit['strategy_ledger_files']:,} 份账本、"
        f"{audit['trade_records']:,} 条跨组合成交记录完成费用、成交报价、共享挂单量和延迟核验。"
        f"对提前选定的 26 个候选，各按一手与十手独立复演，共 {audit['independent_scalar_replays']} 次；"
        f"相应 {audit['independently_rebuilt_equity_curves']} 条账户净值曲线由开平现金事件独立重建并验证回撤。"
        '跨组合成交包含重复，不能当作独立样本量。完整网格均验账，但不是全部都经过第二执行器复演。', '',
        f"冻结的 {audit['input_hashes']} 个输入哈希及四个执行核心文件通过核验，早期选择可复现，全部提前选定候选在最终评价中完整平仓。"
        '回撤按整个账户的净平仓权益计算，同时包含多仓、空仓、手续费与滑点，不把单笔回撤简单相加。', '',
        f"另有 {audit['incomplete_runs']} 次回放因时段末平仓量不足留仓，均已单独独立复演核实；"
        '程序在首个无法平仓的时段停止该次回放，不将其后日期拼入，不假造平仓。'
        '其 `net_cny` 仅表示已平仓部分，不能用作全期间净收益；未平仓手续费已扣入现金。'
        '这些组合不进入有效收益分布、退出配对及策略资格判断，未平仓手数和最后净平仓估值见 `unresolved_runs.csv` 与 `unresolved_lots.csv`。'
        '首次核验日志保留；修正的是核验和报告对失败回放的处理，冻结的执行核心、参数和选择均未改。', '',
        '八秒方向概率和八秒净收益率预测没有因改仓位而改变，本轮也没有把八秒净收益预测用作新开仓硬门槛。'
        '8 秒方向准确率不是这张表的交易盈利比例，也不能将其解释为未来 60/120 秒方向或持仓价值。', '',
        '七个交易日均已反复参与研发，22～24 日只是时间在后的研究评价，不是独立未见样本。'
        '执行仅使用行情快照一档量，默认后续快照是新的可用流动性；没有逐订单队列、市场冲击和保证金模拟，本轮也未新增成本/延迟压力网格。'
        '十手总收益不能作为保证金收益率或直接视为可实盘结果。', '',
        '## 文件入口', '',
        '- `十手双向逐点加仓_完整回测.xlsx`：十二政策对照、一手十手配对、全平逐手配对、完整网格、逐手成交与规则。',
        '- `主候选逐手成交.csv`：精确纳秒与上海时间并存；Excel 中纳秒按文本保存，防止丢失精度。',
        '- `runs/`：每个方案的完整 Parquet 成交账本和统计检查点；`curves/`：提前选定候选的一手、十手逐报价净值。',
        '- `plan.json`、`selection.json`、`audit.json`、`summary.json`：冻结条件、早期选择、核验范围、摘要。',
    ]
    report = DOC / '第三十六版十手双向逐点加仓回测.md'
    report.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    sheets = [('主候选十二种退出', policies), ('主候选一手十手', main_rows),
              ('同模型低门槛十二种退出', dense),
              ('主候选逐日', main_daily), ('主候选逐手成交', main_trades), ('主候选退出原因', reasons),
              ('全部全平逐手配对', scope_pairs), ('全部一手十手配对', cap_pairs),
              ('各模型提前选定候选', selected), ('选定候选逐手成交', all_selected_trades),
              ('前两日全部回测', early), ('后三日全部回测', final), ('后三日逐日', daily),
              ('未完整平仓回放', pd.read_csv(OUT / 'unresolved_runs.csv')),
              ('未平仓手数明细', pd.read_csv(OUT / 'unresolved_lots.csv')),
              ('退出规则定义', policy_def), ('核验范围', pd.DataFrame([audit]))]
    book = OUT / '十手双向逐点加仓_完整回测.xlsx'
    with pd.ExcelWriter(book, engine='openpyxl') as writer:
        for name, frame in sheets:
            excel_safe(frame).to_excel(writer, sheet_name=name, index=False)
            ws = writer.sheets[name]; ws.freeze_panes = 'A2'; ws.auto_filter.ref = ws.dimensions
            for cell in ws[1]:
                cell.font = Font(color='FFFFFF', bold=True)
                cell.fill = PatternFill('solid', fgColor='24685E')
                cell.alignment = Alignment(wrap_text=True, vertical='center')
            ws.row_dimensions[1].height = 32
            for column in ws.columns:
                width = max(len(str(cell.value or '')) for cell in list(column)[:150])
                ws.column_dimensions[column[0].column_letter].width = min(55, max(14, width+2))
                field = column[0].value
                if pd.api.types.is_float_dtype(frame[field].dtype) and not field.endswith('_ns'):
                    for cell in column[1:]:
                        cell.number_format = '0.00%' if field == 'win_rate' else '#,##0.00'
    from openpyxl import load_workbook
    check = load_workbook(book, read_only=True, data_only=True)
    for name, frame in sheets:
        assert check[name].max_row == len(frame)+1
    ws = check['主候选逐手成交']
    headers = [cell.value for cell in next(ws.rows)]
    idx = headers.index('entry_ns')
    for row in ws.iter_rows(min_row=2):
        assert row[idx].data_type == 's'
    check.close()
    dump(OUT / 'delivery_check.json', dict(passed=True, excel_sheets=len(sheets),
         sheet_rows={n: len(f) for n, f in sheets}, nanoseconds_stored_as_text=True,
         report_hash=digest(report), workbook_hash=digest(book)))
    files = [p for p in SOURCE.iterdir() if p.is_file()]
    files += [p for p in OUT.iterdir() if p.is_file() and p.name != 'delivery_manifest.json']
    files += [report]
    dump(OUT / 'delivery_manifest.json', {str(p.relative_to(WORKSPACE)): digest(p) for p in files})
    print('REPORT_WRITTEN', report, flush=True)
    print('WORKBOOK_VERIFIED', book, len(sheets), 'sheets', flush=True)


if __name__ == '__main__':
    main()
