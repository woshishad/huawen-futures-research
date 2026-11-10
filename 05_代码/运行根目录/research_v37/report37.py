"""Report absolute net PnL separately from improvements against controls."""
from common37 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill

LABELS = dict(model='模型', mode='经济模型', policy='退出规则', probability='方向门槛', margin='净收益门槛元',
    scope='反向处理', cap='总持仓上限', stress='成本场景', trades='成交手数', net_cny='实际净收益元',
    gross_cny='毛收益元', fee_cny='手续费元', slippage_cny='滑点元', mtm_drawdown='账户最大回撤元',
    win_rate='净盈利比例', mean_net_cny='每手净收益元', mean_holding_seconds='平均持仓秒', day='交易日',
    min_day_net='最差日净收益元', gate_pass='早期通过门槛', qualified_signals='合格信号数',
    capacity_blocks='满仓阻挡数', max_gross_lots='峰值持仓', phase='评价阶段',
    fit_rows='拟合样本数', calibration_rows='校准样本数', feature_count='因子数')


def table(frame, columns=None):
    if frame.empty:
        return '无记录。'
    f = frame.copy() if columns is None else frame[columns].copy()
    mappings = dict(model=dict(full438='438因子', top64='训练期筛选64因子', direction_only='纯八秒方向对照'),
        mode=dict(direct='直接净收益', payoff='概率与盈亏幅度', direction='不加经济门槛'),
        policy=dict(balanced60='60秒止盈400止损400', trend120='120秒止盈800止损500', trail120='120秒移动止盈'),
        scope=dict(none='仅价格与到期', all='反向确认全平', latest='反向确认平最新一手'),
        stress=dict(base='开20平0每边半跳', fee40='开仓费升至40', slip1='每边滑点升至1跳', latency500='延迟升至500ms'))
    for col, names in mappings.items():
        if col in f:
            f[col] = f[col].map(names).fillna(f[col])
    if 'win_rate' in f:
        f['win_rate'] = f.win_rate.map(lambda x: f'{x:.2%}' if pd.notna(x) else '无成交')
    return f.round(2).rename(columns=LABELS).fillna('-').to_markdown(index=False, floatfmt='.2f')


def safe_excel(frame):
    f = frame.copy()
    for col in f:
        if col.endswith('_ns') or col in ['fit_label_end', 'calibration_start', 'calibration_label_end', 'evaluation_start']:
            f[col] = f[col].map(lambda x: '' if pd.isna(x) else str(int(x)))
    return f


def plot(main_id, comparison_id):
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.8), constrained_layout=True)
    for ax, ident, title in zip(axes, [main_id, comparison_id],
                              ['Early global candidate: 64-factor direct net model', 'Early 438-factor direct-net candidate']):
        for cap, color in [(1, '#278079'), (10, '#bb4055')]:
            path = OUT / 'curves' / f'{ident}_final_base_cap{cap}.parquet'
            c = pd.read_parquet(path)
            if len(c):
                ax.plot(np.arange(len(c)), c.equity_cny, label=f'Cap {cap}', color=color, linewidth=1.)
                starts = c.reset_index().groupby('trade_date', sort=False)['index'].first()
                ax.set_xticks(starts.to_numpy(), starts.index)
            else:
                ax.plot([0, 1], [0, 0], label=f'Cap {cap}: no entries', color=color)
        ax.axhline(0, color='#555555', linewidth=.6); ax.grid(alpha=.2)
        ax.set_title(title); ax.set_ylabel('Net liquidation equity, CNY'); ax.legend(loc='lower left')
    axes[1].set_xlabel('Quote events in chronological order; overnight gaps omitted')
    fig.savefig(OUT / 'candidate_equity.png', dpi=160); plt.close(fig)


def main():
    summary = read(OUT / 'summary.json'); audit = read(OUT / 'audit.json'); assert audit['passed']
    selection = read(OUT / 'selection.json'); main_id = selection['global_choice']['id']
    full_id = next(x['id'] for x in selection['choices'] if x['model'] == 'full438' and x['mode'] == 'direct')
    early = pd.read_csv(OUT / 'strategies_early.csv'); final = pd.read_csv(OUT / 'strategies_final.csv')
    rank = pd.read_csv(OUT / 'early_ranking.csv'); selected = pd.read_csv(OUT / 'selected_final.csv')
    candidates = selected[selected.cap.eq(10) & selected.stress.eq('base')]
    first = candidates[candidates.id.eq(main_id)].iloc[0]; full = candidates[candidates.id.eq(full_id)].iloc[0]
    daily = pd.read_csv(OUT / 'daily_final.csv')
    candidate_daily = daily[daily.id.isin([main_id, full_id]) & daily.stress.eq('base') & daily.cap.eq(10)]
    candidate_daily = candidate_daily.merge(candidates[['id', 'model']], on='id', validate='many_to_one')
    paired = pd.read_csv(OUT / 'economic_vs_direction.csv')
    paired_main = paired[paired.id.isin([main_id, full_id])]
    scores = pd.read_csv(OUT / 'prediction_scores.csv')
    training = pd.read_csv(OUT / 'training_boundaries.csv')
    label_stats = pd.read_csv(OUT / 'label_distribution.csv'); label_info = read(OUT / 'labels_ready.json')
    main_trades = pd.read_parquet(OUT / 'main_candidate_trades.parquet')
    all_trades = pd.read_parquet(OUT / 'selected_trades.parquet')
    diagnostic_trades = all_trades[all_trades.id.isin([main_id, full_id]) & all_trades.cap.eq(10) & all_trades.stress.eq('base')].copy()
    for field in ['entry_ns', 'exit_ns']:
        diagnostic_trades[field.replace('_ns', '_shanghai')] = pd.to_datetime(diagnostic_trades[field], unit='ns', utc=True).dt.tz_convert('Asia/Shanghai').astype(str)
    csv(OUT / '两条净收益候选逐手成交.csv', safe_excel(diagnostic_trades))
    plot(main_id, full_id)
    results_cols = ['model', 'mode', 'policy', 'margin', 'probability', 'scope', 'trades', 'net_cny', 'mtm_drawdown']
    stress = selected[selected.id.isin([main_id, full_id])].copy()
    early_chosen = rank[rank.id.isin(selection['ids'])]
    features = []
    for phase in PHASES:
        f = read(OUT / 'checkpoints' / f'features_{phase}.json')
        features.extend(dict(phase=phase, rank=k+1, index=i, feature=FEATURES[i]) for k, i in enumerate(f['columns']))
    feature_table = pd.DataFrame(features); csv(OUT / 'selected64_features.csv', feature_table)
    cols = ['model', 'trades', 'net_cny', 'trades_direction_only', 'net_cny_direction_only', 'delta_net_cny']
    lines = [
        '# v37 经济目标与盈亏结构优化', '', '运行日期：2026-09-22；标的：SC2608。', '',
        '## 结论', '',
        f"已新增训练 {summary['new_model_fits']} 个经济预测模型，完成 {summary['early_runs']} 次早期回放、"
        f"{summary['final_runs']} 次最终及压力回放。提前选定的438因子直接净收益候选在后三日 {int(full.trades)} 笔、"
        f"**实际净收益 {full.net_cny:+,.0f} 元**；早期全局排名第一的64因子候选 {int(first.trades)} 笔、"
        f"**实际净收益 {first.net_cny:+,.0f} 元**。正数是扣除全部题设成本后的净盈利，不是少亏金额。", '',
        f"前两日没有组合通过“至少十手、两日分别盈利、无未平仓”的门槛，正式策略仍为 **{selection['decision']}**。"
        '找到小样本盈利线索，但没有实现已验证、可重复的稳定盈利。不得将后三日盈利的438因子候选追认为早期全局赢家。', '',
        '## 为什么调整模型与策略', '',
        'v36 只凭方向概率逐点开仓，常会在同一段行情中反复付出价差和固定成本。原净止盈200元、净止损1,000元的名义二点盈亏结构，'
        '忽略到期退出和超价成交时也要超过83.33%的盈利比例才能回本；真实交易应依据实际平均盈利、平均亏损和费用判断。'
        '提高方向准确率或扩大仓位，并不能直接保证整笔净收益为正。', '',
        '本轮让新增模型学习“按明确退出规则完成一手后能净赚多少”，再用八秒方向辅助入场；同时比较更均衡的价格风控。'
        '只看多/看空不再足以入场，原始与校准后的经济预测必须同时超过预设门槛。', '',
        '## 新模型与时间验证', '',
        '继续使用已按新成本更新的438项因果因子，其中已有过去60/120秒等统计信息。当前快照树模型与训练期筛选64因子树模型作对照；'
        '本轮没有新训练完整历史序列神经网络，也没有改变已有八秒方向、八秒净收益率标签。', '',
        '- 438因子：CatBoost深度4、学习率0.025、600轮、L2正则80。',
        '- 64因子：只按当前折拟合子集的重要性和相关性筛选，深度3、学习率0.02、800轮、L2正则80。',
        '- 每种模型训练六输出净收益回归和六输出盈利分类，覆盖三个退出政策乘多空两侧。',
        '- 每折历史样本的后25%仅作时间校准，前75%拟合；拟合到校准之间清除120秒重叠，并要求实际标签结束再加10秒早于校准起点。校准不回流重训。',
        '- 直接净收益分支用校准块的平均残差修正；概率分支先做Platt校准，再按拟合期条件盈利/亏损幅度计算预期净收益。原始和校准值均须过门槛，避免仅靠上移截距制造开仓。',
        '- 15/16日历史预测17日，15～17日历史预测18日；17/18日选参数并冻结，再用15～18日历史拟合/校准评价22～24日。', '',
        table(training, ['model', 'phase', 'feature_count', 'fit_rows', 'calibration_rows']), '',
        f"共有 {label_info['anchors']:,} 个每2秒因果锚点，其中六个政策方向标签都满足质量条件的 {label_info['valid']:,} 个，"
        f"占 {label_info['valid']/label_info['anchors']:.2%}。未来报价缺口超过2秒、平仓迟到超过2秒或无法平仓的标签不用于拟合，取消订单标签记0。"
        '训练样本可能偏向连续报价时段，这是当前重要限制；实际回测完全不以未来标签有效性筛选信号。', '',
        '## 预设退出与开仓规则', '',
        '|退出目标|最长时间|每手净止盈|每手净止损|移动止盈|',
        '|---|---:|---:|---:|---|',
        '|balanced60|60秒|400元|400元|无|',
        '|trend120|120秒|800元|500元|无|',
        '|trail120|120秒|无固定止盈|600元|净浮盈400元后，峰值回撤300元触发|', '',
        '净值阈值只是下达平仓单的触发条件，实际成交受延迟和挂单量影响。另分别比较不使用反向、反向持续2秒后全平、反向持续2秒后只平最新一手；'
        '每个新反向点可继续逐手平。反向使用未经经济门槛篡改的八秒方向概率，对侧概率必须大于0.5，预测间隔超过1秒或中断就重置确认。', '',
        '入场要求八秒方向的赢家为上涨或下跌，概率超过0.4/0.5，并且该侧原始及校准经济预测都超过0/100元。'
        '每个合格点可开一手，多仓、空仓和待成交开仓合计上限十手；无冷却、无每日笔数限制，每手独立时间、成本和风控，允许双向。', '',
        '价格退出标签不包含未来滚动预测；反向确认是额外回测的风险规则，因此没有把价格退出预期收益冒充精确的滚动预测退出价值。', '',
        '144个经济过滤组合，加18个同方向/同风控但无经济门槛的控制，共162个组合。早期324次回放；最终162次加5个提前选定候选的一手控制、费用/滑点/延迟压力20次，共182次。', '',
        '成本仍为开20元、平0元、开平各半跳，往返120元，盘口价差体现在成交报价中。100ms延迟、两秒入场超时、价差不超过三跳；'
        '同刻订单共享一档量，平仓优先，只有成交平仓才释放额度。时段末清仓从原提前2秒改为提前10秒，最后30秒不新开仓。'
        '仍不模拟保证金收益率、逐订单队列或市场冲击。', '',
        '## 前两日提前选择', '',
        table(early_chosen, ['model', 'mode', 'policy', 'margin', 'probability', 'scope', 'trades', 'net_cny', 'min_day_net', 'gate_pass']), '',
        '排序先看是否通过门槛，再按净收益减去最大单日回撤四分之一；全部失败则只保存诊断候选并保持空仓。'
        '64因子直接收益候选早期23笔+340元，其中一天-1,040元；不能用两日合计盈利替代逐日稳定性。', '',
        '## 后三日实际净收益', '',
        table(candidates, results_cols), '',
        table(candidate_daily, ['model', 'day', 'trades', 'net_cny', 'mtm_drawdown']), '',
        '![两条提前选定净收益候选的净值](../../04_实验结果/v37_经济目标与盈亏结构优化/candidate_equity.png)', '',
        '## 相同方向和退出下的经济过滤', '',
        table(paired_main, cols), '',
        '右侧对照保持相同八秒方向模型、概率门槛、价格风控、反向规则和十手上限，仅去掉经济入场过滤。'
        '`delta_net_cny` 是相对改善，`net_cny` 才是实际净收益。它们是完整账户回放，过滤后实际交易集合会改变。'
        '不能与v36不同模型、不同止盈止损的总收益直接当作同条件增量。', '',
        '## 成本和仓位压力', '',
        table(stress, ['model', 'cap', 'stress', 'trades', 'net_cny', 'mtm_drawdown', 'win_rate']), '',
        '每项压力单独重新撮合，费用会改变止盈止损触发时刻，不能仅从基准收益减去新增费用。'
        '438因子候选每边滑点升至一跳后净亏580元；目前盈利幅度不足以覆盖该执行变化。', '',
        '## 逐手证据', '',
        table(diagnostic_trades, ['model', 'trade_date', 'direction', 'entry_shanghai', 'exit_shanghai',
                                  'gross_cny', 'fee_cny', 'slippage_cny', 'net_cny', 'holding_seconds', 'exit_reason']), '',
        '两条直接净收益候选的所有基准交易均在上表，不只列盈利交易。前两日筛选、后三日核验和压力结果分别保存，绝不把收益改善额写成净盈利。', '',
        '交易日按期货交易日归属，前日晚盘归入下一交易日；上海时间列显示实际日历日期。'
        '两条候选本轮实际成交均为空单，尚无多头盈利证据。438因子候选四笔中的两笔在同一秒连续开仓，不能当作独立的两次预测成功；'
        '四笔都由止损或到期退出，没有触发反向确认，因此本轮正收益也不能证明反向全平或逐手平有增量。', '',
        '## 全网格与结论边界', '',
        f"最终162个基准组合有 {summary['final_positive']} 个正净收益、{summary['final_losing']} 个负净收益、"
        f"{summary['final_zero_trades']} 个零成交。正收益条目包含同批交易的多种退出版本，不能按独立成功次数计算。"
        '最终网格不改变早期冻结选择；最高净收益也只有220元。', '',
        f"独立核验通过：{audit['reproduced_model_bundles']} 个模型包全量预测复现、{audit['independent_label_sides']} 个真实行情标签方向与账户撮合对照、"
        f"{audit['ledger_files']} 份成交账本核验、{audit['independent_account_replays']} 次独立账户复演及 {audit['rebuilt_equity_curves']} 条账户净值重建。"
        f"未完整平仓回放 {audit['incomplete_runs']} 次。另有5项新增行为测试和144组随机行情双执行器比较通过。", '',
        '七个交易日均已反复用于研发，不是新的独立测试。盈利候选只有四笔，不能估出可靠的日收益、年化收益或胜率区间；'
        '概率校准和幅度模型仍受小样本、行情变化及长标签覆盖缺口影响。继续在同七天上反复挑最高收益很容易得到偶然结果。', '',
        '## 下一步研究重点', '',
        '保留本轮两条净收益候选及全部失败分支。优先补充更多完整、未参与调参的交易日，检查断流区间与交易所会话；'
        '再按时间滚动评价“入场质量、连续加仓的边际收益、实际成交成本”。八秒方向继续作为输入与风险信号，'
        '经济标签需继续贴近真实持仓规则。只有独立日期的净收益和成本压力同时成立，才把小样本盈利推进为可交易结论。', '',
        '完整数据见 `经济目标与策略优化_完整实验.xlsx`、`两条净收益候选逐手成交.csv`、`economic_vs_direction.csv`、`selection.json` 和 `audit.json`。',
    ]
    report = DOC / '第三十七版经济目标与盈亏结构优化.md'
    report.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    sheets = [('提前选定候选', candidates), ('前两日选定结果', early_chosen), ('两候选逐日', candidate_daily),
              ('两候选逐手成交', diagnostic_trades), ('成本及仓位压力', stress), ('同条件经济过滤对照', paired),
              ('全部选定候选逐手', all_trades), ('前两日全部回测', early), ('后三日全部回测', final),
              ('全部逐日', daily), ('模型经济评分', scores), ('训练时间边界', training),
              ('逐日标签分布', label_stats), ('各折64因子', feature_table), ('核验范围', pd.DataFrame([audit]))]
    book = OUT / '经济目标与策略优化_完整实验.xlsx'
    with pd.ExcelWriter(book, engine='openpyxl') as writer:
        for name, frame in sheets:
            safe_excel(frame).to_excel(writer, sheet_name=name, index=False)
            ws = writer.sheets[name]; ws.freeze_panes = 'A2'; ws.auto_filter.ref = ws.dimensions
            for cell in ws[1]:
                cell.font = Font(color='FFFFFF', bold=True); cell.fill = PatternFill('solid', fgColor='24685E')
            for cells in ws.columns:
                field = cells[0].value
                width = max(len(str(c.value or '')) for c in cells[:100])
                ws.column_dimensions[cells[0].column_letter].width = min(54, max(15, width+2))
                if pd.api.types.is_float_dtype(frame[field].dtype):
                    for cell in cells[1:]:
                        cell.number_format = '0.00%' if field == 'win_rate' else '#,##0.00'
    wb = load_workbook(book, read_only=True, data_only=True)
    for name, frame in sheets:
        assert wb[name].max_row == len(frame)+1
    ws = wb['两候选逐手成交']; rows = list(ws.values); k = rows[0].index('entry_ns')
    assert [r[k] for r in rows[1:]] == diagnostic_trades.entry_ns.astype(str).tolist()
    wb.close()
    dump(OUT / 'delivery_check.json', dict(passed=True, worksheets=len(sheets), exact_nanosecond_roundtrip=True,
         workbook_hash=digest(book), report_hash=digest(report)))
    files = [p for p in SOURCE.iterdir() if p.is_file()]
    files += [p for p in OUT.iterdir() if p.is_file() and p.name != 'delivery_manifest.json']
    files += [report]
    dump(OUT / 'delivery_manifest.json', {str(p.relative_to(WORKSPACE)): digest(p) for p in files})
    print('REPORT_WRITTEN', report, flush=True)
    print('WORKBOOK_VERIFIED', len(sheets), 'sheets', flush=True)


if __name__ == '__main__':
    main()
