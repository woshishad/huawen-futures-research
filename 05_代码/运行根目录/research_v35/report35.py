"""Render the v35 dynamic-exit report and a reviewable workbook."""
from common35 import *
import json


def _fmt(frame, cols=None, rows=30):
    if frame is None or not len(frame):
        return '无记录。'
    f = frame if cols is None else frame[cols]
    return f.head(rows).to_markdown(index=False)


def main():
    folders()
    selection = read(OUT / 'selection.json')
    early = pd.read_csv(OUT / 'strategy_early.csv')
    final = pd.read_csv(OUT / 'strategy_final.csv')
    paired = pd.read_csv(OUT / 'paired' / 'paired_final.csv')
    chosen = final[final.id.isin(selection['ids']) & final.stress.eq('base')].copy()
    base_cols = ['model', 'threshold', 'policy', 'trades', 'model_exits',
                 'win_rate', 'net_cny', 'mtm_drawdown', 'mean_holding_seconds']
    selected_early = early[early.id.isin(selection['ids']) & early.stress.eq('base')].copy()
    final_cols = [c for c in base_cols if c in chosen.columns]
    lines = [
        '# v35 动态持仓退出与新成本回测', '',
        '运行日期：2026-09-21；标的：SC2608。', '',
        '## 结论', '',
        f"v34 的 438 因子和低学习率增轮预测文件被完整保留，本版只重做执行策略。"
        f"固定八秒退出作为对照，动态规则在入场后继续读取当前及过去预测；最终正式决策为 **{selection['decision']}**。",
        '', '前两折使用 2026-06-17、2026-06-18 选择模型、概率门槛和退出规则；22～24 日只回放已冻结选择。'
        '七个交易日都参与过研究，因此后三日不是独立未见测试集。', '',
        '## 策略定义', '',
        '- 入场：8 秒方向概率取胜类别，分别比较 `p>.5` 和 `p>.6`；多头只在 `p_up` 取胜，空头只在 `p_down` 取胜。',
        '- 持多：后续 `p_down>.5` 触发反向退出；持空对称使用 `p_up>.5`。即时规则在第一个新预测退出，确认规则要求连续 2 秒且预测间隔不超过 1 秒。',
        '- 价格风控：净浮盈 2 跳止盈、净浮亏 10 跳止损；移动止盈版本在盈利 2 跳后从峰值回撤 2 跳退出。',
        '- 时间风控：最大持仓 60 秒或 120 秒，从成交后的决策时点计算，交易时段结束前 2 秒截断。',
        '- 成本：开仓手续费 20 元、平仓 0 元、开平各半跳现金滑点，往返固定 120 元；开仓费用只发生一次。',
        '- 执行：100ms 延迟、2 秒入场超时、价差不超过 3 跳、单手单仓、平仓后冷却 2 秒、每日最多 30 笔，日亏损只停止新开仓。',
        '', '## 退出规则网格', '',
        _fmt(pd.DataFrame([
            dict(policy=k, **v) for k, v in POLICIES.items()
        ])), '',
        '## 前两折冻结结果', '',
        _fmt(selected_early.sort_values(['model', 'threshold']), final_cols), '',
        '每个模型保留一条事前最优候选；若没有达到“至少 10 笔、两日均盈利、无未平仓”的门槛，只作诊断，不进入实盘。', '',
        '## 22～24 日完整策略结果', '',
        _fmt(chosen.sort_values(['model', 'threshold']), final_cols), '',
        '完整策略会因持仓时间变化而改变后续开仓集合；不能把它与固定八秒逐笔结果直接当成同一批交易。', '',
        '## 固定入场逐笔配对', '',
        _fmt(paired.sort_values(['model', 'threshold', 'policy', 'decision_ns']),
             ['model', 'threshold', 'policy', 'trade_date', 'direction', 'fixed8_net_cny',
              'dynamic_net_cny', 'delta_net_cny', 'fixed8_holding_seconds',
              'dynamic_holding_seconds', 'fixed8_exit_reason', 'dynamic_exit_reason'], rows=60), '',
        '配对表固定使用同一条八秒基准入场，只比较退出时间；完整回测另行计入占仓和重新开仓。', '',
        '## 证据边界', '',
        '准确率约四十几个百分点是三分类逐点指标，不能直接当作扣除 120 元成本后的交易胜率。'
        '本版也没有把八秒净收益模型冒充 60/120 秒持仓价值模型；滚动方向只是一条退出规则。'
        '若要学习最优平仓，应另建“从当前持仓继续 5/10/30 秒相对立即平仓”的因果标签。', '',
        '结果文件：`strategy_early.csv`、`strategy_final.csv`、`paired/paired_final.csv`、`audit/audit.json`。'
    ]
    (DOC / '第三十五版动态持仓退出新成本回测.md').write_text('\n'.join(lines), encoding='utf-8')
    workbook = OUT / '动态持仓退出_新成本回测.xlsx'
    with pd.ExcelWriter(workbook, engine='openpyxl') as writer:
        for name, frame in [('前两折全部策略', early), ('前两折冻结候选', selected_early),
                            ('后三日冻结策略', chosen), ('固定入场逐笔配对', paired),
                            ('策略定义', pd.DataFrame([dict(policy=k, **v) for k, v in POLICIES.items()]))]:
            frame.to_excel(writer, sheet_name=name, index=False)
            ws = writer.sheets[name]
            ws.freeze_panes = 'A2'
            ws.auto_filter.ref = ws.dimensions
    print('REPORT_WRITTEN', DOC / '第三十五版动态持仓退出新成本回测.md', flush=True)


if __name__ == '__main__':
    main()
