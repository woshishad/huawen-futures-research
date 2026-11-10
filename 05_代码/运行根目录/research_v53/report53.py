"""Generate the reviewable v53 markdown and frozen daily summary."""
from pathlib import Path
import json
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / '04_实验结果' / 'v53_无时间限制预测持仓'
DOC = ROOT / '02_研究文档' / 'v53'
DOC.mkdir(parents=True, exist_ok=True)

def money(x):
    if pd.isna(x):
        return '—'
    return f'{float(x):,.2f}'

def pct(x):
    if pd.isna(x):
        return '—'
    return f'{100*float(x):.2f}%'

def table(df, cols, headers=None, digits=2):
    x = df[cols].copy()
    if headers:
        x.columns = headers
    return x.to_markdown(index=False, floatfmt=f'.{digits}f')

def read_result(threshold, policy, scenario):
    p = OUT / 'runs' / f'final_net{threshold}_{policy}_{scenario}.json'
    return json.loads(p.read_text(encoding='utf-8'))

def main():
    final = pd.read_csv(OUT / 'final_results.csv')
    ranking = pd.read_csv(OUT / 'training_ranking.csv')
    stress = pd.read_csv(OUT / 'internal_selected_stress.csv')
    selection = json.loads((OUT / 'selection_frozen.json').read_text(encoding='utf-8'))
    audit = json.loads((OUT / 'audit.json').read_text(encoding='utf-8'))
    metrics = pd.read_csv(ROOT / '04_实验结果' / 'v49_收益筛选与入场后形态' / 'prediction_metrics.csv')
    metrics_all = metrics[metrics.day.eq('ALL')][
        ['model', 'task', 'samples', 'accuracy', 'class_baseline', 'rmse', 'r2']].copy()
    metrics_all.to_csv(OUT / 'model_metrics_all.csv', index=False, encoding='utf-8-sig')

    selected = []
    frozen_rows = []
    daily_rows = []
    for c in selection['selected']:
        threshold = int(c['threshold'])
        policy = c['policy']['id']
        selected.append((threshold, policy))
        for scenario in ['base', 'slip1', 'latency500']:
            r = read_result(threshold, policy, scenario)
            frozen_rows.append(dict(threshold=threshold, policy=policy, scenario=scenario,
                                    trades=r['trades'], net_cny=r['net_cny'],
                                    net_per_lot=r['net_per_lot'], wins=r['wins'], losses=r['losses'],
                                    win_rate=r['win_rate'], mtm_drawdown=r['mtm_drawdown'],
                                    entries_by_day=r['entries_by_day'], min_day_net=r['min_day_net'],
                                    max_day_mtmdd=r['max_day_mtmdd'], max_portfolio=r['max_portfolio'],
                                    reversal_exits=r['reversal_exits']))
            daily_path = OUT / 'runs' / f'final_net{threshold}_{policy}_{scenario}_daily.csv'
            d = pd.read_csv(daily_path)
            for row in d.to_dict('records'):
                daily_rows.append(dict(threshold=threshold, policy=policy, scenario=scenario, **row))
    frozen = pd.DataFrame(frozen_rows)
    daily = pd.DataFrame(daily_rows)
    frozen.to_csv(OUT / 'frozen_summary.csv', index=False, encoding='utf-8-sig')
    daily.to_csv(OUT / 'frozen_daily_summary.csv', index=False, encoding='utf-8-sig')

    direction = metrics[(metrics.model == 'current_five_day') & (metrics.task == 'direction10')]
    regress = metrics[(metrics.model == 'ridge100_tp600_sl1000_h120') &
                      (metrics.task.isin(['policy_net_cny_long', 'policy_net_cny_short'])) &
                      (metrics.day == 'ALL')]
    short = direction[['day', 'samples', 'accuracy', 'class_baseline']].copy()
    short['accuracy'] = short['accuracy'].map(pct)
    short['class_baseline'] = short['class_baseline'].map(pct)
    short.columns = ['日期', '样本数', '准确率', '类别基准']
    reg = regress[['task', 'rmse', 'r2']].copy()
    reg['rmse'] = reg['rmse'].map(money)
    reg['r2'] = reg['r2'].map(lambda x: f'{float(x):.4f}')
    reg.columns = ['任务', 'RMSE（元）', 'R²']
    all_metrics = metrics_all.copy()
    all_metrics['accuracy'] = all_metrics['accuracy'].map(pct)
    all_metrics['class_baseline'] = all_metrics['class_baseline'].map(pct)
    all_metrics['rmse'] = all_metrics['rmse'].map(money)
    all_metrics['r2'] = all_metrics['r2'].map(lambda x: '—' if pd.isna(x) else f'{float(x):.4f}')
    all_metrics.columns = ['模型', '任务', '样本数', '准确率', '类别基准', 'RMSE（元）', 'R²']

    train_sel = []
    for c in selection['selected']:
        r = ranking[(ranking.threshold == c['threshold']) & (ranking.id == c['internal_run'])].iloc[0]
        train_sel.append(dict(门槛=f'> {int(c["threshold"])} 元', 规则=c['policy']['id'],
                              训练手数=r.trades, 训练净收益=money(r.net_cny),
                              逐日手数=r.entries_by_day, 最差日净收益=money(r.min_day_net),
                              最大日内浮动回撤=money(r.max_day_mtmdd),
                              训练得分=money(r.score)))
    train_table = pd.DataFrame(train_sel)
    frozen_display = frozen.copy()
    frozen_display['门槛'] = frozen_display.threshold.map(lambda x: f'> {int(x)} 元')
    frozen_display['净收益（元）'] = frozen_display.net_cny.map(money)
    frozen_display['单手净收益（元）'] = frozen_display.net_per_lot.map(money)
    frozen_display['胜率'] = frozen_display.win_rate.map(pct)
    frozen_display['浮动回撤（元）'] = frozen_display.mtm_drawdown.map(money)
    frozen_display = frozen_display[['门槛', 'policy', 'scenario', 'entries_by_day',
                                     '净收益（元）', '单手净收益（元）', '胜率',
                                     '浮动回撤（元）', 'max_portfolio', 'reversal_exits']]
    frozen_display.columns = ['入场门槛', '规则', '场景', '逐日开仓手数', '净收益（元）',
                              '单手净收益（元）', '胜率', '浮动回撤（元）', '最大持仓', '反向退出数']
    day_display = daily.copy()
    day_display['门槛'] = day_display.threshold.map(lambda x: f'> {int(x)} 元')
    day_display['净收益（元）'] = day_display.net_cny.map(money)
    day_display['单手净收益（元）'] = day_display.net_per_lot.map(money)
    day_display['浮动回撤（元）'] = day_display.mtm_drawdown.map(money)
    day_display = day_display[['门槛', 'policy', 'scenario', 'day', 'entries',
                               '净收益（元）', '单手净收益（元）', '浮动回撤（元）']]
    day_display.columns = ['入场门槛', '规则', '场景', '日期', '开仓手数',
                           '净收益（元）', '单手净收益（元）', '浮动回撤（元）']

    paired = pd.read_csv(OUT / 'paired_78_36_results.csv')
    paired_sel = pd.concat([paired[(paired.threshold == t) & (paired.policy == p)]
                            for t, p in selected], ignore_index=True)
    paired_sel['门槛'] = paired_sel.threshold.map(lambda x: f'> {int(x)} 元')
    paired_sel['每点净收益（元）'] = paired_sel.net_per_lot.map(money)
    paired_sel['胜率'] = paired_sel.win_rate.map(pct)
    paired_sel = paired_sel[['门槛', 'policy', 'trades', 'net_cny', '每点净收益（元）', '胜率']]
    paired_sel['net_cny'] = paired_sel.net_cny.map(money)
    paired_sel.columns = ['入场门槛', '规则', '固定点数', '逐点合计净收益（元）', '每点净收益（元）', '胜率']

    report = f'''# v53 无人工持仓期限的预测反向退出报告

## 结论

本轮把 v49 的入场预测继续用于退出研究：取消 5/10/20 分钟等人工持仓期限，保留净止损和连续反向预测确认，并允许最多十手账户容量。训练池内先选规则，再冻结到 23、24 日回放。两套冻结门槛在基础成本、每边一跳和 500ms 延迟下都没有通过正收益准入，因此正式结论仍为 **`cash`（空仓）**，没有实盘推荐。

`selection_frozen.json` 的 `official` 为 `{selection['official']}`。23、24 日曾参与历史研究，以下是固定历史开发验证，不是完全未见样本。

## 实验边界和实时规则

- 五日训练：2026-06-15、16、17、18、22；规则选择只用 18、22 的时间前推结果；23、24 使用同一个含五日样本的冻结模型。
- 入场沿用 v49：Ridge100 预期净收益选较高方向，分别测试预测净收益大于 0 元和大于 50 元，并要求同侧方向概率超过 50%。本轮没有重新拟合预测模型。
- 建仓后不设固定止盈，也不设 5/10/20 分钟上限；1000 元净止损始终有效。持多观察 `p_down`，持空观察 `p_up`，反向概率必须连续达到次数和持续时间门槛；候选状态规则还要求已发生的浮亏恶化或从已见峰值回吐。本次冻结的两条规则均未启用状态门槛（`state=false`），实际退出由连续反向确认、硬止损或收盘边界决定。报价过期、间隔超过 1 秒或方向恢复时确认归零。
- 没有跨交易日订单簿，未触发退出时在收盘前两秒平仓。这是市场数据边界，不是人为持仓期限。每次一手，实际与待开仓合计最多十手；100ms 入场/平仓延迟，开仓 20 元、平仓 0 元、每边半跳滑点，另外从头重放每边一跳和 500ms 场景。
- 既有 5/8/10 秒“达到成本门槛”的机会标签原样保留，没有替换成十秒末涨跌标签。

## 冻结模型证据

方向模型在后两日仍只是略高于类别基准；收益回归没有形成可用的正收益解释能力。

{short.to_markdown(index=False)}

{reg.to_markdown(index=False)}

5/8/10 秒机会分类的准确率仍与多数类基准相同，不能把高准确率当成交易优势。

下面列出冻结 v49 输入的全部 `ALL` 模型任务指标；v53 没有重新拟合这些模型。

{all_metrics.to_markdown(index=False)}

## 训练期选择

选择顺序是先要求两天每天至少 3 笔，再按“较差日净收益 + 0.25 × 总净收益 − 0.25 × 最大单日盯市回撤”排序；压力场景也必须逐日满足准入。没有根据 23/24 改规则。

{train_table.to_markdown(index=False)}

训练阶段门槛大于 0 元的选择规则基础净收益为 17,420 元，但最大盯市回撤 53,560 元；500ms 场景只产生 2/30 笔，活跃性条件也失败。门槛大于 50 元的选择规则训练基础净收益为 -5,160 元。因而不能把训练期的正数直接解释成稳健策略收益。

## 23/24 冻结回放

下表是两套事先冻结规则的完整场景；`逐日开仓手数` 形如“23日/24日”。

{frozen_display.to_markdown(index=False)}

逐日结果如下，列出开仓手数、单手净收益和日内浮动回撤：

{day_display.to_markdown(index=False)}

门槛大于 0 元、连续 3 条且持续 1 秒的规则，基础场景 9 笔合计 -5,880 元，单手 -653.33 元，浮动回撤 12,440 元；每边一跳为 -5,160 元，500ms 为 -6,700 元。门槛大于 50 元、连续 4 条且持续 2 秒的规则，基础场景 6 笔合计 -5,920 元，单手 -986.67 元，浮动回撤 7,900 元；每边一跳为 -5,100 元，500ms 为 -5,720 元。两日均没有正净收益，压力场景也未通过。

两套测试规则的平均持仓分别约为 2,786.9 秒和 844.9 秒；对应报价间隔超过 2 秒的成交分别为 7/9 和 4/6。取消人工期限后，持仓主要由预测确认失败、硬止损或收盘边界决定，模型并没有证明“继续持有”具有增量价值。

## 固定入场点诊断

22 日 78/36 个候选点的逐点退出只用于隔离退出效果，点之间可以重叠，不能累加成账户收益。

{paired_sel.to_markdown(index=False)}

即便在固定点反事实里，冻结规则也没有稳定的正逐点收益；这与账户回放的负结果方向一致。

## 审计和限制

独立审计通过：{audit['account_replays']} 次账户回放、{audit['paired_replays']} 组固定点回放、{audit['prefix_checks']} 次前缀检查、{audit['causal_state_checks']} 次状态因果检查；最大观察持仓 {audit['max_observed_positions']} 手，实际与待开仓容量、bid/ask 成交、每张一手和费用账本均通过。共记录 {audit['session_boundary_exits']} 次收盘边界退出。

审计只证明实现遵守了当前因果口径，不证明策略盈利。v53 没有新拟合预测模型；入场收益分数原本为 120 秒止盈/止损目标训练，直接用于无人工期限退出存在目标错位。数据报价有缺口，收盘边界并不等于真实可跨夜持仓。所有七日都已参与历史研发，不能宣称独立样本外泛化。

下一步应增加未参与开发的新交易日，在训练池内构造“当前清算后继续持有相对立即退出的增量价值”标签，再校准入场收益和退出策略；不能继续用 23/24 的结果调阈值，也不能把本轮训练期高收益规则直接上线。

## 文件

- [完整冻结结果](../../04_实验结果/v53_无时间限制预测持仓/final_results.csv)
- [逐日冻结结果](../../04_实验结果/v53_无时间限制预测持仓/frozen_daily_summary.csv)
- [训练选择](../../04_实验结果/v53_无时间限制预测持仓/training_ranking.csv)
- [冻结选择](../../04_实验结果/v53_无时间限制预测持仓/selection_frozen.json)
- [全部模型指标](../../04_实验结果/v53_无时间限制预测持仓/model_metrics_all.csv)
- [独立审计](../../04_实验结果/v53_无时间限制预测持仓/audit.json)
- [运行说明](../../05_代码/运行根目录/research_v53/README.md)
'''
    (DOC / '无时间限制预测持仓退出报告.md').write_text(report, encoding='utf-8')
    print('REPORT', DOC / '无时间限制预测持仓退出报告.md')

if __name__ == '__main__':
    main()
