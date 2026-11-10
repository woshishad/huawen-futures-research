"""Version-by-version methods, coverage, results and a reviewable workbook."""
from common31 import *
from catalog31 import CATALOG, HISTORICAL
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter


def table(frame, columns=None):
    if columns is not None:
        frame = frame[columns]
    if not len(frame):
        return '无记录。'
    f = frame.copy()
    for c in f:
        if pd.api.types.is_float_dtype(f[c]):
            f[c] = f[c].map(lambda v: '' if pd.isna(v) else f'{v:,.3f}' if abs(v)<10 else f'{v:,.1f}')
    return f.to_markdown(index=False)


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')


def methods():
    lines = ['# 历史实验总结与逐项改进方案', '',
        '整理日期：2026-09-21。本文件汇总已存在的v01-v30实验，历史数字保留当时费用及覆盖域。'
        '本次重跑完成结果另见同目录的《全部实验总结与新条件改进复查报告》。', '',
        '## 成本和共同原理', '',
        '每手开仓20元、平仓0元，开平每次各0.5跳。SC每跳100元，往返手续费加滑点120元，报价价差另外体现在成交价格中。'
        '固定期限的成交收益可在成交时点不变时精确换算成本；带止盈止损的策略必须重新模拟完整路径。'
        '净收益和盈利事件标签、历史校准、成本相关因子及门槛均需同步更新。', '',
        '按15/16→17、15/16/17→18前推，选定后15～18重训并评价22～24。七日已反复参与研究，不能称为新的独立测试。'
        '方向准确率、逐点盈利概率、真实成交胜率和净收益分别报告。', '',
        '本轮逐版覆盖核心实验方向，并盘点全部已保存预测。原40组及252组方向调参网格不全部重新训练，'
        '其冻结模型与方向评分保留，能够转成交易信号的预测按新条件重放。每版改进范围以下文为准。', '']
    for i, name, principle, change in CATALOG:
        lines += [f'## v{i:02d} {name}', '', f'历史结果：{HISTORICAL[i]}', '',
                  f'实验思路与原理：{principle}', '', f'本次改进与复查：{change}', '']
    lines += ['## 历史证据入口', '',
        '- [原版本路线](../../01_研究总览/实验路线与版本关系.md)',
        '- [历轮报告索引](../README.md)',
        '- [v31代码与运行顺序](../../05_代码/运行根目录/research_v31/README.md)', '']
    lines += ['## 独立附属实验', '',
        '策略v1初始版与费用修正版：将176因子基线和早期赢家预测变成方向/确认信号。两份历史信号分别保留，'
        '本轮均在新成本、统一单仓执行器下重新回放；结果写入旧预测统一回放表，不能与原执行政策逐项等同。', '',
        'v10八秒机会诊断、v17画像及v18改进诊断：属于事后机会、样本重叠、分数漂移和校准研究，'
        '本轮以新成本标签分布、训练内规则重新筛选、历史前推融合及逐笔回放复查核心问题。事后盈利位置不用于当前入场。', '',
        '七日行情图册：用于理解价格、成交和持仓走势，原行情未改变，因此保留原图册作为EDA证据，'
        '不会把整日最高/最低价作为提前可用因子。新成本经济性图另行生成。', '']
    write(DOC/'历史实验总结与逐项改进方案.md', '\n'.join(lines))


def main():
    methods()
    audit = read(OUT/'audit.json')
    assert audit['passed']
    selection = read(OUT/'frozen_selection.json')
    results = pd.read_csv(OUT/'strategy_final.csv')
    base = results[results.stress.eq('base')].set_index('id')
    rows = []
    for choice in selection['choices']:
        r = base.loc[choice['id']]
        rows.append(dict(版本=f"v{choice['version']:02d}", 实验=CATALOG[choice['version']-1][1],
            模型=choice['model'], 目标=choice['target'], 退出秒数=choice['horizon'], 退出方式=choice['kind'],
            入场条件=choice['gate'], 前两折净收益=choice['early_net'], 前两折成交=choice['early_trades'],
            前两折均盈利=choice['early_pass'], 后三日成交=int(r.trades), 后三日净收益=float(r.net_cny),
            盯市回撤=float(r.mtm_drawdown), 胜率=r.win_rate, recipe_id=choice['id'], 结果来源='本次改进重训及重回测'))
    rule_selection = read(OUT/'rule_frozen_selection.json')['choices']
    rule_result = pd.read_csv(OUT/'rule_results_final.csv')
    for choice in rule_selection:
        if choice['version'] != 'v17':
            continue
        r = rule_result[rule_result.rule.eq(choice['rule']) & rule_result.horizon.eq(choice['horizon'])].iloc[0]
        rows.append(dict(版本='v17', 实验=CATALOG[16][1], 模型=choice['rule'], 目标='h8机会',
            退出秒数=choice['horizon'], 退出方式='protected', 入场条件='causal_rule',
            前两折净收益=choice['net'], 前两折成交=choice['trades'], 前两折均盈利=choice['early_pass'],
            后三日成交=int(r.trades), 后三日净收益=float(r.net_cny), 盯市回撤=float(r.mtm_drawdown),
            胜率=r.win_rate, recipe_id=r.tag, 结果来源='原规则及新成本训练内筛选对照'))
    selected = pd.DataFrame(rows).sort_values('版本').reset_index(drop=True)
    assert set(selected.版本) == {f'v{i:02d}' for i in range(1,31)}
    csv(OUT/'逐版早期选定结果.csv', selected)
    side_daily = []
    for r in selected.drop_duplicates('recipe_id').itertuples(index=False):
        path = OUT/'trades'/f'{r.recipe_id}_final_base.csv'
        if not path.exists():
            path = OUT/'trades'/f'{r.recipe_id}.csv'
        trades = pd.read_csv(path)
        for (day, direction), g in trades.groupby(['trade_date','direction']):
            side_daily.append(dict(model=r.模型, recipe_id=r.recipe_id, early_pass=r.前两折均盈利,
                day=day, side='long' if direction==1 else 'short', trades=len(g), gross_cny=float(g.gross_cny.sum()),
                fee_cny=float(g.fee_cny.sum()), slippage_cny=float(g.slippage_cny.sum()), net_cny=float(g.net_cny.sum()),
                wins=int((g.net_cny>0).sum()), mean_holding_seconds=float(g.holding_seconds.mean())))
    side_daily = pd.DataFrame(side_daily)
    csv(OUT/'selected_side_daily.csv', side_daily)
    records = pd.concat([pd.read_csv(p) for p in sorted((OUT/'checkpoints').glob('*_scores.csv'))], ignore_index=True)
    csv(OUT/'prediction_scores.csv', records)
    inventory = pd.read_csv(OUT/'archive_inventory.csv')
    archives = pd.read_csv(OUT/'archive_results.csv')
    coverage = pd.DataFrame([dict(版本=f'v{i:02d}', 实验=name, 历史结论=HISTORICAL[i], 思路与原理=principle, 本次改进及边界=change)
                             for i,name,principle,change in CATALOG])
    csv(OUT/'实验思路与改进清单.csv', coverage)
    cp = [dict(read(p), checkpoint=p.name) for p in (OUT/'checkpoints').glob('*.json')]
    resources = pd.DataFrame([{k:v for k,v in r.items() if k != 'files'} for r in cp])
    csv(OUT/'training_resources.csv', resources)
    raw_control = pd.read_csv(OUT/'controls_v29/strategy_results_final.csv')
    controls = raw_control[raw_control.stress.eq('base')]
    primary = controls[controls.id.eq('stack_rules_d5_lr030_n700_direction_fixed60')].iloc[0]
    reference_trades = pd.read_csv(OUT/'controls_v29/trades/stack_rules_d5_lr030_n700_direction_fixed60_final_base.csv')
    old30 = pd.read_csv(OUT/'controls_v30/strategy_final.csv')
    hold = pd.read_csv(OUT/'holding/holding_strategy_final.csv')
    workbook = OUT/'全部实验思路_改进_新成本结果.xlsx'
    sheets = {
        '逐版选定结果': selected, '实验原理与改进': coverage, '新模型全部评分': records,
        '前两折回测': pd.read_csv(OUT/'strategy_early.csv'), '后三日全部回测': results,
        '逐日结果': pd.read_csv(OUT/'daily_final.csv'), '训练资源与边界': resources,
        '选定策略多空归因': side_daily,
        '旧预测文件清单': inventory, '旧预测统一回放': archives,
        '规则早期': pd.read_csv(OUT/'rule_results_early.csv'), '规则后三日': rule_result,
        '新标签经济性': pd.read_csv(OUT/'label_distribution.csv'), '原v29精确复演': raw_control,
        '原v30精确复演': old30, '持仓价值重训': hold,
        '原盈利对照逐笔账本': reference_trades,
        '核验': pd.DataFrame([dict(检查=k, 结果=str(v)) for k,v in audit.items()]),
        '因子离场审计修正': pd.read_csv(OUT/'corrections/factor_pullback/changes.csv'),
    }
    from common30 import group
    changed = set(read(OUT/'prepared.json')['changed_factors'])
    factors = pd.DataFrame([dict(序号=i+1, 因子=n, 分组=group(n), 本次成本重算=n in changed)
                            for i,n in enumerate(FEATURES)])
    csv(OUT/'factor_catalog.csv', factors)
    sheets['438因子与成本修正'] = factors
    for v, directory in [(26,'v26_CatBoost方向调参'), (27,'v27_CatBoost精调与面试报告')]:
        for filename, title in [('parameter_ranking.csv','参数排名'), ('early_scores.csv','早期评分')]:
            historical = pd.read_csv(WORKSPACE/'04_实验结果'/directory/filename)
            sheets[f'原v{v}{title}'] = historical.assign(来源='历史方向标签评分，未在本次全部重训')
    with pd.ExcelWriter(workbook, engine='openpyxl') as writer:
        for name, frame in sheets.items():
            f = frame.copy()
            for c in f:
                if f[c].map(lambda x: isinstance(x, (dict, list))).any():
                    f[c] = f[c].map(lambda x: json.dumps(x, ensure_ascii=False) if isinstance(x, (dict, list)) else x)
                if pd.api.types.is_integer_dtype(f[c]) and (f[c].abs() > 10**15).any():
                    f[c] = f[c].astype(str)
            f.to_excel(writer, sheet_name=name, index=False)
            ws = writer.sheets[name]
            ws.freeze_panes = 'A2'
            ws.auto_filter.ref = ws.dimensions
            for cell in ws[1]:
                cell.font = Font(bold=True, color='FFFFFF')
                cell.fill = PatternFill('solid', fgColor='254A43')
                cell.alignment = Alignment(wrap_text=True)
            for j, c in enumerate(f.columns, 1):
                width = max(len(str(c))*1.5, min(42, max((len(str(v)) for v in f[c].head(100)), default=10)*1.2))
                ws.column_dimensions[get_column_letter(j)].width = min(50, max(13, width))
            if name == '实验原理与改进':
                for row in ws.iter_rows(min_row=2):
                    for cell in row:
                        cell.alignment = Alignment(wrap_text=True, vertical='top')
                    ws.row_dimensions[row[0].row].height = 100
            if name == '逐版选定结果':
                for row in ws.iter_rows(min_row=2):
                    for cell in row:
                        cell.alignment = Alignment(wrap_text=True, vertical='center')
                    ws.row_dimensions[row[0].row].height = 34
    unique = selected.drop_duplicates('recipe_id').copy()
    fig, ax = plt.subplots(figsize=(11,6))
    colors = ['#16735b' if v>0 else '#b54048' for v in unique.后三日净收益]
    ax.barh(np.arange(len(unique)), unique.后三日净收益, color=colors)
    ax.set_yticks(np.arange(len(unique)), unique.版本)
    ax.axvline(0, color='#777777', linewidth=.8)
    ax.set_xlabel('Net P&L (CNY), June 22-24; selected only on June 17-18')
    ax.set_title('Distinct selected recipes under open 20 / close 0 / 0.5 tick per execution')
    ax.grid(axis='x', alpha=.2)
    fig.tight_layout()
    fig.savefig(OUT/'selected_results.png', dpi=150)
    plt.close(fig)
    costs = pd.read_csv(OUT/'label_distribution.csv')
    keep = [f'h{h}_{s}' for h in [8,30,60,120] for s in SIDES]
    positive = costs[costs.target.isin(keep)].copy()
    fig, ax = plt.subplots(figsize=(8,4))
    for side, color in [('long','#16735b'),('short','#b54048')]:
        values = [positive[positive.target.eq(f'h{h}_{side}')].positive_rate.mean()*100 for h in [8,30,60,120]]
        ax.plot([8,30,60,120], values, marker='o', label=side, color=color)
    ax.set_xlabel('Policy horizon (seconds)')
    ax.set_ylabel('Mean daily positive label rate (%)')
    ax.set_title('Overlapping hypothetical labels, not executed trade win rate')
    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(OUT/'label_economics.png', dpi=150)
    plt.close(fig)
    negative = int((unique.后三日净收益<0).sum())
    positive_n = int((unique.后三日净收益>0).sum())
    zero = int((unique.后三日净收益==0).sum())
    passed = selected[selected.前两折均盈利].drop_duplicates('recipe_id')
    lines = ['# 全部实验总结与新成本复查', '', '运行日期：2026-09-21。研究对象：SC2608。', '',
        '## 1. 本轮结论与完成范围', '',
        f'已逐版整理v01-v30的实验原理，并完成{len(cp)}个新模型配置折、持仓价值3折重训。'
        f'旧预测共盘点{len(inventory)}个文件，完成{len(archives)}次统一口径回放；原v29另有270次精确复演。', '',
        f'新策略共{len(pd.read_csv(OUT/"strategy_early.csv"))+len(results)}次回放，'
        f'规则对照{len(pd.read_csv(OUT/"rule_results_early.csv"))+len(rule_result)}次；'
        '以上是不同配置/阶段/压力的回测次数，不是独立交易或独立数据集数量。', '',
        f'按前两折选择、去除不同版本重复引用的策略后，{len(unique)}个不同方案在后三日为：'
        f'{positive_n}个盈利、{negative}个亏损、{zero}个零收益。'
        f'原历史盈利对照精确复现：{int(primary.trades)}笔、净收益{primary.net_cny:+,.0f}元。', '',
        '**“全部实验”在本轮指逐版覆盖核心思路及可用历史信号，不代表所有旧参数网格、每个旧网络及每个校准变体全部从头重训。** '
        '每版实际变更见第4节；旧方向参数评分和未重训变体保留来源。v26的40组、v27的252组未全部重新训练。'
        '因此，这是一轮完整的实验方向复查和系统改进对照，不能写成对所有历史配置的逐字复刻。', '',
        '七个交易日均已反复参与研发。后三日是按时间在后的研究评价，不是新的独立测试集；策略结论仍维持研究用途，不能据此宣称稳定盈利。', '',
        '通过“两折都盈利”门槛的去重候选，在后续日期的结果如下。这组结果优先于事后挑选后三日最高收益：', '',
        table(passed, ['模型','退出秒数','前两折净收益','后三日成交','后三日净收益','盯市回撤']), '',
        '逐日多空归因可进一步区分模型方向/择时失效与成本拖累：', '',
        table(side_daily[side_daily.early_pass], ['model','day','side','trades','gross_cny','net_cny']), '',
        '## 2. 新条件如何进入模型', '',
        '- SC最小跳动0.1元/桶，合约乘数1,000桶，一跳价值100元。',
        '- 每手开仓手续费20元，平仓0元；每次开仓和平仓各0.5跳滑点，各50元。',
        '- 往返固定支出120元，即1.2跳；买卖价差已计入报价毛收益，不重复扣除。',
        '- 相对原开40平240、每边1跳的480元固定成本，相同成交往返节省360元；退出或重入改变时不能直接按旧成交笔数加回。',
        '- 净收益 = 方向 × (平仓对手报价 - 开仓对手报价) × 1,000 - 20 - 50 - 50。',
        '- 半跳以现金扣除，实际盘口价格仍保留整数tick，避免整数数组把半跳截断。',
        '- 例如盘口始终买100.0、卖100.1，任一方向往返报价亏100元，再扣120元，净亏220元。',
        '- 36项含成本的因子重新计算；政策收益、盈利概率标签与止盈止损重新计算。方向标签不含费用，但成本因子改变会影响新方向模型输入。',
        '- 继续持有与立即平仓的比较中，已支付的开仓费属于沉没成本；相同平仓成本抵消，不重复扣开仓费。', '',
        '## 3. 验证设计与计费边界', '',
        '原始数据为2026年6月15、16、17、18、22、23、24日SC2608五档快照，历史质量报告记录282,422条、65字段。'
        '重复接收时间0，异常一档盘口3条，特征无效160条，缺失市场时钟4条，超过5秒的间隔1,609处。'
        '这些是v06保存的质量检查统计，本轮复用其清洗与窗口断开机制，未重新读取原压缩包作全量原始审计。', '',
        '15/16日训练→17日验证；15/16/17日训练→18日验证；前两折选择模型、门槛和退出后，15～18日重训→22/23/24日评价。'
        '所有训练标签的实际结束时刻早于下一折，额外保留10秒隔离。标准化、因子筛选、组合拟合和历史99分位门槛只使用过去。', '',
        '新模型统一比较180,512个具备完整历史和合格当前报价的时点。300秒模型需要更长预热，覆盖更少，单独记录行数。'
        '普通树1秒训练锚点，采样消融和历史树8秒锚点，神经网络8秒锚点；每个历史窗口内部不降采样。'
        'v14本次训练锚点与v15统一为8秒，属于改进后的配对设计，不复用原2秒采样结果。', '',
        '执行采用单手单仓、100ms延迟、2秒入场超时、价差不超过3跳、平仓后冷却2秒、每日最多30次开仓、日亏2,000元停开。'
        '停开不是保证最多亏2,000元，当前持仓仍可能越过该数值。'
        '默认保护为净盈200元止盈、净亏1,000元止损；固定期限对照不启用单笔价格保护。', '',
        '本轮固定训练预算：基础CatBoost 300轮/深度4/学习率0.04；LightGBM 220轮/深度4；'
        'XGBoost 180轮/深度3；ExtraTrees 120棵/深度10。原始与全因子历史树为100轮浅提升树或120棵深度8 ExtraTrees。'
        '神经网络32维共享投影与隐层，最多10轮，训练内部最后20%时间段选轮次后重训。'
        '这些是统一的新成本有限预算，不是原v30的500～1000轮参数原样复刻。持仓价值对照按原700轮重训。', '',
        '## 4. 各轮思路、原理与本次改进', '']
    for version,name,principle,change in CATALOG:
        row = selected[selected.版本.eq(f'v{version:02d}')].iloc[0]
        lines += [f'### v{version:02d} {name}', '', f'历史结论（保留当时费用及样本口径）：{HISTORICAL[version]}', '',
            f'思路与原理：{principle}', '', f'本次改进：{change}', '',
            f"本次前两折选定：`{row.模型}`，目标`{row.目标}`，{int(row.退出秒数)}秒、`{row.退出方式}`、`{row.入场条件}`。"
            f'前两折{int(row.前两折成交)}笔、{row.前两折净收益:+,.0f}元；后三日{int(row.后三日成交)}笔、'
            f'{row.后三日净收益:+,.0f}元，盯市回撤{row.盯市回撤:,.0f}元。', '']
    lines += ['## 5. 逐版结果总表', '',
        '同一个方案可能被多个版本引用，用于说明实验演化；不能按行数计算独立成功次数。'
        '所有“选定”都依据17/18日，不按后三日最高收益选赢家。', '',
        table(selected, ['版本','模型','退出秒数','前两折净收益','后三日成交','后三日净收益','盯市回撤']), '',
        '策略v1的初始版和费用修正版另外保留在旧预测回放表；两者各2次统一政策回放。'
        'v10机会诊断、v17画像、v18改进诊断对应新标签经济性、训练内规则复查和历史前推融合；'
        '七日行情图册因原始行情未变而保留，不作为新成本收益证据。', '',
        '![去重后的早期选定方案](../../04_实验结果/v31_全实验新成本复查/selected_results.png)', '',
        '## 6. 原方案精确复演与持仓价值', '',
        'v29原54方案保持原入场过滤、方向模型、退出参数，重新执行早期基准与后三日基准/压力，合计270次。'
        '与原v29账面逐项核对一致，和统一模型对照表属于不同目的的实验。', '',
        table(raw_control[raw_control.model.eq('d5_lr030_n700') & raw_control.variant.eq('direction') & raw_control.policy.eq('fixed60')],
              ['model','policy','stress','trades','net_cny','mtm_drawdown']), '',
        table(reference_trades, ['trade_date','direction','gross_cny','fee_cny','slippage_cny','net_cny','holding_seconds']), '',
        '原盈利对照的5笔全部做空，仅覆盖22日与24日。即使复演一致，也不足以推断其他行情下稳定盈利。', '',
        '持仓价值模型三折从头拟合，数据和特征排名来自已具有相同新成本的历史训练产物；单独比较固定原开仓与完整重入。', '',
        table(hold[hold.stress.eq('base')], ['source','trades','net_cny','model_exits','exit_effect','reentry_effect']), '',
        '## 7. 机会、风险与解释', '',
        '![新成本标签经济性](../../04_实验结果/v31_全实验新成本复查/label_economics.png)', '',
        '长窗口逐点盈利率更高，是等待价格运动的时间更长，不代表独立机会更多。MFE、未来盈利标签与最高分片段只用于训练或事后诊断。'
        '长持仓同时增加回撤、占用时间和方向失效风险，必须看真实顺序成交。', '',
        '概率分类、收益回归和实际策略分别评分。回归应与训练期常数基线比较；盈利AP应与当前标签基率比较。'
        '零成交的净收益为零，不属于主动盈利。单笔或少数相互重叠盈利不足以证明稳定性。', '',
        '本轮存在多次实验选择和旧日期反复研究，不能将最高收益组合直接当作最终可部署策略。'
        '后续应冻结少量候选，在未参与研发的新日期检验；没有新数据时保留负结果和不确定性。', '',
        '## 8. 核验与文件', '', table(pd.DataFrame([dict(检查=k,结果=str(v)) for k,v in audit.items()])), '',
        '早期选定策略及三种压力场景、全部因子离场基准方案进行了独立事件复演；其他比较检查现金账本，详见核验表。'
        '原冻结清单文件校验通过；本轮所有输出均在v31新目录。', '',
        '独立审计发现因子离场的浮点比较会漏掉“恰好回撤1跳”。已改成现金金额比较并加入多空回归测试，'
        '全部24次受影响回放重新执行，其中8行成交数或收益变化。仅用前两折重新核对后，选定策略及其哈希保持不变。'
        '修正前代码和结果保留在corrections/factor_pullback；此项是明确登记的冻结后实现修正，未据后三日重新调参。', '',
        '- [全部实验思路、评分与结果Excel](../../04_实验结果/v31_全实验新成本复查/全部实验思路_改进_新成本结果.xlsx)',
        '- [逐版早期选定结果CSV](../../04_实验结果/v31_全实验新成本复查/逐版早期选定结果.csv)',
        '- [新模型全部评分](../../04_实验结果/v31_全实验新成本复查/prediction_scores.csv)',
        '- [全部后三日回测](../../04_实验结果/v31_全实验新成本复查/strategy_final.csv)',
        '- [旧预测完整清单](../../04_实验结果/v31_全实验新成本复查/archive_inventory.csv)',
        '- [因子离场修正前后对照](../../04_实验结果/v31_全实验新成本复查/corrections/factor_pullback/changes.csv)',
        '- [代码入口](../../05_代码/运行根目录/research_v31/README.md)', '']
    report_path = DOC/'全部实验总结与新条件改进复查报告.md'
    write(report_path, '\n'.join(lines))
    write(OUT/'README.md', '# v31 全实验新成本复查\n\n'
          f'日期2026-09-21；{len(cp)}个新模型配置折、持仓价值3折重训；旧预测{len(archives)}次统一回放；'
          '原v29的270次精确复演。\n\n'
          '[完整报告](../../02_研究文档/v31/全部实验总结与新条件改进复查报告.md) · '
          '[逐版结果](逐版早期选定结果.csv) · [完整Excel](全部实验思路_改进_新成本结果.xlsx)\n\n'
          '按版本覆盖核心实验方向；旧全部参数网格未逐个重训。研究日期重复使用，不是独立新测试。\n')
    summary = dict(model_packages=len(cp), holding_refits=3, archived_prediction_files=len(inventory),
        archive_replays=len(archives), new_strategy_replays=len(pd.read_csv(OUT/'strategy_early.csv'))+len(results),
        rules_replays=len(pd.read_csv(OUT/'rule_results_early.csv'))+len(rule_result),
        distinct_selected_recipes=len(unique), positive_selected=positive_n, negative_selected=negative, zero_selected=zero,
        old_control_trades=int(primary.trades), old_control_net=float(primary.net_cny),
        report=str(report_path.relative_to(WORKSPACE)), workbook=str(workbook.relative_to(WORKSPACE)),
        all_historical_configurations_retrained=False, all_version_core_ideas_covered=True, independent_unseen=False)
    dump(OUT/'delivery_summary.json', summary)
    print(summary, flush=True)


if __name__ == '__main__':
    main()
