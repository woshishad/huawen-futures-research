"""Report early-selected tuning results with same-row baseline comparisons."""
from common34 import *
from report33 import table
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter


def main():
    freeze(); audit = read(OUT / 'audit.json'); assert audit['passed']
    selection = read(OUT / 'model_selection.json'); strategy = read(OUT / 'selection.json')
    frames = []; precisions = []
    for model in selection['models']:
        folder = prior.OUT if CONFIG_BY_ID[model].get('baseline') else OUT
        frames.append(pd.read_csv(folder / 'checkpoints' / f'{model}_final_scores.csv'))
        precisions.append(pd.read_csv(folder / 'checkpoints' / f'{model}_final_precision.csv'))
    scores = pd.concat(frames, ignore_index=True); precision = pd.concat(precisions, ignore_index=True)
    csv(OUT / 'final_scores.csv', scores); csv(OUT / 'signal_precision.csv', precision)
    pooled = scores[scores.day.eq('all')]
    direction = pooled[pooled.target.eq('direction')].set_index('model')
    net = pooled[pooled.target.ne('direction')].groupby('model').agg(rmse_bps=('rmse_bps', 'mean'),
        baseline_rmse_bps=('baseline_rmse_bps', 'mean'), positive_predictions=('predicted_positive', 'sum'))
    comparison = direction[['accuracy', 'balanced_accuracy', 'logloss', 'n']].join(net)
    roles = pd.DataFrame(selection['roles'])
    for field in ['accuracy', 'balanced_accuracy', 'logloss', 'rmse_bps', 'positive_predictions']:
        roles[f'final_{field}'] = roles.model.map(comparison[field])
        roles[f'v33_{field}'] = roles.family.map(comparison[field])
    roles['accuracy_delta_pp'] = (roles.final_accuracy-roles.v33_accuracy)*100
    roles['rmse_delta_bps'] = roles.final_rmse_bps-roles.v33_rmse_bps
    csv(OUT / 'selected_model_comparison.csv', roles)
    for field in ['family', 'lr', 'rounds', 'max_epochs', 'seconds', 'baseline']:
        comparison[field] = [CONFIG_BY_ID[m].get(field, False if field == 'baseline' else None) for m in comparison.index]
    csv(OUT / 'model_comparison.csv', comparison.reset_index())
    baseline_final = pd.read_csv(prior.OUT / 'prediction_scores.csv')
    daily = []
    for r in roles[roles.role.eq('accuracy')].itertuples(index=False):
        for day in DATES[4:]:
            row = scores[scores.model.eq(r.model) & scores.target.eq('direction') & scores.day.eq(day)].iloc[0]
            old = baseline_final[baseline_final.model.eq(r.family) & baseline_final.target.eq('direction') & baseline_final.day.eq(day)].iloc[0]
            daily.append(dict(family=r.family, model=r.model, day=day, samples=int(row.n),
                accuracy=row.accuracy, baseline_accuracy=old.accuracy, delta_pp=(row.accuracy-old.accuracy)*100))
    daily = pd.DataFrame(daily); csv(OUT / 'paired_daily_direction.csv', daily)
    meta, labels, _, _ = load(); label_index = labels.set_index('ts_ns')
    blocks = []
    for r in roles[roles.role.eq('accuracy')].itertuples(index=False):
        new = pd.read_parquet(prediction_path(r.model, 'final'))
        old = pd.read_parquet(prediction_path(r.family, 'final'))
        np.testing.assert_array_equal(new.ts_ns, old.ts_ns)
        y = label_index.loc[new.ts_ns]; valid = y.direction_valid_8.to_numpy()
        pair = new.loc[valid, ['ts_ns', 'trade_date']].copy()
        pair['new_correct'] = new.loc[valid, OUTPUTS[:3]].to_numpy().argmax(1) == y.direction_8.to_numpy()[valid]
        pair['old_correct'] = old.loc[valid, OUTPUTS[:3]].to_numpy().argmax(1) == y.direction_8.to_numpy()[valid]
        pair['block'] = pair.ts_ns // 300_000_000_000
        g = pair.groupby(['trade_date', 'block'], as_index=False).agg(samples=('ts_ns', 'size'),
            new_correct=('new_correct', 'sum'), old_correct=('old_correct', 'sum'))
        g['delta_pp'] = (g.new_correct-g.old_correct)/g.samples*100
        g['family'] = r.family; g['model'] = r.model; blocks.append(g)
    blocks = pd.concat(blocks, ignore_index=True); csv(OUT / 'paired_five_minute_blocks.csv', blocks)
    early = pd.read_csv(OUT / 'early_scores.csv'); ranking = pd.read_csv(OUT / 'parameter_ranking.csv')
    result = pd.read_csv(OUT / 'strategies_final.csv'); early_strategy = pd.read_csv(OUT / 'strategies_early.csv')
    base = result[result.stress.eq('base')].set_index('id')
    selected = pd.DataFrame(strategy['choices']).rename(columns={'net_cny': 'early_net_cny', 'trades': 'early_trades'})
    for field in ['trades', 'net_cny', 'mtm_drawdown', 'win_rate']:
        selected[f'final_{field}'] = selected.id.map(base[field])
    selected['family'] = selected.model.map(lambda m: CONFIG_BY_ID[m]['family'])
    csv(OUT / 'selected_strategy_results.csv', selected)
    modes = base.groupby('mode', as_index=False).agg(configurations=('model', 'size'),
        positive=('net_cny', lambda v: int(v.gt(0).sum())), negative=('net_cny', lambda v: int(v.lt(0).sum())),
        zero=('net_cny', lambda v: int(v.eq(0).sum())), best_net_cny=('net_cny', 'max'))
    csv(OUT / 'strategy_modes.csv', modes)
    curves = []
    for p in (OUT / 'models').glob('*.joblib'):
        if '_e40_' not in p.name: continue
        b = joblib.load(p); c = b['config']; phase = p.stem[len(c['id'])+1:]
        for row in b['early_history']:
            curves.append(dict(model=c['id'], family=c['family'], phase=phase, learning_rate=c['lr'],
                               selected_epoch=b['epochs'], **row))
    curves = pd.DataFrame(curves); csv(OUT / 'neural_learning_curves.csv', curves)
    resources = pd.read_csv(OUT / 'training_resources.csv')
    epochs = resources[resources.kind.isin(['gru', 'lstm', 'tcn'])][[
        'model', 'phase', 'family', 'lr', 'epochs', 'searched_epochs', 'seconds']]
    csv(OUT / 'neural_selected_epochs.csv', epochs)
    stress = result[result.id.eq(strategy['global_choice']['id'])]
    trades = pd.read_csv(OUT / 'trades' / f"{strategy['global_choice']['id']}_final_base.csv")
    fixed = []
    for name in ['base', 'extra_half_tick', 'extra_fee20']:
        _, cost = scenarios(name)
        fixed.append(dict(stress=name, trades=len(trades),
            fixed_trade_net=float(trades.gross_cny.sum()-len(trades)*(cost.fee+cost.slippage)),
            full_replay_net=float(stress.loc[stress.stress.eq(name), 'net_cny'].iloc[0])))
    fixed = pd.DataFrame(fixed); csv(OUT / 'fixed_trade_cost_sensitivity.csv', fixed)
    probes = pd.read_csv(OUT / 'history_dependence.csv')
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    palette = ['#197565', '#d66b35', '#426da9', '#ad4678', '#6d8130', '#7a65a5', '#555555']
    for ax, kind, title in zip(axes, ['cat', 'lgb'], ['CatBoost', 'LightGBM']):
        for color, path in zip(palette, [p for p in TREE_PATHS if p['kind'] == kind]):
            g = ranking[ranking.model.isin([tree_config(path, n)['id'] for n in counts(path)])].sort_values('rounds')
            ax.plot(g.rounds, g.accuracy*100, 'o-', ms=3, color=color,
                    label=f"depth {path['depth']}, lr {path['lr']:g}")
        family = 'cat438_current' if kind == 'cat' else 'lgb438_current'
        ax.axhline(ranking.set_index('model').loc[family, 'accuracy']*100,
                   linestyle='--', color='#888888', label='v33 baseline')
        ax.set_title(title); ax.set_xlabel('Trees'); ax.set_ylabel('Mean early-fold accuracy (%)')
        ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.suptitle('Selection dates only: June 17 and 18; eight-second target')
    fig.tight_layout(); fig.savefig(OUT / 'tuning_curves.png', dpi=160); plt.close(fig)
    accuracy_roles = roles[roles.role.eq('accuracy')].copy()
    short_names = {c['id']: c['id'].replace('438_', ' ').replace('current', 'current') for c in BASELINES}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(accuracy_roles)); width = .38
    axes[0].bar(x-width/2, accuracy_roles.v33_accuracy*100, width, color='#929a9e', label='v33')
    axes[0].bar(x+width/2, accuracy_roles.final_accuracy*100, width, color='#197565', label='Early-selected v34')
    axes[0].set_ylim(34, max(accuracy_roles.final_accuracy.max(), accuracy_roles.v33_accuracy.max())*100+1)
    axes[0].set_ylabel('Final direction accuracy (%)'); axes[0].legend(fontsize=8)
    economic = roles[roles.role.eq('net_rmse')].set_index('family').loc[accuracy_roles.family]
    axes[1].bar(x-width/2, economic.v33_rmse_bps, width, color='#929a9e', label='v33')
    axes[1].bar(x+width/2, economic.final_rmse_bps, width, color='#426da9', label='Early-selected net model')
    axes[1].set_ylim(min(economic.final_rmse_bps.min(), economic.v33_rmse_bps.min())-.025,
                     max(economic.final_rmse_bps.max(), economic.v33_rmse_bps.max())+.025)
    axes[1].set_ylabel('Mean long/short RMSE (bps)'); axes[1].legend(fontsize=8)
    for ax in axes:
        ax.set_xticks(x, [short_names[v] for v in accuracy_roles.family], rotation=45, ha='right', fontsize=8)
        ax.grid(axis='y', alpha=.2)
    fig.suptitle('Same rows and labels: June 22-24; selections frozen on June 17-18')
    fig.tight_layout(); fig.savefig(OUT / 'paired_final_results.png', dpi=160); plt.close(fig)
    sheets = {'选定模型与原版配对': roles, '全部最终模型评分': comparison.reset_index(),
        '早期参数排名': ranking, '全部早期预测评分': early, '全部最终预测评分': scores,
        '逐日方向配对': daily, '五分钟块配对': blocks, '信号方向与盈利命中': precision,
        '网络选定轮数': epochs, '网络逐轮验证曲线': curves,
        '早期选定策略': selected, '全部早期回测': early_strategy,
        '全部最终与压力回测': result, '最终逐日回测': pd.read_csv(OUT / 'daily_final.csv'),
        '策略模式汇总': modes, '全局诊断候选压力': stress, '候选逐笔成交': trades,
        '固定成交成本影响': fixed, '历史依赖探针': probes, '训练资源': resources,
        '模型预测复现': pd.read_csv(OUT / 'model_reproduction.csv'),
        '原版前缀复现': pd.read_csv(OUT / 'baseline_prefix_reproduction.csv'),
        '独立核验': pd.DataFrame([dict(check=k, result=str(v)) for k, v in audit.items()]),
        '冻结方案': pd.DataFrame([dict(item=k, content=json.dumps(v, ensure_ascii=False)) for k, v in read(OUT / 'plan.json').items() if k not in ['code', 'reused_code']])}
    workbook = OUT / '低学习率增轮_方向净收益与回测.xlsx'
    with pd.ExcelWriter(workbook, engine='openpyxl') as writer:
        for name, frame in sheets.items():
            frame = frame.copy()
            for col in frame:
                if pd.api.types.is_integer_dtype(frame[col]) and (frame[col].abs() > 10**15).any():
                    frame[col] = frame[col].astype(str)
                elif frame[col].dtype == object:
                    frame[col] = frame[col].map(lambda v: json.dumps(v) if isinstance(v, (dict, list)) else v)
            frame.to_excel(writer, sheet_name=name, index=False)
            ws = writer.sheets[name]; ws.freeze_panes = 'A2'; ws.auto_filter.ref = ws.dimensions
            for cell in ws[1]:
                cell.font = Font(bold=True, color='FFFFFF'); cell.fill = PatternFill('solid', fgColor='245E58')
                cell.alignment = Alignment(wrap_text=True)
            for j, col in enumerate(frame.columns, 1): ws.column_dimensions[get_column_letter(j)].width = min(45, max(16, len(str(col))+3))
            if name == '冻结方案':
                ws.column_dimensions['B'].width = 100
                for row in ws.iter_rows(min_row=2):
                    for cell in row: cell.alignment = Alignment(wrap_text=True, vertical='top')
                    ws.row_dimensions[row[0].row].height = 85
    global_result = base.loc[strategy['global_choice']['id']]
    cat_winner = accuracy_roles.set_index('family').loc['cat438_current']
    cat_long = comparison.loc['cat_d4_lr040_n3000']
    main_columns = ['family', 'model', 'early_accuracy', 'v33_accuracy', 'final_accuracy', 'accuracy_delta_pp', 'final_logloss']
    return_columns = ['family', 'model', 'early_rmse_bps', 'v33_rmse_bps', 'final_rmse_bps', 'rmse_delta_bps', 'final_positive_predictions']
    summary = dict(tree_paths=len(TREE_PATHS), tree_configurations=66, neural_configurations=len(NEURAL),
        early_new_packages=int(resources.phase.ne('final').sum()), final_new_packages=int(resources.phase.eq('final').sum()),
        reused_baseline_packages=24, final_model_configurations=len(selection['models']),
        early_replays=len(early_strategy), final_replays=len(result),
        formal_decision=strategy['decision'], gate_pass_candidates=int(pd.read_csv(OUT / 'early_ranking.csv').gate_pass.sum()),
        diagnostic_model=strategy['global_choice']['model'], diagnostic_trades=int(global_result.trades),
        diagnostic_net_cny=float(global_result.net_cny), accuracy_roles=accuracy_roles[main_columns].to_dict('records'),
        selected_profitable=int(selected.final_net_cny.gt(0).sum()),
        all_base_profitable=int(base.net_cny.gt(0).sum()),
        independent_unseen=False, workbook=str(workbook.relative_to(WORKSPACE)),
        report='02_研究文档/v34/低学习率增轮调参结果.md')
    dump(OUT / 'summary.json', summary)
    lines = ['# v34 低学习率与增加轮数实验结果', '', '日期：2026-09-21；标的：SC2608。', '',
        '## 完成范围', '',
        f"11条树路径、66种树轮数配置，18种网络学习率/预算配置；前两折新训练{summary['early_new_packages']}个模型包，"
        f"选定后最终新训练{summary['final_new_packages']}个模型包，复用v33的24个基准模型包。树路径一个包保存完整前缀，不能把每个轮数都算成独立拟合。",
        f"最终评价{len(selection['models'])}个去重模型配置，早期{len(early_strategy)}次、最终及压力{len(result)}次策略回放。正式决定`{strategy['decision']}`，"
        f"早期交易门槛通过{summary['gate_pass_candidates']}个。全局提前选定诊断方案最终{int(global_result.trades)}笔，{global_result.net_cny:+,.0f}元。", '',
        f"CatBoost按前两日准确率选中`{cat_winner.model}`，后三日准确率从{cat_winner.v33_accuracy:.2%}变为{cat_winner.final_accuracy:.2%}，"
        f"差{cat_winner.accuracy_delta_pp:+.3f}个百分点。只将原学习率0.04增至3000轮的对照为{cat_long.accuracy:.2%}。"
        '这两项分别回答降低学习率配合调参、以及单独增加轮数的实际结果。', '',
        '## 固定条件与参数变化', '',
        '特征、标签和样本直接复用v33冻结产物：438因子、180,512个共同决策时点、完整0/30/60/120秒历史；所有方向结果在相同50,083个最终有效标签上比较。'
        '未来目标始终8秒。方向为中价变化达到正负1跳的三分类；多空净收益按100ms延迟后对手报价成交，固定8秒申请退出，扣120元，除以当前中价×1000的名义金额，以基点预测。', '',
        'CatBoost从300轮扩至3000轮，深度4配学习率0.04/0.02/0.01/0.005，并加深度5配0.03、深度6配0.02/0.01。'
        'LightGBM从220轮扩至3000轮，深度4配同样四档学习率。预注册检查点见参数排名。历史较好参数已在新数据口径重新拟合，未将旧模型的不同训练样本混入当前对照。', '',
        'GRU0/30/60/120、TCN60、LSTM60保持原网络结构和方向/收益联合损失，学习率0.0006/0.0003/0.0001；上限8轮提高到40轮、耐心2提高到8。'
        '较低学习率减小每步更新；增加轮数弥补更新幅度，但验证误差反弹仍提示过拟合。实际使用训练段内部验证选定轮数，不把最后40轮强行当最优。', '',
        '## 时间验证与选模', '',
        '15/16→17、15/16/17→18，分别按两日平均准确率、LogLoss、双侧收益RMSE选择每个家族的模型；原v33模型也可胜出。'
        '选定集合还包含预注册的原学习率3000树/40轮网络控制。冻结后才15–18重训评价22–24。网络早停仅使用训练段末尾20%，隔离120秒历史与实际标签完成时间。'
        '策略门槛随后在17/18冻结：至少10笔、两日均盈利、无未平仓；否则cash。方向、收益和交易各有不同选择目标，不能用最终日期替换此前选择。', '',
        '## 方向准确率选择的配对结果', '', table(accuracy_roles[main_columns]), '',
        'accuracy是三分类普通准确率；delta为百分点。表中模型由早期准确率选出，未用最终最高分重选。逐日和5分钟块配对记录见Excel，重叠快照不构成独立样本。', '',
        '## 净收益率选择的配对结果', '', table(roles[roles.role.eq('net_rmse')][return_columns]), '',
        '收益RMSE为多空两侧等权平均，单位基点，delta负数为改善。正预测数是两个方向的预测条数之和，不是独立交易次数。降低平均误差不必然改善少量正收益尾部。', '',
        '![早期树模型调参曲线](../../04_实验结果/v34_低学习率增轮调参/tuning_curves.png)', '',
        '![最终同样本配对](../../04_实验结果/v34_低学习率增轮调参/paired_final_results.png)', '',
        '## 实际网络轮数', '', table(epochs), '',
        'searched_epochs为内部验证实际尝试轮数，epochs为随后全训练折重新拟合轮数。原学习率提高上限后仍可能选回较早轮数，这说明增加上限并不保证改进。', '',
        '## 固定八秒策略回测', '',
        '方向概率>0.5/0.6，预测净收益>0/50/100元，以及联合条件；单手单仓、2秒冷却、每日最多30次开仓、净值触及日亏2000元停开新仓。单笔不另设止盈止损。', '',
        table(selected[['model', 'mode', 'early_trades', 'early_net_cny', 'gate_pass', 'final_trades', 'final_net_cny', 'final_mtm_drawdown']]), '',
        f"每模型提前选定的{len(selected)}个诊断策略中，最终盈利{int(selected.final_net_cny.gt(0).sum())}个、"
        f"亏损{int(selected.final_net_cny.lt(0).sum())}个、零收益{int(selected.final_net_cny.eq(0).sum())}个。"
        '相同预测或成交在不同参数配置中可能重复，不能作为独立盈利或失败样本。', '',
        table(modes), '',
        '全部基准回放中的正收益分支如下，仅作事后完整披露；这些分支没有因此替代早期冻结策略，少量且可能重叠的成交不构成稳定盈利证据。', '',
        table(base[base.net_cny.gt(0)][['model', 'mode', 'probability', 'net_threshold_cny', 'trades', 'net_cny']]), '',
        '全局提前选定诊断候选压力回放：', '', table(stress[['stress', 'trades', 'net_cny', 'mtm_drawdown']]), '',
        '固定同一批开平仓的成本影响如下。完整重放可能因日亏停开而改变成交集合，不能把费用提高后少亏解读为成本有利。', '', table(fixed), '',
        '## 历史输入与审计', '', table(probes), '',
        '截短历史只作输出敏感性诊断，不参与选模；截短会改变状态初始化，不能单独证明长历史经济增量。', '',
        table(pd.DataFrame([dict(check=k, result=str(v)) for k, v in audit.items()])), '',
        '本轮验证了全部新预测文件、原树前缀对照、相同训练/评价行和原基准回测。原始标签和窗口独立检查继承v33已通过审计，并重新校验对应数据哈希。'
        '七日数据此前反复用于研发，这些结果仍为历史研究评价，不是全新独立未见样本；最终模型数量和搜索范围增加也带来选择偏差。', '',
        '## 文件', '', '[冻结前实验方案](低学习率增轮调参方案.md) · '
        '[完整Excel](../../04_实验结果/v34_低学习率增轮调参/低学习率增轮_方向净收益与回测.xlsx) · '
        '[代码与运行顺序](../../05_代码/运行根目录/research_v34/README.md)']
    (DOC / '低学习率增轮调参结果.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    (OUT / 'README.md').write_text('# v34 低学习率与增加轮数\n\n'
        '[完整报告](../../02_研究文档/v34/低学习率增轮调参结果.md) · '
        '[完整Excel](低学习率增轮_方向净收益与回测.xlsx) · [家族选定模型配对](selected_model_comparison.csv)\n\n'
        f"66种树配置、18种网络配置；同v33样本和八秒目标。正式决定{strategy['decision']}。"
        '七日重复研发，非新独立测试。\n', encoding='utf-8')
    print('REPORT', summary, flush=True)


if __name__ == '__main__': main()
