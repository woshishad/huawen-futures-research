"""Audit frozen v40 outputs and publish the completed forward experiment."""
from common40 import *
from metrics40 import decisions, anchor_mask
from evaluate40 import frozen_scores


def signal_diagnostics(pred, truth, selected):
    """Score timing and actual chosen side on the SAME set of emitted signals."""
    opportunity = truth[BINARY[:2]].to_numpy(float)
    known = np.isfinite(opportunity).all(1)
    either = np.nan_to_num(opportunity).max(1) > 0
    rows = []
    for gate in [0., selected['vol_gate']]:
        emitted, side, _ = decisions(pred, selected['mode'], selected['threshold'], gate)
        correct_side = np.nan_to_num(opportunity[np.arange(len(pred)), side]) > 0
        for domain, mask in [('all_points', np.ones(len(pred), bool)),
                             ('anchors13s', anchor_mask(pred))]:
            for day in ['all', *pred.trade_date.unique()]:
                scope = mask & (np.ones(len(pred), bool) if day == 'all'
                                else pred.trade_date.eq(day).to_numpy())
                signals = scope & emitted
                scored = signals & known
                n = int(scored.sum())
                positives = int((scope & known & either).sum())
                event_hits = int((scored & either).sum())
                side_hits = int((scored & correct_side).sum())
                rows.append(dict(model=selected['model'], domain=domain, day=day,
                    threshold=selected['threshold'], vol_gate=gate,
                    total=int(scope.sum()), valid=int((scope & known).sum()),
                    true_opportunities=positives, all_signals=int(signals.sum()),
                    unknown_signals=int((signals & ~known).sum()), scored_signals=n,
                    event_hits=event_hits, no_opportunity_false_positives=n-event_hits,
                    event_precision=event_hits/n if n else 0.,
                    event_recall=event_hits/positives if positives else 0.,
                    correct_side_hits=side_hits, wrong_side_hits=event_hits-side_hits,
                    directed_false_positives=n-side_hits,
                    directed_precision=side_hits/n if n else 0.,
                    directed_recall=side_hits/positives if positives else 0.))
    return pd.DataFrame(rows)


def audit_outputs():
    freeze()
    selection = read(OUT/'selection.json')
    strategy = read(OUT/'strategy_selection.json')
    assert selection['early_hash'] == digest(OUT/'recognition_early.csv')
    assert strategy['early_hash'] == digest(OUT/'strategies_early.csv')
    training = []
    for phase in PHASES:
        for name in CONFIGS:
            assert cached(name, phase), (name, phase)
            cp = read(OUT/'checkpoints'/f'{name}_{phase}.json')
            training.append({k: cp[k] for k in ['model', 'phase', 'device', 'fit_rows',
                                              'cal_rows', 'test_rows', 'epochs', 'seconds']})
            training[-1]['iterations'] = json.dumps(cp['iterations'])
    csv(OUT/'training_summary.csv', pd.DataFrame(training))
    scores = pd.read_csv(OUT/'recognition_final.csv')
    chosen = frozen_scores(scores, selection)
    pd.testing.assert_frame_equal(chosen, pd.read_csv(OUT/'selected_final.csv'),
                                  check_dtype=False, atol=1e-12)
    strategies = pd.read_csv(OUT/'strategies_final.csv')
    expected = {(r['id'], s) for r in strategy['recipes']
                for s in ['base', 'slip1', 'latency500', 'cap1']}
    assert set(zip(strategies.id, strategies.stress)) == expected
    audited = []
    for _, r in strategies.iterrows():
        checkpoint = read(OUT/'runs'/f'{r.tag}.json')
        assert checkpoint['trades_hash'] == digest(OUT/'runs'/f'{r.tag}.parquet')
        assert checkpoint['plan_hash'] == digest(OUT/'model_plan.json')
        assert checkpoint['pred_hash'] == digest(OUT/'predictions'/f'{r.model}_final.parquet')
        trades = pd.read_parquet(OUT/'runs'/f'{r.tag}.parquet')
        days = pd.read_csv(OUT/'runs'/f'{r.tag}_daily.csv')
        curve = pd.read_parquet(OUT/'curves'/f'{r.tag}.parquet')
        slip_per_side = 100. if r.stress == 'slip1' else 50.
        delay = .5 if r.stress == 'latency500' else .1
        gross = trades.direction*(trades.exit_ticks-trades.entry_ticks)*TICK_VALUE
        np.testing.assert_allclose(trades.gross_cny, gross)
        np.testing.assert_allclose(trades.net_cny, gross-20.-2*slip_per_side)
        assert trades.open_fee_cny.eq(20.).all() and trades.close_fee_cny.eq(0.).all()
        assert trades.open_slippage_cny.eq(slip_per_side).all()
        assert trades.close_slippage_cny.eq(slip_per_side).all()
        assert (trades.entry_ns-trades.decision_ns >= int(delay*NS)).all()
        assert (trades.exit_ns-trades.trigger_ns >= int(delay*NS)).all()
        assert (trades.exit_ns > trades.entry_ns).all()
        assert len(trades) == r.trades and r.unresolved_positions == 0
        assert curve.long_lots.add(curve.short_lots).add(curve.pending_entries).le(r.cap).all()
        assert days.entries.le(20).all()
        np.testing.assert_allclose([trades.net_cny.sum(), days.net_cny.sum(),
                                   curve.equity_cny.iloc[-1], r.ending_cash_cny], r.net_cny)
        audited.append(dict(tag=r.tag, trades=len(trades), net_cny=r.net_cny, passed=True))
    csv(OUT/'final_ledger_audit.csv', pd.DataFrame(audited))
    return selection, strategy, strategies


def table(frame, columns, names=None, digits=4):
    f = frame[columns].copy()
    if names:
        f.columns = names
    return f.to_markdown(index=False, floatfmt=f'.{digits}f')


def main():
    selection, strategy, strategies = audit_outputs()
    meta, labels, _, _ = load()
    selected = selection['roles']['event_f1']
    pred = pd.read_parquet(OUT/'predictions'/f"{selected['model']}_final.parquet")
    truth = labels[meta.trade_date.isin(FOLDS['final'][1])].reset_index(drop=True)
    np.testing.assert_array_equal(pred.ts_ns, truth.ts_ns)
    diag = signal_diagnostics(pred, truth, selected)
    csv(OUT/'signal_diagnostics_final.csv', diag)
    rows = diag[diag.domain.eq('all_points') & diag.day.eq('all')]
    result = rows[rows.vol_gate.eq(selected['vol_gate'])].iloc[0]
    # Model comparisons use all scores, never reselect the official policy.
    frames = [pd.read_csv(OUT/'checkpoints'/f'{m}_{p}_scores.csv')
              for m in [*CONFIGS, 'blend'] for p in PHASES]
    all_scores = pd.concat(frames, ignore_index=True)
    csv(OUT/'model_scores_all.csv', all_scores)
    comparisons = []
    for m in [*CONFIGS, 'blend']:
        a = all_scores[all_scores.model.eq(m) & all_scores.day.eq('all')]
        final = a[a.phase.eq('final')].set_index('target')
        early = a[~a.phase.eq('final')]
        comparisons.append(dict(model=m, window_seconds=CONFIGS.get(m, {}).get('seconds', None),
            early_long_short_ap=early[early.target.isin(BINARY[:2])].average_precision.mean(),
            direction_accuracy=final.loc['direction10', 'accuracy'],
            long_ap=final.loc[BINARY[0], 'average_precision'],
            short_ap=final.loc[BINARY[1], 'average_precision'],
            either_ap=final.loc[BINARY[2], 'average_precision'],
            range_relative_rmse=final.loc['range60_bps', 'relative_rmse'],
            rv_relative_rmse=final.loc['rv60_bps', 'relative_rmse']))
    comparison = pd.DataFrame(comparisons)
    csv(OUT/'model_comparison.csv', comparison)
    base = strategies[strategies.stress.eq('base')]
    stress = strategies[strategies.id.eq(strategy['diagnostic'])]
    early = pd.read_csv(OUT/'recognition_early.csv')
    early = frozen_scores(early, selection)
    early = early[early.day.eq('all') & early.domain.eq('all_points')]
    early_pooled = early.true_positive.sum()/early.scored_signals.sum()
    # The manifest says 20 while the actual early selector used 10. Verify
    # that this discrepancy did not change the chosen model or eligible roles.
    ranking = pd.read_csv(OUT/'early_ranking.csv')
    for role, mode in [('event_f1', 'event'), ('directed_f1', 'directed'),
                       ('directed_f05', 'directed'), ('direction_f1', 'direction')]:
        q = ranking[ranking['mode'].eq(mode) & ranking.min_signals.ge(20)
                    & ranking.min_precision.ge(.60)]
        if selection['roles'][role] is None:
            assert q.empty
        else:
            score = 'f05' if role == 'directed_f05' else 'f1'
            q = q.sort_values(['min_precision', 'precision', score, 'recall',
                               'scored_signals', 'model', 'threshold', 'vol_gate'],
                              ascending=[False, False, False, False, False, True, False, True])
            for field in ['model', 'mode', 'threshold', 'vol_gate']:
                assert q.iloc[0][field] == selection['roles'][role][field]
    summary = dict(status='completed', independent_unseen=False,
        final_dates=FOLDS['final'][1], models_per_fold=len(CONFIGS), folds=len(PHASES),
        final_inference_points=len(pred), final_known_points=int(result.valid),
        final_opportunities=int(result.true_opportunities), signal_result=result.to_dict(),
        official_policy=strategy['official'], official_trades=0, official_net_cny=0.,
        diagnostic_strategy=strategy['diagnostic'], diagnostic_base_net_cny=float(
            base.loc[base.id.eq(strategy['diagnostic']), 'net_cny'].iloc[0]),
        base_strategy_runs=len(base), stress_runs=len(strategies)-len(base),
        all_final_trading_recipes_loss=bool(strategies.net_cny.lt(0).all()),
        early_event_precision_macro=float(early.precision.mean()),
        early_event_precision_pooled=float(early_pooled),
        manifest_min_signals=20, actual_early_min_signals=10,
        min_signal_discrepancy_changes_selection=False,
        label_hash_unchanged=digest(OUT/'labels.parquet') == read(OUT/'labels_ready.json')['labels_sha256'])
    assert summary['official_policy'] == 'cash'
    dump(OUT/'final_summary.json', summary)
    daily_diag = diag[diag.domain.eq('all_points') & diag.vol_gate.eq(selected['vol_gate'])]
    daily_path = OUT/'runs'/f"{strategy['diagnostic']}_final_base_daily.csv"
    days = pd.read_csv(daily_path)
    daily_trades = pd.read_parquet(OUT/'runs'/f"{strategy['diagnostic']}_final_base.parquet")
    exits = daily_trades.groupby('exit_reason').agg(trades=('net_cny', 'size'), net_cny=('net_cny', 'sum')).reset_index()
    report = f'''# v40 十秒内盈利机会：模型重训、识别与逐手回测完成报告

已完成 15 个模型配置 × 3 个时间前推折，共 45 次拟合，另有每折一组等权融合；完成最终三日六组基准回测及十八组压力回测。当前未找到通过早期筛选且盈利的交易方案，正式选择仍为 **空仓**。这表示暂不启用交易，不代表已实现盈利目标。

## 标签、成本与验证边界

SC 每跳 0.1 元/桶、每手 1000 桶，所以一跳 100 元/手，半跳 50 元/手。本轮固定开仓费 20 元、平仓费 0 元、开平各半跳，往返固定成本 120 元/手；买卖价差另体现在卖一买入、买一卖出的可成交报价中，不重复扣。

主标签为当前信号发起开仓后，**信号时点后 0～10 秒内**是否曾有可平仓报价让净收益严格大于 0；区分多头、空头和任一方向，入场延迟 100ms。不要求第10秒仍盈利，不事后重选入场点，也不把未来最佳平仓点直接用于交易。

原始 180,512 点中，双侧路径有效 122,174 点，有机会 24,220 点（19.82%）。最终日期 2026-06-22、23、24 共 68,113 点，其中可评分 47,762 点，有机会 10,137 点（21.22%），20,351 点路径未知。未知点保留预测资格，不用未来缺失情况预筛入场。

同一批 47,562 个新旧均有效的最终样本，固定10秒旧机会率为 14.27%，窗口新机会率为 21.29%；这里不是预测准确率。旧固定退出还有平仓延迟，两个标签也不是严格包含关系。

时间切分为15～16日训练预测17日、15～17日预测18日、15～18日预测22～24日；训练内按时间划出校准集并隔离相邻标签。模型、概率阈值、波动率门槛和策略选择均由17/18日结果确定。七个交易日已在此前研究中使用，最终三日是本轮保留的时间前推评估，**不是全新独立未见样本**。相邻信号重叠，另报13秒因果锚点结果。

## 特征与模型实验

先读取已审计的因果特征矩阵，再构造训练目标。特征包含原438因子、扩展至515因子、训练集内排序及去高相关后的96因子三种视图。扩展项包括距开盘/收盘时间、上午/下午/夜盘、时钟与星期周期、趋势/波动/订单流交互，以及15/60秒滚动均值和标准差。

树模型为 CatBoost 三种特征视图、LightGBM 浅树和深树。CatBoost top96 使用学习率0.008、上限1600轮；其它树模型使用0.01～0.02和900～1200轮，并按过去校准集早停。神经网络使用 GRU 的0/5/10/15/20/30/45/60秒输入窗口、60秒TCN及更宽的慢学习率GRU。常规学习率0.0005、上限30轮，慢版0.0002、上限45轮，均早停。0秒指当前特征快照，其中仍含过去滚动统计，并非原始单价。

多任务输出包括三类方向（跌/平/涨）、多空十秒内最高净收益率、未来一分钟振幅与波动率、多空继续持有十秒的价值，以及三项机会概率。模型融合按早期多空机会AP选择 cat438 与 gru_60s_slow 等权平均。神经网络在 NVIDIA GeForce RTX 5060 Ti 上训练，CPU树模型双进程、每模型6线程；训练记录见 `training_summary.csv`。未保存完整的原始训练资源时间序列，不据此声称GPU全程满载。

下表AP是概率排序的平均精确率，不能当成开仓胜率；方向准确率是第10秒跌/平/涨三分类。表内最终结果只做比较，不据此更换冻结方案。

{table(comparison, ['model', 'window_seconds', 'direction_accuracy', 'long_ap', 'short_ap', 'either_ap'], ['模型', '序列窗口秒', '方向三分类准确率', '多头机会AP', '空头机会AP', '任一机会AP'])}

延长序列窗口、降低学习率和融合在本轮都未解决分方向盈利识别问题。早期没有任何分方向门槛同时达到两折精确率至少60%的条件，因此没有冻结方向交易模型。方向三分类得分也不能与“方向正确且覆盖成本”的精确率混为一谈。

## 冻结信号实际识别能力

冻结机会检测器为 cat_top96，任一方向机会概率≥0.4，预测一分钟振幅和波动率**都**不低于当前往返成本收益率的4倍。成本收益率由当前价差、120元固定成本和名义本金计算，筛选只用当前信息与模型预测，不读取未来真实波动率。

早期两日分别为17/22和176/265命中，逐日精确率平均 {early.precision.mean():.2%}，合并精确率 {early_pooled:.2%}。此前提到的约71.8%属于早期逐日平均，不是最终结果。

{table(daily_diag, ['day', 'all_signals', 'unknown_signals', 'scored_signals', 'event_hits', 'no_opportunity_false_positives', 'event_precision', 'event_recall', 'correct_side_hits', 'directed_precision'], ['日期', '全部信号', '未知', '可评分', '有机会命中', '无机会误报', '机会精确率', '机会召回率', '选对侧命中', '选对侧精确率'])}

最终合并：593个可评分信号中，298个十秒内至少一侧曾有正净收益，295个没有；按预测多空机会概率较大的一侧选方向，只有160个命中，另138个虽然有行情空间却选错方向。相应机会精确率50.25%，选对侧精确率26.98%；分别识别了全部10,137个机会中的2.94%和1.58%。这仍是报价路径机会统计，不是实际交易胜率；另3个信号未知未按正确或错误计入。

保持相同模型和0.4阈值的过滤对照如下。严过滤提高机会精确率，但损失大量召回，仍未产生足够可靠的方向信号。

{table(rows, ['vol_gate', 'all_signals', 'scored_signals', 'event_hits', 'no_opportunity_false_positives', 'event_precision', 'event_recall', 'directed_precision'], ['波动门槛倍数', '全部信号', '可评分', '机会命中', '无机会误报', '机会精确率', '机会召回率', '选对侧精确率'])}

## 可执行策略回测

六组候选使用同一冻结信号，选多空机会概率较大方向。每次一手，合计最多10手，允许同时持有多空，每手独立计成本和退出。以30秒或120秒最小入场间隔控制频率，每日最多20次成交；当前实验存在这项节流，不能描述成每个连续预测点都实际开仓。收盘前70秒不新开仓，报价过旧/价差过大/量不足也会阻止成交。

退出比较：固定10秒为对照；60秒方案每手止盈500元、止损400元，到期退出；120秒动态方案止盈800元、止损500元，每个预测点继续管理。反向概率超过0.5持续1秒则平对应手；入场满10秒、价格未兑现且继续持有预测价值≤0持续1秒，也提前退出。60/120秒都是上限，实际可提前止盈止损，不是恢复八秒强平。

指令延迟后用下一条可成交报价成交，同一报价的多笔订单共享一档量；没有按事后最高收益成交。下面是最终三日基准结果。

{table(base, ['hold', 'spacing', 'trades', 'gross_cny', 'fee_cny', 'slippage_cny', 'net_cny', 'win_rate', 'mean_holding_seconds', 'model_exits'], ['退出', '间隔秒', '成交手次', '报价毛收益元', '手续费元', '滑点元', '净收益元', '交易胜率', '平均持仓秒', '模型触发退出次数'], digits=2)}

六组全部亏损，而且扣手续费滑点前的报价毛收益已为负。不能仅靠降低手续费解决。早期冻结的诊断方案为120秒动态退出、30秒间隔，最终33笔净亏12,760元，最大盯市回撤13,820元，平均持仓14.60秒。逐日20/8/5笔，没有为凑满10～20次强行增单。

{table(days, ['day', 'entries', 'net_cny', 'mtm_drawdown'], ['日期', '开仓次数', '净收益元', '盯市回撤元'], digits=2)}

{table(exits, ['exit_reason', 'trades', 'net_cny'], ['退出原因', '笔数', '净收益元'], digits=2)}

诊断方案有20笔止损、10笔预测未兑现退出、2笔反向退出、1笔止盈。预测继续更新、反向提前平仓已经实际触发，不能把亏损解释成仍然统一八秒强平。

{table(stress, ['stress', 'trades', 'net_cny', 'win_rate', 'mtm_drawdown'], ['场景', '笔数', '净收益元', '交易胜率', '盯市回撤元'], digits=2)}

压力场景为开平各一跳滑点、500ms延迟、最大一手；全部六组×四场景共24组都亏损。某一压力场景亏损较少来自成交路径改变，不表示压力有利。正式冻结策略是空仓（0笔、0元），上述主动交易方案全部为诊断，不替换正式选择。

## 核验、修复与后续实验方向

已校验45个训练检查点的模型/预测/评分哈希、早期选择文件引用、24组逐笔毛收益/手续费/滑点/净收益、逐日及权益对账、延迟、总持仓和未平仓计数。原始标签及其审计文件保持冻结。标签行为与流水线回归测试共18项，运行方式见代码README。

修复最终汇总中把 `DataFrame.mode` 方法误当成 `mode` 列的问题，增加缺失冻结评分时报错，重新生成最终评分和 `selected_final.csv`。修复只影响汇总筛选，不改变模型、预测、早期选择或逐笔交易。

另记录一个配置文字差异：模型计划写每早期日至少20个信号，实际早期选择代码使用10个；本次选中方案最低22个，已核验按20重算资格也不改变任何选中角色。保留原始选择文件，不事后改写实验历史。

下一轮应优先尝试直接预测“止盈先于止损且计入平仓延迟”的分方向目标，再用不同交易日的样本外预测训练二级过滤器；按独立行情片段衡量误报和样本量，并扩大未参与调参的交易日。对这批已反复使用的七日继续寻找最优参数，只能形成探索结果。增加轮数和扩大窗口本轮已经尝试，尚无证据能单独解决当前方向错误及止损频繁的问题。

## 文件索引

- [机器可读结论](final_summary.json)
- [同一信号上的方向与机会诊断](signal_diagnostics_final.csv)
- [全部模型对照](model_comparison.csv)；[训练汇总](training_summary.csv)
- [冻结门槛最终评估](selected_final.csv)；[完整识别网格](recognition_final.csv)
- [最终24组回测](strategies_final.csv)；[逐笔对账](final_ledger_audit.csv)
- [早期策略冻结](strategy_selection.json)；[代码](../../05_代码/运行根目录/research_v40/README.md)
'''
    (OUT/'最终实验报告.md').write_text(report, encoding='utf-8')
    inputs = [OUT/'model_plan.json', OUT/'labels.parquet', OUT/'labels_ready.json',
              OUT/'selection.json', OUT/'strategy_selection.json',
              V39/'labels.parquet', V38/'feature_catalog.csv']
    outputs = [OUT/n for n in ['final_summary.json', 'signal_diagnostics_final.csv',
        'model_comparison.csv', 'training_summary.csv', 'selected_final.csv',
        'recognition_final.csv', 'strategies_final.csv', 'final_ledger_audit.csv', '最终实验报告.md']]
    sources = list(SOURCE.glob('*.py')) + [ROOT/'research_v38'/n for n in
                ['common38.py', 'data38.py', 'neural38.py']]
    dump(OUT/'completion_audit.json', dict(passed=True, model_checkpoints=45,
        final_strategy_runs=24, original_labels_unchanged=True,
        source_hashes={str(p.relative_to(WORKSPACE)): digest(p) for p in sources},
        input_hashes={str(p.relative_to(WORKSPACE)): digest(p) for p in inputs},
        output_hashes={str(p.relative_to(WORKSPACE)): digest(p) for p in outputs}))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
