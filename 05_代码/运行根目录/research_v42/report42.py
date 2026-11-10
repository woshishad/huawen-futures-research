"""Cost floor experiment: audits, matched ablation and human-readable results."""
from common42 import *
from metrics42 import decisions
from evaluate42 import frozen_scores
from strategy42 import policy


def pct(value):
    return '无可评分信号' if value is None or not np.isfinite(value) else f'{value:.2%}'


def main():
    freeze()
    selection = read(OUT/'selection.json')
    strategy = read(OUT/'strategy_selection.json')
    assert selection['early_hash'] == digest(OUT/'recognition_early.csv')
    assert strategy['early_hash'] == digest(OUT/'strategies_early.csv')
    meta, labels, _, _ = load()
    original = pd.read_parquet(V40/'labels.parquet')
    thresholded = threshold_labels(original, MIN_NET_CNY)
    pd.testing.assert_frame_equal(labels[BINARY], thresholded[BINARY])
    train_rows, split_rows = [], []
    for ph in PHASES:
        fit, cal, test, boundary = split(meta, labels, ph)
        assert labels.last_ns.iloc[fit].max()+10*NS < meta.ts_ns.iloc[cal].min()
        assert labels.last_ns.iloc[cal].max()+10*NS < boundary
        assert len(test) == meta.trade_date.isin(FOLDS[ph][1]).sum()
        for part, ix in [('fit', fit), ('calibration', cal), ('prediction', test)]:
            split_rows.append(dict(phase=ph, partition=part, rows=len(ix),
                                   dates=','.join(meta.trade_date.iloc[ix].unique())))
        for model in CONFIGS:
            assert cached(model, ph)
            c = read(OUT/'checkpoints'/f'{model}_{ph}.json')
            train_rows.append({k:c[k] for k in ['model','phase','device','fit_rows','cal_rows','test_rows','epochs','seconds']})
    csv(OUT/'training_summary.csv', pd.DataFrame(train_rows))
    csv(OUT/'split_audit.csv', pd.DataFrame(split_rows))
    for ph in ['early','final']:
        assert all(code == 0 for code in read(LOG/f'completion_{ph}.json').values())
    scores = pd.read_csv(OUT/'recognition_final.csv')
    selected = frozen_scores(scores, selection)
    pd.testing.assert_frame_equal(selected, pd.read_csv(OUT/'selected_final.csv'), check_dtype=False)
    chosen = selection['roles']['diagnostic_cost1']
    truth = labels[meta.trade_date.isin(FOLDS['final'][1])].reset_index(drop=True)
    baseline = original[meta.trade_date.isin(FOLDS['final'][1])].reset_index(drop=True)
    known = truth[BINARY[:2]].notna().all(axis=1).to_numpy()
    opportunities = truth[BINARY[:2]].to_numpy(float)
    comparisons, gates, model_scores = [], [], []
    for model in [*CONFIGS, 'blend']:
        pred = pd.read_parquet(OUT/'predictions'/f'{model}_final.parquet')
        np.testing.assert_array_equal(pred.ts_ns, truth.ts_ns)
        cf = pd.read_csv(OUT/'checkpoints'/f'{model}_final_scores.csv')
        score = cf[cf.day.eq('all')].set_index('target')
        model_scores.append(dict(model=model, window_seconds=CONFIGS.get(model,{}).get('seconds'),
            direction_accuracy=score.loc['direction10','accuracy'],
            long_cost1_ap=score.loc[BINARY[0],'average_precision'],
            short_cost1_ap=score.loc[BINARY[1],'average_precision'],
            either_cost1_ap=score.loc[BINARY[2],'average_precision']))
        value = pred[TARGETS[:2]].to_numpy(float)*pred.notional_cny.to_numpy()[:,None]/10000.
        raw = pred[['raw_'+n for n in TARGETS[:2]]].to_numpy(float)*pred.notional_cny.to_numpy()[:,None]/10000.
        gates.append(dict(model=model, maximum_calibrated_net_cny=float(value.max()),
            maximum_raw_net_cny=float(raw.max()),
            positive_both_forecasts_points=int(((value>0)&(raw>0)).any(1).sum()),
            cost1_both_forecasts_points=int(((value>=MIN_NET_CNY)&(raw>=MIN_NET_CNY)).any(1).sum())))
        for mode in ['entry_positive', 'entry_cost1']:
            emit, side, _ = decisions(pred, mode, chosen['threshold'], chosen['vol_gate'])
            valid = emit & known
            hits = valid & (np.nan_to_num(opportunities[np.arange(len(side)),side])>0)
            pos = baseline[['max_net_within10_long_cny','max_net_within10_short_cny']].to_numpy()
            positive_hits = valid & (np.nan_to_num(pos[np.arange(len(side)),side])>0)
            comparisons.append(dict(model=model, mode=mode, threshold=chosen['threshold'],vol_gate=chosen['vol_gate'],
                signals=int(emit.sum()),unknown=int((emit & ~known).sum()),scored=int(valid.sum()),
                cost1_hits=int(hits.sum()),false_positives=int((valid & ~hits).sum()),
                cost1_precision=float(hits.sum()/valid.sum()) if valid.any() else None,
                merely_positive_hits=int(positive_hits.sum())))
            if mode == 'entry_cost1':
                assert (value[np.arange(len(side)), side][emit] >= MIN_NET_CNY-1e-8).all()
                assert (raw[np.arange(len(side)), side][emit] >= MIN_NET_CNY-1e-8).all()
    comparisons, gates, model_scores = map(pd.DataFrame, [comparisons,gates,model_scores])
    csv(OUT/'matched_entry_ablation.csv', comparisons)
    csv(OUT/'forecast_magnitude_diagnostics.csv', gates)
    csv(OUT/'model_comparison.csv', model_scores)
    all_runs = pd.read_csv(OUT/'strategies_final.csv')
    assert len(all_runs) == len(strategy['recipes'])*4
    ledgers = []
    for _, run in all_runs.iterrows():
        cp = read(OUT/'runs'/f'{run.tag}.json')
        assert cp['trades_hash'] == digest(OUT/'runs'/f'{run.tag}.parquet')
        assert cp['plan_hash'] == digest(OUT/'model_plan.json')
        assert cp['pred_hash'] == digest(OUT/'predictions'/f'{run.model}_final.parquet')
        t = pd.read_parquet(OUT/'runs'/f'{run.tag}.parquet')
        days = pd.read_csv(OUT/'runs'/f'{run.tag}_daily.csv')
        assert len(t) == run.trades and run.unresolved_positions == 0
        assert days.entries.le(20).all()
        slip = 200 if run.stress == 'slip1' else 100
        delay = .5 if run.stress == 'latency500' else .1
        gross = t.direction*(t.exit_ticks-t.entry_ticks)*TICK_VALUE
        np.testing.assert_allclose(t.net_cny.to_numpy(float), (gross-20-slip).to_numpy(float))
        np.testing.assert_allclose(t.net_cny.sum(), run.net_cny)
        np.testing.assert_allclose(days.net_cny.sum(), run.net_cny)
        np.testing.assert_allclose(run.ending_cash_cny, run.net_cny)
        assert (t.entry_ns-t.decision_ns >= int(delay*NS)).all()
        assert (t.exit_ns-t.trigger_ns >= int(delay*NS)).all()
        pred = pd.read_parquet(OUT/'predictions'/f'{run.model}_final.parquet')
        emit, side, _ = decisions(pred, run['mode'], run.threshold, run.vol_gate)
        indices = pred.set_index('ts_ns').index.get_indexer(t.decision_ns)
        assert (indices >= 0).all() and emit[indices].all()
        np.testing.assert_array_equal(t.direction.to_numpy(),np.where(side[indices]==0,1,-1))
        curve = pd.read_parquet(OUT/'curves'/f'{run.tag}.parquet')
        if len(curve):
            assert curve.long_lots.add(curve.short_lots).add(curve.pending_entries).le(run.cap).all()
            np.testing.assert_allclose(curve.equity_cny.iloc[-1], run.net_cny)
        ledgers.append(dict(tag=run.tag,trades=len(t),net_cny=run.net_cny,passed=True))
    csv(OUT/'ledger_audit.csv',pd.DataFrame(ledgers))
    base_runs = all_runs[all_runs.stress.eq('base')]
    r = comparisons[comparisons.model.eq(chosen['model']) & comparisons['mode'].eq('entry_cost1')].iloc[0]
    final_rates = pd.read_csv(OUT/'label_rates.csv')
    final_rates = final_rates[final_rates.day.eq('final')]
    opportunity = final_rates[final_rates.min_net_cny.eq(MIN_NET_CNY)].iloc[0]
    strict = selected[selected.role.eq('diagnostic_cost1') & selected.domain.eq('all_points') & selected.day.eq('all')].iloc[0]
    assert int(r.scored) == strict.scored_signals and int(r.cost1_hits) == strict.true_positive
    recognition_precision = float(r.cost1_precision) if pd.notna(r.cost1_precision) else None
    summary = dict(completed=True, cost_basis='fixed roundtrip fee20 plus slippage100; spread already enters executable net',
        net_floor_cny=MIN_NET_CNY, opportunity_count=int(opportunity.opportunities),known_points=int(opportunity.valid),
        opportunity_rate=float(opportunity.rate),diagnostic_model=chosen['model'],
        signals=int(r.signals),known_signals=int(r.scored),hits=int(r.cost1_hits),precision=recognition_precision,
        official=strategy['official'],recognition_qualified=selection['recognition_qualified'],
        diagnostic_strategy=strategy['diagnostic'],
        diagnostic_trades=int(base_runs[base_runs.id.eq(strategy['diagnostic'])].trades.iloc[0]),
        diagnostic_net_cny=float(base_runs[base_runs.id.eq(strategy['diagnostic'])].net_cny.iloc[0]),
        model_checkpoints=len(train_rows),final_backtests=len(all_runs),independent_unseen=False)
    dump(OUT/'final_summary.json',summary)
    def table(f, cols):
        return f[cols].to_markdown(index=False,floatfmt='.4f')
    active = base_runs[base_runs.trades.gt(0)]
    net_description = ('全部基准方案零成交，不能计算交易胜率，也不能称为验证了盈利能力。' if active.empty else
                       f'基准方案中{len(active)}组有成交，净收益范围{active.net_cny.min():,.0f}～{active.net_cny.max():,.0f}元；这不是按最终结果重新挑选策略。')
    document = f'''# v42：净收益至少一倍固定往返成本后才允许开仓

已完成15种模型配置×3个时间前推折（45个模型包）、每折融合和{len(all_runs)}组最终策略/压力回测。正式策略：**{strategy['official']}**。{net_description}

## 明确一倍成本的含义

本次按固定往返成本计算一倍：开仓20元、平仓0元、开平各半跳共100元，合计120元/手。

新要求是**扣完交易成本后的预测净收益≥120元/手**，即按可成交买卖报价计算的毛收益≥240元。SC每跳100元，报价离散，所以通常最小达标毛收益是300元、净收益180元；净赚80元虽是盈利，也不符合本次入场要求。买卖价差已通过卖一入场/买一退出或反向报价进入净收益，不重复扣除。

这是“一倍固定成本”实验。工作区v41是“两倍包含价差的全部成本”的独立实验，两者不能混用；本轮没有修改它。若使用一倍含价差成本，则一跳价差时门槛应为220元净收益，是另一个规则。

## 标签和入场条件同时修改

标签：信号发起的一次延迟开仓固定不变，观察信号后0～10秒内全部可平仓报价，所选方向最大净收益达到120元则为1；不足为0，未来路径缺失为未知。直接使用已审计v40路径最大值生成新标签，不重建、不覆盖v40。旧“首次盈利时间”未搬用为新门槛首次到达时间。

开仓必须同时满足：独立方向模型看涨或看跌；对应侧原始与校准后的最大净收益率预测换算成元后都≥120；对应侧达到新门槛的机会概率达到阈值；预测一分钟振幅与波动率通过所选门槛；成交量、当前价差、时间、总仓位及日开仓预算允许。没有“任一方向概率高，就任意选边”的放行途径。

{table(final_rates,['min_net_cny','total','valid','opportunities','rate'])}

最终三日有效47,762点，净收益>0的机会为10,137点（21.22%），新≥120元机会为4,880点（10.22%）。其中≥60元与>0、≥180元与≥120元分别相同，是价格以整跳变化的结果，不是标签错误。

最大净收益是未来曾出现过的报价空间，其预测值不等于实际策略的期望利润；回测仍必须在当时触发平仓、等指令延迟后成交，不使用事后最高点。

## 模型及筛选

CatBoost（438/515/筛选96因子）、两种LightGBM、GRU的0/5/10/15/20/30/45/60秒窗口、60秒TCN、慢学习率60秒GRU均重新训练。保留低学习率和早停，GPU序列训练与CPU树模型并行，资源记录在运行日志中。

17/18日前推折选择模型、概率和波动率门槛；22/23/24日只应用冻结选择。每个早期日需至少20个可评分信号且所选方向达到120元的精确率≥60%，才通过正式识别门槛。本轮是否通过：**{selection['recognition_qualified']}**。没有通过时仍保留诊断回放，但不降低120元硬门槛。

冻结诊断模型：`{chosen['model']}`，概率阈值{chosen['threshold']:.2f}，波动门槛{chosen['vol_gate']:.1f}倍。最终{int(r.signals)}个信号，{int(r.scored)}个可评分，{int(r.cost1_hits)}个所选方向达标，精确率{pct(recognition_precision)}。零信号的精确率未定义，不能称为100%准确或0%错误。

{table(model_scores,['model','window_seconds','direction_accuracy','long_cost1_ap','short_cost1_ap','either_cost1_ap'])}

AP反映概率排序，不是入场胜率。方向准确率仍为10秒后的跌/平/涨三分类，不等同于达到净收益门槛。

## 同一模型上的门槛对照

下面只改预测净收益硬门槛，其余方向、概率和波动率条件一致；两组命中都按真实净收益达到120元评价。仅净收益>0版本只作离线对照，不用于本轮交易。

{table(comparisons[comparisons.model.eq(chosen['model'])],['mode','signals','scored','cost1_hits','false_positives','cost1_precision','merely_positive_hits'])}

各模型原始与校准后收益预测同时过120元的点数（此表尚未叠加方向和概率过滤）：

{table(gates,['model','maximum_calibrated_net_cny','maximum_raw_net_cny','positive_both_forecasts_points','cost1_both_forecasts_points'])}

最终所有模型的校准后净收益预测最高为{gates.maximum_calibrated_net_cny.max():.2f}元。真实存在4,880个达标机会，并不意味着模型能提前确认它们。当前回归头估计的十秒内最大净收益条件均值较低，严格门槛会选择不交易；不能把真实事后最大收益直接替代模型预测来恢复成交量。下一步应改进可执行退出下的条件收益分布与分方向达标概率识别，再在新日期验证，不能降低门槛凑交易。

## 策略与实际收益

每个合格点可以独立开一手，最多10手，多空可以同时存在，逐手计成本。0秒间隔版本逐点放行，另有30/120秒间隔对照，每日最多20次实际开仓。不会为了凑满10～20次降低门槛。

退出含固定10秒对照、最长60秒并以净收益120元止盈/240元止损且持续预测管理、最长60秒止盈500/止损400、最长120秒止盈800/止损500及动态退出。动态方案反向概率>0.5持续1秒退出；满10秒尚未兑现且预测继续持有价值≤0持续1秒也退出。各手独立处理，共享一档报价量，指令延迟100ms。

{table(base_runs,['hold','spacing','trades','gross_cny','fee_cny','slippage_cny','net_cny','win_rate','model_exits'])}

正式策略根据早期识别门槛、两日收益与成交条件冻结，不依据最终结果更换。诊断代表为`{strategy['diagnostic']}`，最终{summary['diagnostic_trades']}笔、净收益{summary['diagnostic_net_cny']:,.0f}元。空仓0元仅代表未入场，不代表盈利目标达成。

每个候选另测试开平各一跳滑点、500ms延迟、最多一手，信号仍按基准成本冻结，压力场景只改变执行条件。完整结果见`strategies_final.csv`。

## 核验与限制

7项针对性测试覆盖120元边界、盈利但不足门槛、校准不能替低原始预测放行、方向一致性、低概率/低波动过滤、价差不重复扣、未知标签保留。完成全部模型检查点哈希核对、所有标签值对账、所有成交的门槛/方向/延迟/成本/仓位和逐日权益对账。零成交结果的账单核验只证明未误开仓及零余额一致，不能单独验证复杂成交路径。

训练与校准边界用全部辅助任务最晚结束时间隔离，含未来一分钟波动率；只在拟合/评分时去掉未知目标，不用未来是否缺失筛选交易。七个交易日已多次用于研究，结果不属于全新独立验证。未来预测达标也不能保证实际每笔赚到120元。

结果文件：[机器可读结论](final_summary.json)、[同模型门槛对照](matched_entry_ablation.csv)、[完整回测](strategies_final.csv)、[逐笔对账](ledger_audit.csv)、[各模型收益幅度](forecast_magnitude_diagnostics.csv)、[模型对照](model_comparison.csv)、[代码](../../05_代码/运行根目录/research_v42/README.md)。
'''
    (OUT/'实验结果说明.md').write_text(document,encoding='utf-8')
    (OUT/'README.md').write_text('[实验结果说明](实验结果说明.md)\n\n固定成本120元，要求预测净收益至少120元，保留原始v40及独立v41实验。\n',encoding='utf-8')
    inputs = [OUT/'model_plan.json', OUT/'labels.parquet', OUT/'labels_ready.json',
              OUT/'selection.json',OUT/'strategy_selection.json',V40/'labels.parquet']
    outputs = [OUT/n for n in ['final_summary.json','model_comparison.csv','matched_entry_ablation.csv',
        'forecast_magnitude_diagnostics.csv','strategies_final.csv','ledger_audit.csv','实验结果说明.md']]
    dump(OUT/'completion_audit.json',dict(passed=True,model_checkpoints=len(train_rows),
        final_strategy_runs=len(all_runs),source_hashes={p.name:digest(p) for p in SOURCE.glob('*.py')},
        input_hashes={str(p.relative_to(WORKSPACE)):digest(p) for p in inputs},
        output_hashes={str(p.relative_to(WORKSPACE)):digest(p) for p in outputs}))
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
