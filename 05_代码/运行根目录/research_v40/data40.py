"""Generate v40 path labels, reconcile all old oracle values, audit and report."""
from dataclasses import asdict

from common40 import *
from labels40 import session_labels


def anchors(meta, seconds=13):
    chosen = []
    for _, group in meta.groupby('session_id', sort=False):
        last = -2**63
        for row in group.itertuples():
            if row.ts_ns - last >= seconds * NS:
                chosen.append(row.Index)
                last = row.ts_ns
    return np.asarray(chosen, dtype=int)


def summary(meta, labels, old):
    rows = []
    for domain, ix in [('all_points', np.arange(len(meta))), ('causal_13s_anchors', anchors(meta))]:
        for day in ['all', 'final', *meta.trade_date.unique()]:
            selected = ix if day == 'all' else ix[meta.trade_date.iloc[ix].isin(FOLDS['final'][1] if day == 'final' else [day])]
            y, previous = labels.iloc[selected], old.iloc[selected]
            valid = y.opportunity10_either.notna().to_numpy()
            old_valid = previous.opp10_either.notna().to_numpy()
            common = valid & old_valid
            ny = y.opportunity10_either.to_numpy()
            oy = previous.opp10_either.to_numpy()
            row = dict(domain=domain, day=day, total_points=len(selected), valid_points=int(valid.sum()),
                       unknown_points=int((~valid).sum()), old_valid_points=int(old_valid.sum()),
                       common_valid_points=int(common.sum()))
            for side in ['long', 'short', 'either']:
                values = y[f'opportunity10_{side}'].to_numpy()[valid]
                row[f'{side}_positive'] = int((values == 1).sum())
                row[f'{side}_positive_rate'] = float((values == 1).mean()) if len(values) else None
            row['both_positive'] = int(y.opportunity10_state.eq('both').sum())
            row['old_either_positive_common'] = int((oy[common] == 1).sum())
            row['new_either_positive_common'] = int((ny[common] == 1).sum())
            row['new_only_positive_common'] = int(((ny == 1) & (oy == 0) & common).sum())
            row['old_only_positive_common'] = int(((ny == 0) & (oy == 1) & common).sum())
            rows.append(row)
    return pd.DataFrame(rows)


def audit(meta, labels, books, study):
    # Prior v38 path calculation is separate from the new label implementation.
    # Compare NaN masks and maxima over the entire dataset, not just a sample.
    np.testing.assert_array_equal(meta.ts_ns, study.ts_ns)
    for side in ['long', 'short']:
        peak = study[f'h10_{side}_oracle_cny'].to_numpy()
        np.testing.assert_allclose(labels[f'max_net_within10_{side}_cny'], peak, equal_nan=True, atol=1e-9)
        expected = np.where(np.isfinite(peak), (peak > 0).astype(float), np.nan)
        np.testing.assert_equal(labels[f'opportunity10_{side}'].to_numpy(), expected)

    # Direct raw-price scalar reference for first-hit timestamps and values.
    rng = np.random.default_rng(20260922)
    chosen = set(rng.choice(len(meta), min(1000, len(meta)), replace=False).tolist())
    for state in ['long_only', 'short_only', 'both', 'none', 'unknown']:
        chosen.update(labels.index[labels.opportunity10_state.eq(state)][:30].tolist())
    checked = 0
    for i in sorted(chosen):
        r, y = meta.iloc[i], labels.iloc[i]
        if not y.path_complete10:
            assert all(pd.isna(y[c]) for c in BINARY)
            continue
        q = books[r.session_id]
        future = q[q.ts_ns >= int(r.ts_ns) + round(SPEC.latency_seconds * NS)]
        first = future.iloc[0]
        for side, sign, op, cp, od, cd in [
            ('long', 1, 'ask_price1', 'bid_price1', 'ask_volume1', 'bid_volume1'),
            ('short', -1, 'bid_price1', 'ask_price1', 'bid_volume1', 'ask_volume1')
        ]:
            fill = (int(first.ts_ns) <= int(r.ts_ns) + round((SPEC.latency_seconds + SPEC.entry_timeout_seconds) * NS)
                    and round((first.ask_price1 - first.bid_price1) / .1) <= SPEC.max_spread_ticks
                    and first[od] >= 1)
            assert bool(y[f'filled_{side}']) == fill
            if not fill:
                assert y[f'opportunity10_{side}'] == 0
                continue
            path = future[(future.ts_ns <= int(r.ts_ns) + 10 * NS) & (future[cd] >= 1)]
            if path.empty:
                assert pd.isna(y[f'opportunity10_{side}'])
                continue
            # Quotes are decimal CNY/barrel; use tick rounding only to suppress
            # binary float noise around exact exchange ticks.
            payoff = sign * np.rint((path[cp].to_numpy() - first[op]) / .1) * 100 - SPEC.roundtrip_cost_cny
            assert abs(float(np.max(payoff)) - y[f'max_net_within10_{side}_cny']) < 1e-8
            hit = path.ts_ns.to_numpy(np.int64)[payoff > 0]
            actual = y[f'first_profit_{side}_ns']
            assert (int(actual) == int(hit[0])) if len(hit) else pd.isna(actual)
            peak_ns = int(path.ts_ns.iloc[int(np.argmax(payoff))])
            assert int(y[f'max_net_{side}_ns']) == peak_ns
            checked += 1
    assert labels.last_ns.ge(meta.ts_ns + 10 * NS).all()
    assert labels.last_ns.le(meta.ts_ns + 12 * NS).all()
    return dict(passed=True, full_rows=len(meta), side_maxima_compared=2 * len(meta),
                sampled_rows=len(chosen), scalar_side_paths_checked=checked,
                historical_v38_oracle_exactly_reconciled=True,
                first_hit_and_peak_timestamp_reference=True,
                independent_unseen=False, models_retrained=False)


def write_report(stats, evidence):
    final = stats[(stats.domain == 'all_points') & (stats.day == 'final')].iloc[0]
    common = int(final.common_valid_points)
    allrow = stats[(stats.domain == 'all_points') & (stats.day == 'all')].iloc[0]
    daily = stats[(stats.domain == 'all_points') & ~stats.day.isin(['all', 'final'])]
    daily = daily[['day', 'total_points', 'valid_points', 'long_positive', 'short_positive', 'both_positive', 'either_positive', 'either_positive_rate']]
    text = f'''# v40：十秒内有无净盈利机会

新目标是：在当前决策点发起开仓，至当前时点后第10秒，是否曾出现扣完双边交易成本的正净收益报价。第3秒盈利、第10秒亏损，仍标记为有机会。沿用v38的515项因果特征和{int(allrow.total_points):,}个决策点。

## 标签定义

- 多头：100ms后首条报价按卖一开仓；观察到决策后第10秒（含边界）的买一可平仓价，最大净收益严格大于0则为1，否则为0。
- 空头：100ms后首条报价按买一开仓；同一窗口内观察卖一可平仓价，最大净收益严格大于0则为1，否则为0。
- 任一方向：多或空有机会则为1；同时保留无机会、仅多、仅空、双向都有四种状态。双向可以在不同时间出现。
- 入场固定为当前信号对应的一次开仓，不在未来窗口内重新挑最佳开仓时机。窗口从信号时点计算，不是成交后再额外延长10秒，也不限于第5至10秒。

多头净收益 = (未来买一 - 入场卖一) × 1000 - 120元；空头净收益 = (入场买一 - 未来卖一) × 1000 - 120元。价格公式使用元/桶。固定120元包括开20、平0、开平各半跳共100元；买卖价差已经进入报价差，不重复扣除。通常首次正净收益为80元/手。

开仓沿用首条延迟报价、2秒超时、价差不超过3跳及对应一档量至少1手。确认取消的订单计无机会、收益0。只在对应平仓一档量至少1手的报价上计算盈利机会；已成交但整个窗口都缺可平仓量，则该方向未知。

## 数据质量及训练接口

完整路径必须同一交易时段，窗口及终点见证报价之间无超过2秒断流，窗口内最后报价距10秒终点不超过1秒，终点后的见证报价等待不超过2秒。见证报价只确认覆盖，不参与10秒内最高收益。缺失路径不标0；任一侧未知时汇总标签也保守标未知。最大收益及首次盈利时间均为未来辅助诊断，不能作为输入特征。

新训练目标只列三项二分类：`opportunity10_long`、`opportunity10_short`、`opportunity10_either`。辅助保留最大净收益/收益率、首次盈利时间、最高收益时间、成交状态及未知原因。收益率分母仍为决策当时已知名义本金。

`research_v40/common40.py`提供加载和时间切分：因子使用`meta.factor_row`读取v38的原特征矩阵，按15～16日训练预测17日、15～17日预测18日、15～18日预测22～24日；只在训练与评分时对各目标应用有效性掩码。所有预测日候选点保留。标签结束时间覆盖完整10秒及实际见证时刻，不按第一次盈利提前截断，拟合/校准另留120秒历史隔离和标签结束后10秒隔离。

## 本次实际生成结果

全部七日：{int(allrow.valid_points):,}个双侧有效点，{int(allrow.either_positive):,}个至少一侧有机会，占{allrow.either_positive_rate:.2%}。最后三日：{int(final.valid_points):,}个有效点，{int(final.either_positive):,}个有机会，占{final.either_positive_rate:.2%}。

同一批{common:,}个新旧均有效的最后三日样本，旧固定10秒盈利{int(final.old_either_positive_common):,}个（{final.old_either_positive_common/common:.2%}），新10秒内有机会{int(final.new_either_positive_common):,}个（{final.new_either_positive_common/common:.2%}）；新增{int(final.new_only_positive_common):,}个旧标签未标出的机会，旧有新无{int(final.old_only_positive_common):,}个。旧固定退出在10秒提交指令后另有延迟，可能使用10秒之后的报价，故它不是新窗口标签的严格子集。

{daily.to_markdown(index=False, floatfmt='.4f')}

另保存每隔至少13秒、先于查看未来标签选定的锚点统计，减少重叠计数。上述比例是事后行情机会密度，不能作为预测准确率或交易胜率；相邻样本可能属于同一段行情。

## 核验与适用边界

已逐值复核全部{evidence['side_maxima_compared']:,}项多空最大净收益，与v38独立路径实现完全一致；另用原始报价标量重算{evidence['scalar_side_paths_checked']:,}条抽样方向路径，核对首次盈利时间和最高收益时间。

本轮完成新标签、读取接口、质量验证和分布对照，没有重训模型或产生新策略回测。v39训练结果仍解释为固定10秒收益，不能改名为窗口机会预测。全部七日已参与研究，不是新取得的独立未见验证集。

窗口标签描述曾有正净收益报价。平仓指令也存在延迟，因此它不是已兑现收益标签，不能用事后最高点作为策略平仓点。后续检验机会识别应看分方向PR-AUC、精确率、召回率与概率校准，并单独用当时信息触发的退出规则验证实际盈利。

产物：[结果目录](../../04_实验结果/v40_十秒内盈利机会标签/README.md)；[生成代码](../../05_代码/运行根目录/research_v40/README.md)。
'''
    (DOC / '十秒内盈利机会标签说明.md').write_text(text, encoding='utf-8')
    (OUT / 'README.md').write_text('''# v40 十秒内盈利机会标签

- [口径、比例及限制](../../02_研究文档/v40/十秒内盈利机会标签说明.md)
- `labels.parquet`：新标签及未来辅助诊断，共180,512个决策点；未知为NaN。
- `opportunity_rates.csv`：逐日、全部、最后三日及13秒因果锚点的新旧对照。
- `新增机会样例.csv`：旧固定10秒无盈利、新窗口有机会的样例。
- `plan.json` / `labels_ready.json` / `audit.json`：配置、输入输出哈希及核验。
- `split_audit.csv`：训练、校准与预测日期隔离及各目标有效样本数。
- [代码和读取方式](../../05_代码/运行根目录/research_v40/README.md)

本轮是标签变更，未重训模型。最高收益、首次盈利、标签有效性等未来字段不用于实时输入或开仓筛选。
''', encoding='utf-8')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    DOC.mkdir(parents=True, exist_ok=True)
    inputs = [V38 / name for name in ['metadata.parquet', 'full_metadata.parquet', 'factors.npy', 'feature_catalog.csv']]
    inputs += [ROOT / OLD['books_path'], V38 / 'label_5to10_study/labels_5to10.parquet', V39 / 'labels.parquet']
    plan = dict(version='v40', spec=asdict(SPEC), binary_targets=BINARY,
                primary_objective='net profit quote exists from fixed delayed entry to decision + 10 seconds, inclusive',
                future_diagnostics_are_features=False, models_retrained=False,
                independent_unseen=False, folds=FOLDS,
                inputs={str(p.resolve().relative_to(WORKSPACE)): digest(p) for p in inputs},
                code={p.name: digest(p) for p in SOURCE.glob('*.py')})
    plan = __import__('json').loads(__import__('json').dumps(plan))
    if (OUT / 'plan.json').exists():
        assert read(OUT / 'plan.json') == plan, 'Frozen v40 source or input changed'
    else:
        dump(OUT / 'plan.json', plan)
    meta = pd.read_parquet(V38 / 'metadata.parquet')
    books = joblib.load(ROOT / OLD['books_path'])
    parts = []
    for sid, group in meta.groupby('session_id', sort=False):
        parts.append(session_labels(group, book_arrays(books[sid]), SPEC))
        print('LABEL_SESSION', sid, len(group), flush=True)
    labels = pd.concat(parts).sort_index()
    pd.testing.assert_index_equal(labels.index, meta.index)
    study = pd.read_parquet(V38 / 'label_5to10_study/labels_5to10.parquet')
    evidence = audit(meta, labels, books, study)
    old = pd.read_parquet(V39 / 'labels.parquet')
    stats = summary(meta, labels, old)
    labels.to_parquet(OUT / 'labels.parquet', index=False)
    csv(OUT / 'opportunity_rates.csv', stats)
    sample = labels[labels.opportunity10_either.eq(1) & old.opp10_either.eq(0)].groupby('trade_date', sort=False).head(5).copy()
    sample.insert(1, 'decision_time', pd.to_datetime(sample.ts_ns, utc=True).dt.tz_convert('Asia/Shanghai').astype(str))
    for side in ['long', 'short']:
        sample[f'old_fixed10_{side}_cny'] = old.loc[sample.index, f'net10_{side}_bps'] * meta.loc[sample.index, 'notional_cny'] / 10000
    csv(OUT / '新增机会样例.csv', sample)
    splits = []
    for phase in FOLDS:
        fit, cal, test, boundary = split(meta, labels, phase)
        assert labels.last_ns.iloc[fit].max() + 10 * NS < meta.ts_ns.iloc[cal].min()
        assert labels.last_ns.iloc[cal].max() + 10 * NS < boundary
        assert len(test) == meta.trade_date.isin(FOLDS[phase][1]).sum()
        for domain, ix in [('fit', fit), ('calibration', cal), ('prediction', test)]:
            splits.append(dict(phase=phase, domain=domain, rows=len(ix),
                               dates=','.join(meta.trade_date.iloc[ix].unique()),
                               **{c + '_valid': int(labels[c].iloc[ix].notna().sum()) for c in BINARY}))
    csv(OUT / 'split_audit.csv', pd.DataFrame(splits))
    evidence['chronological_splits_and_all_inference_rows_verified'] = True
    # Verify source artifacts after the computation as well as at plan creation.
    for p in inputs:
        assert digest(p) == plan['inputs'][str(p.resolve().relative_to(WORKSPACE))]
    evidence['source_hashes_unchanged'] = True
    dump(OUT / 'audit.json', evidence)
    dump(OUT / 'labels_ready.json', dict(binary_targets=BINARY, rows=len(labels),
         labels_sha256=digest(OUT / 'labels.parquet'), plan_sha256=digest(OUT / 'plan.json'),
         models_retrained=False, feature_source=str(V38.relative_to(WORKSPACE)),
         feature_row_index='metadata.factor_row', inference_uses_label_mask=False))
    write_report(stats, evidence)
    print(stats[(stats.domain == 'all_points') & stats.day.isin(['all', 'final'])].to_string(index=False), flush=True)
    print('AUDIT', evidence, flush=True)


if __name__ == '__main__':
    main()
