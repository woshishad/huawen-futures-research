"""Matched controls, actual net returns, and concentration diagnostics."""
from common37 import *


def episodes(trades):
    records = []; current = None
    for r in trades.sort_values('entry_ns').itertuples(index=False):
        if current is None or r.session_id != current['session_id'] or r.entry_ns > current['last_exit_ns']+2*NS:
            current = dict(episode=len(records), session_id=r.session_id, day=r.trade_date,
                           first_entry_ns=int(r.entry_ns), last_exit_ns=int(r.exit_ns), trades=0, net_cny=0.)
            records.append(current)
        current['last_exit_ns'] = max(current['last_exit_ns'], int(r.exit_ns))
        current['trades'] += 1; current['net_cny'] += r.net_cny
    return pd.DataFrame(records)


def main():
    assert read(OUT / 'audit.json')['passed']
    early = pd.read_csv(OUT / 'strategies_early.csv'); final = pd.read_csv(OUT / 'strategies_final.csv')
    selection = read(OUT / 'selection.json'); chosen = selection['global_choice']
    final['complete'] = final.unresolved_positions.eq(0)
    final['mean_net_cny'] = final.net_cny/final.trades.replace(0, np.nan)
    grid = final[final.cap.eq(10) & final.stress.eq('base')].copy()
    selected = final[final.id.isin(selection['ids'])].copy()
    metrics = ['trades', 'net_cny', 'gross_cny', 'fee_cny', 'slippage_cny', 'mtm_drawdown',
               'mean_net_cny', 'win_rate', 'mean_holding_seconds', 'complete']
    controls = grid[grid.model.eq('direction_only')][['policy', 'probability', 'scope']+metrics]
    learned = grid[~grid.model.eq('direction_only')]
    paired = learned.merge(controls, on=['policy', 'probability', 'scope'], suffixes=('', '_direction_only'), validate='many_to_one')
    paired['delta_net_cny'] = paired.net_cny-paired.net_cny_direction_only
    paired['pair_complete'] = paired.complete & paired.complete_direction_only
    csv(OUT / 'economic_vs_direction.csv', paired)
    csv(OUT / 'selected_final.csv', selected)
    csv(OUT / 'final_grid.csv', grid)
    main_rows = selected[selected.id.eq(chosen['id'])].copy()
    csv(OUT / 'main_candidate_stress.csv', main_rows)
    daily = pd.concat([pd.read_csv(OUT / f'daily_{p}.csv') for p in ['early', 'final']], ignore_index=True)
    main_daily = daily[daily.id.eq(chosen['id']) & daily.stress.eq('base') & daily.cap.eq(10)]
    csv(OUT / 'main_candidate_daily.csv', main_daily)
    tables = []
    for r in selected.itertuples(index=False):
        t = pd.read_parquet(OUT / 'runs' / f'{r.tag}.parquet')
        if len(t):
            tables.append(t.assign(id=r.id, model=r.model, mode=r.mode, stress=r.stress, cap=r.cap))
    selected_trades = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    selected_trades.to_parquet(OUT / 'selected_trades.parquet', index=False)
    main_row = main_rows[main_rows.cap.eq(10) & main_rows.stress.eq('base')].iloc[0]
    main_trades = pd.read_parquet(OUT / 'runs' / f'{main_row.tag}.parquet')
    for col in ['entry_ns', 'exit_ns']:
        main_trades[col.replace('_ns', '_shanghai')] = pd.to_datetime(main_trades[col], unit='ns', utc=True).dt.tz_convert('Asia/Shanghai').astype(str)
    main_trades.to_parquet(OUT / 'main_candidate_trades.parquet', index=False)
    csv(OUT / 'main_candidate_trades.csv', main_trades)
    csv(OUT / 'main_candidate_episodes.csv', episodes(main_trades))
    sides = main_trades.groupby('direction', as_index=False).agg(trades=('net_cny', 'size'), net_cny=('net_cny', 'sum'))
    csv(OUT / 'main_candidate_sides.csv', sides)
    reasons = main_trades.groupby('exit_reason', as_index=False).agg(trades=('net_cny', 'size'), net_cny=('net_cny', 'sum'))
    csv(OUT / 'main_candidate_exits.csv', reasons)
    scores = pd.concat([pd.read_csv(OUT / 'checkpoints' / f'{m}_{p}_scores.csv') for p in PHASES for m in CONFIGS], ignore_index=True)
    csv(OUT / 'prediction_scores.csv', scores)
    training = pd.DataFrame([read(OUT / 'checkpoints' / f'{m}_{p}.json') for p in PHASES for m in CONFIGS])
    csv(OUT / 'training_boundaries.csv', training.drop(columns=['files']))
    valid = grid[grid.complete]; early_rank = pd.read_csv(OUT / 'early_ranking.csv')
    valid_learned = valid[~valid.model.eq('direction_only')]
    active_learned = valid_learned[valid_learned.trades.gt(0)]
    selected_base = selected[selected.cap.eq(10) & selected.stress.eq('base')]
    summary = dict(version='v37', decision=selection['decision'], main_id=chosen['id'],
        early_runs=len(early), final_runs=len(final), model_bundles=6, new_model_fits=12,
        early_gate_pass=int(early_rank.gate_pass.sum()), early_positive=int(early_rank.net_cny.gt(0).sum()),
        final_grid=len(grid), final_complete=len(valid), final_positive=int(valid.net_cny.gt(0).sum()),
        final_losing=int(valid.net_cny.lt(0).sum()), final_zero_trades=int(valid.trades.eq(0).sum()),
        learned_final_positive=int(valid_learned.net_cny.gt(0).sum()),
        learned_final_active=len(active_learned),
        selected_final_positive=int(selected_base.net_cny.gt(0).sum()),
        main_final=main_row.to_dict(), main_early=chosen,
        independent_unseen=False, audit=read(OUT / 'audit.json'))
    dump(OUT / 'summary.json', summary)
    print('SUMMARY', {k: v for k, v in summary.items() if k not in ['main_final', 'main_early', 'audit']}, flush=True)


if __name__ == '__main__':
    main()
