"""Run the dynamic holding-time experiment from frozen v34 predictions."""
from common35 import *
import argparse


def _record(recipe, phase, stress, trades, audit, pred):
    item = dict(**recipe, phase=phase, stress=stress,
                model_exits=int(trades.exit_reason.isin(['预测反向', '预测反向确认']).sum()),
                mean_holding_seconds=float(trades.holding_seconds.mean()) if len(trades) else 0.,
                **statistics(trades, audit))
    days = []
    for day in pred.trade_date.unique():
        g = trades[trades.trade_date.eq(day)]
        days.append(dict(id=recipe['id'], model=recipe['model'], threshold=recipe['threshold'],
                         policy=recipe['policy'], phase=phase, stress=stress, day=day,
                         model_exits=int(g.exit_reason.isin(['预测反向', '预测反向确认']).sum()),
                         **statistics(g, {})))
    return dict(record=item, daily=days, audit=audit)


def evaluate(phases, recipes_to_run=None):
    books = joblib.load(ROOT / OLD['books_path'])
    all_rows, all_days = [], []
    recipes_all = recipes() if recipes_to_run is None else recipes_to_run
    selected = set(read(OUT / 'selection.json')['ids']) if phases == ['final'] else set()
    for phase in phases:
        cache = {}
        for n, recipe in enumerate(recipes_all, 1):
            model = recipe['model']
            if model not in cache:
                cache[model] = pd.read_parquet(prediction_path(model, phase))
            pred = cache[model]
            scores = signal_frame(pred, recipe['threshold'])
            active = scores[scores[['pred_long', 'pred_short']].max(axis=1) > 0]
            stresses = ['base'] + (['latency500', 'extra_half_tick', 'extra_fee20']
                                     if recipe['id'] in selected else [])
            for stress in stresses:
                tag = f"{recipe['id']}_{phase}_{stress}"
                path = OUT / 'trades' / f'{tag}.json'
                if path.exists():
                    item = read(path)
                    if 'mean_holding_seconds' not in item['record']:
                        trade_path = OUT / 'trades' / f'{tag}.csv'
                        t = pd.read_csv(trade_path) if trade_path.exists() else pd.DataFrame()
                        item['record']['mean_holding_seconds'] = (
                            float(t.holding_seconds.mean()) if len(t) else 0.)
                        for daily in item.get('daily', []):
                            g = t[t.trade_date.eq(daily['day'])] if len(t) else t
                            daily['mean_holding_seconds'] = (
                                float(g.holding_seconds.mean()) if len(g) else 0.)
                        dump(path, item)
                else:
                    ex, cost = scenarios(stress)
                    obs = observation_frame(pred)
                    trades, audit = execution_simulate(
                        active, POLICIES[recipe['policy']], books, obs=obs,
                        ex=ex, cost=cost, resolver=execution_resolve)
                    csv(OUT / 'trades' / f'{tag}.csv', trades)
                    item = _record(recipe, phase, stress, trades, audit, pred)
                    dump(path, item)
                all_rows.append(item['record'])
                all_days.extend(item['daily'])
            if n % 20 == 0:
                print('REPLAY', phase, n, '/', len(recipes_all), flush=True)
        print('REPLAY_DONE', phase, len(recipes_all), flush=True)
    suffix = 'final' if phases == ['final'] else 'early'
    result = pd.DataFrame(all_rows)
    csv(OUT / f'strategy_{suffix}.csv', result)
    csv(OUT / f'daily_{suffix}.csv', pd.DataFrame(all_days))
    return result


def run_pairs(recipes_to_run, phase='final'):
    """Pair dynamic exits to the exact fixed8 entry fills for each early choice."""
    books = joblib.load(ROOT / OLD['books_path'])
    rows = []
    for recipe in recipes_to_run:
        pred = pd.read_parquet(prediction_path(recipe['model'], phase))
        scores = signal_frame(pred, recipe['threshold'])
        active = scores[scores[['pred_long', 'pred_short']].max(axis=1) > 0]
        obs = observation_frame(pred)
        by_obs = {sid: g for sid, g in obs.groupby('session_id', sort=False)}
        base, base_audit = execution_simulate(
            active, POLICIES['fixed8'], books, obs=obs, ex=EX, cost=COST,
            resolver=execution_resolve)
        lookup = active.set_index('ts_ns')
        arrays = {}
        for b in base.itertuples(index=False):
            row = lookup.loc[int(b.decision_ns)].copy()
            # set_index removes ts_ns from the Series; the execution engine
            # intentionally requires the decision timestamp as an input field.
            row['ts_ns'] = int(b.decision_ns)
            side = 'long' if b.direction == 1 else 'short'
            if row.session_id not in arrays:
                arrays[row.session_id] = book_arrays(books[row.session_id])
            q = execution_resolve(row, arrays[row.session_id], side,
                                  POLICIES[recipe['policy']], by_obs[row.session_id], EX, COST)
            if not q['filled'] or q['exit_ns'] is None:
                continue
            rows.append(dict(model=recipe['model'], threshold=recipe['threshold'],
                             policy=recipe['policy'], phase=phase,
                             decision_ns=int(b.decision_ns), trade_date=b.trade_date,
                             direction=b.direction, entry_ns=int(b.entry_ns),
                             fixed8_exit_ns=int(b.exit_ns), dynamic_exit_ns=int(q['exit_ns']),
                             fixed8_net_cny=float(b.net_cny), dynamic_net_cny=float(q['net_cny']),
                             delta_net_cny=float(q['net_cny'] - b.net_cny),
                             fixed8_holding_seconds=float(b.holding_seconds),
                             dynamic_holding_seconds=float((q['exit_ns'] - q['entry_ns']) / 1e9),
                             fixed8_exit_reason=b.exit_reason, dynamic_exit_reason=q['reason'],
                             prediction_ns=q.get('prediction_ns'),
                             exit_opposite_probability=q.get('exit_opposite_probability'),
                             confirmation_start_ns=q.get('confirmation_start_ns'),
                             gross_cny=float(q['gross_cny']), fee_cny=float(q['fee_cny']),
                             slippage_cny=float(q['slippage_cny'])))
    out = pd.DataFrame(rows)
    csv(OUT / 'paired' / f'paired_{phase}.csv', out)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('phase', choices=['early', 'final'])
    args = p.parse_args()
    folders(); plan()
    if args.phase == 'early':
        early = evaluate(PHASES[:2])
        choose(early)
    else:
        selected = read(OUT / 'selection.json')
        chosen = [r for r in recipes() if r['id'] in selected['ids']]
        evaluate(['final'], chosen)
        pairs = run_pairs(chosen, 'final')
        print('PAIRS', len(pairs), flush=True)


if __name__ == '__main__':
    main()
