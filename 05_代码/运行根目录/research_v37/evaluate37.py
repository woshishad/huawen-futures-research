"""Match direction-only controls and economic gates under the same execution."""
from common37 import *
from execution37 import prepare, simulate
from dataclasses import replace
import argparse
import time


def signals(base, prediction, recipe):
    out = base.copy()
    probs = base[['p_down', 'p_flat', 'p_up']].to_numpy()
    side = np.where(probs[:, 2] > probs[:, 0], 1, -1)
    permitted = (probs.argmax(1) != 1) & (probs[:, [0, 2]].max(1) > recipe['probability'])
    if recipe['mode'] != 'direction':
        np.testing.assert_array_equal(base.ts_ns, prediction.ts_ns)
        for sign, name in [(1, 'long'), (-1, 'short')]:
            key = f"{recipe['policy']}_{name}"
            raw = prediction[f"{recipe['mode']}_raw_{key}"].to_numpy()
            calibrated = prediction[f"{recipe['mode']}_cal_{key}"].to_numpy()
            permitted &= (side != sign) | ((raw > recipe['margin']) & (calibrated > recipe['margin']))
    out['entry_sign'] = np.where(permitted, side, 0)
    return out


def choose(early):
    r = early.groupby(['id', 'model', 'mode', 'policy', 'margin', 'probability', 'scope'], as_index=False).agg(
        trades=('trades', 'sum'), net_cny=('net_cny', 'sum'), min_day_net=('net_cny', 'min'),
        max_day_drawdown=('mtm_drawdown', 'max'), unresolved=('unresolved_positions', 'sum'))
    r['gate_pass'] = (r.trades >= 10) & (r.min_day_net > 0) & r.unresolved.eq(0)
    r['utility'] = r.net_cny-.25*r.max_day_drawdown
    def best(g):
        active = g[(g.trades >= 10) & g.unresolved.eq(0)]
        if active.empty:
            active = g[g.unresolved.eq(0)]
        return active.sort_values(['gate_pass', 'utility', 'id'], ascending=[False, False, True]).iloc[0].to_dict()
    choices = [best(g) for _, g in r.groupby(['model', 'mode'])]
    global_choice = best(r)
    value = dict(choices=choices, global_choice=global_choice, ids=[x['id'] for x in choices],
                 decision='research_candidate' if global_choice['gate_pass'] else 'cash',
                 early_results_hash=digest(OUT / 'strategies_early.csv'), independent_unseen=False)
    path = OUT / 'selection.json'
    if path.exists():
        assert read(path) == value
    else:
        dump(path, value)
    csv(OUT / 'early_ranking.csv', r)
    print('SELECTED', global_choice, flush=True)
    return value


def evaluate(phase_arg):
    freeze(); started = time.monotonic(); books = joblib.load(ROOT / OLD['books_path'])
    selected = set(read(OUT / 'selection.json')['ids']) if phase_arg == 'final' else set()
    rows = []; daily_rows = []
    for phase in PHASES[:2] if phase_arg == 'early' else ['final']:
        base = direction(phase)
        predictions = {model: pd.read_parquet(OUT / 'predictions' / f'{model}_{phase}.parquet') for model in CONFIGS}
        for recipe in recipes():
            frame = signals(base, predictions.get(recipe['model']), recipe)
            sessions = prepare(frame, books)
            scenarios = [('base', 10, COST, .1)]
            if recipe['id'] in selected:
                scenarios += [('base', 1, COST, .1), ('fee40', 10, replace(COST, open_cny=40), .1),
                              ('slip1', 10, replace(COST, slip_ticks=1), .1), ('latency500', 10, COST, .5)]
            for stress, cap, cost, latency in scenarios:
                tag = f"{recipe['id']}_{phase}_{stress}_cap{cap}"
                checkpoint = OUT / 'runs' / f'{tag}.json'; path = OUT / 'runs' / f'{tag}.parquet'
                if checkpoint.exists():
                    saved = read(checkpoint)
                    assert saved['plan_hash'] == digest(OUT / 'plan.json') and saved['trades_hash'] == digest(path)
                else:
                    t, stats, daily, curve = simulate(sessions, model_policy(recipe), cap=cap, cost=cost, latency=latency,
                                                       trace=recipe['id'] in selected)
                    t.to_parquet(path, index=False)
                    record = dict(**recipe, phase=phase, stress=stress, cap=cap, tag=tag, **stats)
                    daily = daily.assign(id=recipe['id'], phase=phase, stress=stress, cap=cap)
                    if recipe['id'] in selected:
                        curve.to_parquet(OUT / 'curves' / f'{tag}.parquet', index=False)
                    saved = dict(record=record, daily=daily.to_dict('records'),
                                 plan_hash=digest(OUT / 'plan.json'), trades_hash=digest(path))
                    dump(checkpoint, saved)
                rows.append(saved['record']); daily_rows.extend(saved['daily'])
            print('EVALUATED', phase, recipe['id'], len(rows), flush=True)
    result = pd.DataFrame(rows)
    csv(OUT / f'strategies_{phase_arg}.csv', result)
    csv(OUT / f'daily_{phase_arg}.csv', pd.DataFrame(daily_rows))
    if phase_arg == 'early':
        choose(result)
    dump(OUT / f'complete_{phase_arg}.json', dict(rows=len(rows), seconds=time.monotonic()-started,
         selection_hash=digest(OUT / 'selection.json')))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('phase', choices=['early', 'final']); args = p.parse_args()
    evaluate(args.phase)
