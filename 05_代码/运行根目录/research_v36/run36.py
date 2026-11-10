"""Predeclared paired policies; select on early dates then evaluate final."""
from common36 import *
from execution36 import prepare, simulate
import argparse
import time


def choose(early):
    assert set(early.phase) == set(PHASES[:2])
    rank = early.groupby(['id', 'model', 'probability', 'policy'], as_index=False).agg(
        trades=('trades', 'sum'), net_cny=('net_cny', 'sum'), min_day_net=('net_cny', 'min'),
        max_day_drawdown=('mtm_drawdown', 'max'), unresolved=('unresolved_positions', 'sum'))
    rank['gate_pass'] = (rank.trades >= 10) & (rank.min_day_net > 0) & (rank.unresolved == 0)
    rank['utility'] = rank.net_cny - .25*rank.max_day_drawdown
    def best(g):
        active = g[(g.trades >= 10) & (g.unresolved == 0)]
        if not len(active):
            active = g[g.unresolved == 0]
        assert len(active), 'All candidates unresolved'
        return active.sort_values(['gate_pass', 'utility', 'id'], ascending=[False, False, True]).iloc[0].to_dict()
    choices = [best(g) for _, g in rank.groupby('model')]
    global_choice = best(rank)
    selection = dict(choices=choices, global_choice=global_choice,
        ids=[c['id'] for c in choices], decision='research_candidate' if global_choice['gate_pass'] else 'cash',
        independent_unseen=False, early_results_hash=digest(OUT / 'strategies_early.csv'))
    path = OUT / 'selection.json'
    if path.exists():
        assert read(path) == selection
    else:
        dump(path, selection)
    csv(OUT / 'early_ranking.csv', rank)
    return selection


def evaluate(phases):
    books = joblib.load(ROOT / OLD['books_path'])
    rows, days = [], []
    selected = set(read(OUT / 'selection.json')['ids']) if phases == ['final'] else set()
    plan_hash = digest(OUT / 'plan.json')
    for phase in phases:
        for model in models():
            pred = pd.read_parquet(prediction_path(model, phase))
            sessions = prepare(pred, books)
            for recipe in (r for r in recipes() if r['model'] == model):
                # All exits use the same model and threshold in the paired grid.
                for cap in ([10, 1] if phase == 'final' and recipe['id'] in selected else [10]):
                    tag = f"{recipe['id']}_{phase}_cap{cap}"
                    checkpoint = OUT / 'runs' / f'{tag}.json'
                    if checkpoint.exists():
                        saved = read(checkpoint)
                        assert saved['plan_hash'] == plan_hash
                        assert saved['trades_hash'] == digest(OUT / 'runs' / f'{tag}.parquet')
                    else:
                        trades, stats, daily, curve = simulate(sessions, POLICIES[recipe['policy']],
                            recipe['probability'], cap=cap, trace=recipe['id'] in selected)
                        tp = OUT / 'runs' / f'{tag}.parquet'
                        trades.to_parquet(tp, index=False)
                        record = dict(**recipe, phase=phase, cap=cap, tag=tag, **stats)
                        daily = daily.assign(id=recipe['id'], model=model, probability=recipe['probability'],
                                             policy=recipe['policy'], phase=phase, cap=cap)
                        if recipe['id'] in selected:
                            curve.to_parquet(OUT / 'curves' / f'{tag}.parquet', index=False)
                        saved = dict(record=record, daily=daily.to_dict('records'),
                                     plan_hash=plan_hash, trades_hash=digest(tp))
                        dump(checkpoint, saved)
                    rows.append(saved['record']); days.extend(saved['daily'])
            print('COMPLETE', phase, model, len(rows), flush=True)
    suffix = 'final' if phases == ['final'] else 'early'
    result = pd.DataFrame(rows)
    csv(OUT / f'strategies_{suffix}.csv', result)
    csv(OUT / f'daily_{suffix}.csv', pd.DataFrame(days))
    return result


def main():
    p = argparse.ArgumentParser(); p.add_argument('phase', choices=['early', 'final'])
    args = p.parse_args(); freeze()
    started = time.monotonic()
    result = evaluate(PHASES[:2] if args.phase == 'early' else ['final'])
    if args.phase == 'early':
        print('SELECTED', choose(result)['global_choice'], flush=True)
    dump(OUT / f'complete_{args.phase}.json', dict(rows=len(result), seconds=time.monotonic()-started,
         plan_hash=digest(OUT / 'plan.json'), selection_hash=digest(OUT / 'selection.json')))


if __name__ == '__main__':
    main()
