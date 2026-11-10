"""Reuse the frozen v33 execution policy with the early-selected v34 models."""
from common34 import *
from evaluate33 import signals
import argparse


def recipes():
    result = []
    for model in read(OUT / 'model_selection.json')['models']:
        c = CONFIG_BY_ID[model]
        for mode in ['direction', 'net', 'joint']:
            for probability in ([.5, .6] if mode != 'net' else [0.]):
                for net_cny in ([0., 50., 100.] if mode != 'direction' else [0.]):
                    result.append(dict(id=f'{model}_{mode}_p{probability:g}_n{net_cny:g}',
                        model=model, history_seconds=c['seconds'], mode=mode, probability=probability,
                        net_threshold_cny=net_cny))
    return result


def evaluate(phases):
    books = joblib.load(ROOT / OLD['books_path']); rows = []; days = []
    selected = set(read(OUT / 'selection.json')['ids']) if phases == ['final'] else set()
    for phase in phases:
        cache = {}
        for recipe in recipes():
            model = recipe['model']
            if model not in cache: cache[model] = pd.read_parquet(prediction_path(model, phase))
            pred = cache[model]; s = signals(pred, recipe); active = s[s[['pred_long', 'pred_short']].max(axis=1) > 0]
            for stress in ['base'] + (['latency500', 'extra_half_tick', 'extra_fee20'] if recipe['id'] in selected else []):
                tag = f"{recipe['id']}_{phase}_{stress}"; path = OUT / 'trades' / f'{tag}.json'
                if path.exists(): item = read(path)
                else:
                    ex, cost = scenarios(stress); trades, audit = simulate(active, policy(), books, ex=ex, cost=cost)
                    csv(OUT / 'trades' / f'{tag}.csv', trades)
                    record = dict(**recipe, phase=phase, stress=stress, tag=tag, **statistics(trades, audit))
                    daily = [dict(id=recipe['id'], model=model, phase=phase, stress=stress, day=d,
                        **statistics(trades[trades.trade_date.eq(d)], {})) for d in pred.trade_date.unique()]
                    item = dict(record=record, daily=daily, audit=audit); dump(path, item)
                rows.append(item['record']); days.extend(item['daily'])
        print('REPLAY', phase, len(rows), flush=True)
    suffix = 'final' if phases == ['final'] else 'early'
    result = pd.DataFrame(rows); csv(OUT / f'strategies_{suffix}.csv', result)
    csv(OUT / f'daily_{suffix}.csv', pd.DataFrame(days))
    return result


def choose(early):
    rank = early.groupby(['id', 'model', 'history_seconds', 'mode'], as_index=False).agg(
        net_cny=('net_cny', 'sum'), trades=('trades', 'sum'), min_day_net=('net_cny', 'min'),
        max_day_drawdown=('mtm_drawdown', 'max'), unresolved=('unresolved_positions', 'sum'))
    rank['gate_pass'] = (rank.trades >= 10) & (rank.min_day_net > 0) & (rank.unresolved == 0)
    rank['utility'] = rank.net_cny - .25*rank.max_day_drawdown
    def best(g):
        active = g[(g.trades >= 10) & (g.unresolved == 0)]
        if not len(active): active = g[g.unresolved == 0]
        return active.sort_values(['gate_pass', 'utility', 'id'], ascending=[False, False, True]).iloc[0].to_dict()
    choices = [best(g) for _, g in rank.groupby('model')]; global_choice = best(rank)
    selection = dict(choices=choices, global_choice=global_choice, ids=sorted({r['id'] for r in choices}),
        decision='candidate_for_new_dates' if global_choice['gate_pass'] else 'cash', independent_unseen=False)
    p = OUT / 'selection.json'
    if p.exists(): assert read(p) == selection
    else: dump(p, selection)
    csv(OUT / 'early_ranking.csv', rank)
    dump(OUT / 'selection_hash.json', dict(sha256=digest(p), model_sha256=digest(OUT / 'model_selection.json')))
    print('FROZEN_STRATEGY', selection['decision'], global_choice, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('phase', choices=['early', 'final'])
    args = p.parse_args(); freeze()
    result = evaluate(PHASES[:2] if args.phase == 'early' else ['final'])
    if args.phase == 'early': choose(result)
