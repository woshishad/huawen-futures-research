"""Predeclared entry/exit comparisons with early-only policy selection."""
from common31 import *
from train31 import targets
from neural31 import NEURAL_CONFIGS
from history31 import configurations as history_configs
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from execution31 import factor_resolve
import argparse


def model_configs():
    return configs() + [dict(c, target='policy') for c in NEURAL_CONFIGS] + [dict(c, target='policy8') for c in history_configs()]


def recipes():
    result = []
    def add(model, source_versions, target, h, kind='protected', gate='net', threshold=0.):
        item = dict(model=model, versions=source_versions, target=target, horizon=h, kind=kind, gate=gate, threshold=threshold)
        item['id'] = identifier(json.dumps({k:v for k,v in item.items() if k != 'versions'}, sort_keys=True))
        prior = next((r for r in result if r['id'] == item['id']), None)
        if prior is not None:
            prior['versions'] = sorted(set(prior['versions']) | set(source_versions))
            return
        result.append(item)
    for c in model_configs():
        if c['target'] in ['amplitude', 'excursion']:
            continue
        if c['target'] == 'direction':
            for h in [8, 60, 120]:
                for threshold in [.4, .5, .6]:
                    add(c['id'], c['versions'], 'direction', h, gate='direction', threshold=threshold)
            continue
        if c['target'] == 'fixed':
            horizons, prefix = [5, 8, 10, 30, 60, 120], 'fixed'
        elif c['target'] == 'fixed8':
            horizons, prefix = [8], 'fixed'
        else:
            horizons, prefix = ([8, 30, 60, 120] if c['target'] == 'policy' else [8]), 'h'
        for h in horizons:
            for threshold in [0., 1.]:
                add(c['id'], c['versions'], f'{prefix}{h}', h, 'fixed' if prefix == 'fixed' else 'protected', threshold=threshold)
        if c.get('kind') == 'quantile':
            for threshold in [0., .5, 1.]:
                add(c['id'], [10], 'fixed8', 8, 'fixed', 'quantile_risk', threshold)
        if c['id'] in ['cat438_dense', 'gru60_438']:
            for h in [8, 15, 30, 60, 120]:
                for kind in ['protected', 'trailing']:
                    add(c['id'], [20], 'h8', h, kind)
            for h in [30, 60, 120]:
                add(c['id'], [23], 'h8', h, gate='rank_direction')
        if c['target'] == 'policy':
            for h in horizons:
                add(c['id'], [21, 30], f'h{h}', h, gate='direction_net')
    for model, versions in [('blend_equal', [7, 11, 18]), ('stack_ridge', [18, 19]), ('blend_cautious', [7, 19])]:
        for h in [8, 30, 60, 120]:
            for gate in ['net', 'direction_net', 'amplitude', 'space', 'risk']:
                extra = [21] if gate == 'amplitude' else [22] if gate in ['space', 'risk'] else []
                add(model, versions + extra, 'h8', h, gate=gate)
    for model in ['cat_direction438', 'gru120_438', 'lstm120_438', 'lstm300_438']:
        for h in [60, 120]:
            for kind in ['protected', 'trailing', 'reverse', 'factor']:
                add(model, [24, 28, 29], 'direction', h, kind, 'direction', .5)
    return result


def predictions(model, phase, cache):
    key = (model, phase)
    if key in cache:
        return cache[key]
    if model.startswith(('blend_', 'stack_')):
        cat = predictions('cat438_dense', phase, cache).set_index('ts_ns')
        gru = predictions('gru60_438', phase, cache).set_index('ts_ns')
        common = cat.index.intersection(gru.index, sort=False)
        a, b = cat.loc[common], gru.loc[common]
        out = a.reset_index()[META].copy()
        if model == 'stack_ridge' and phase != PHASES[0]:
            earlier = [PHASES[0]] if phase == PHASES[1] else PHASES[:2]
            train = pd.concat([predictions('blend_equal', p, cache) for p in earlier], ignore_index=True)
            meta, _, labels = load()
            lab = labels.set_index('ts_ns').loc[train.ts_ns]
            valid = np.isfinite(lab[['h8_long', 'h8_short']]).all(axis=1).to_numpy()
            valid &= lab.last_ns.to_numpy() < int(out.ts_ns.min())
            columns = ['cat_long', 'cat_short', 'gru_long', 'gru_short']
            scaler = StandardScaler().fit(train.loc[valid, columns])
            model_fit = Ridge(alpha=100.).fit(scaler.transform(train.loc[valid, columns]), lab.loc[valid, ['h8_long', 'h8_short']])
            mat = np.column_stack([a.ev_h8_long, a.ev_h8_short, b.ev_h8_long, b.ev_h8_short])
            pred = model_fit.predict(scaler.transform(pd.DataFrame(mat, columns=columns)))
            joblib.dump(dict(model=model_fit, scaler=scaler, max_label_ns=int(lab.loc[valid, 'last_ns'].max()),
                             boundary=int(out.ts_ns.min())), OUT/'models'/f'stack_ridge_{phase}.joblib')
        else:
            av = a[['ev_h8_long', 'ev_h8_short']].to_numpy()
            bv = b[['ev_h8_long', 'ev_h8_short']].to_numpy()
            pred = (av + bv)/2
            if model == 'blend_cautious':
                pred -= abs(av-bv)/4
        out[['ev_h8_long', 'ev_h8_short']] = pred
        for name, f in [('cat', a), ('gru', b)]:
            for side in SIDES:
                out[f'{name}_{side}'] = f[f'ev_h8_{side}'].to_numpy()
    else:
        out = pd.read_parquet(OUT/'predictions'/f'{model}_{phase}.parquet')
    cache[key] = out
    return out


def signals(recipe, phase, cache):
    f = predictions(recipe['model'], phase, cache)
    s = f[META].copy()
    gate = recipe['gate']
    if gate == 'direction':
        winner = f[['p_down', 'p_flat', 'p_up']].to_numpy().argmax(1)
        s['pred_long'] = np.where(winner == 2, f.p_up - recipe['threshold'], -1.)
        s['pred_short'] = np.where(winner == 0, f.p_down - recipe['threshold'], -1.)
    else:
        values = f[[f"ev_{recipe['target']}_{side}" for side in SIDES]].to_numpy()
        preferred = values.argmax(1)
        threshold = recipe['threshold']
        if gate == 'rank_direction':
            if phase == PHASES[0]:
                return s.assign(pred_long=-1., pred_short=-1.), None
            past = [PHASES[0]] if phase == PHASES[1] else PHASES[:2]
            values_past = np.concatenate([predictions(recipe['model'], p, cache)[
                [f"ev_{recipe['target']}_{side}" for side in SIDES]].max(axis=1).to_numpy() for p in past])
            threshold = float(np.quantile(values_past, .99))
        direction = None
        if gate not in ['net', 'quantile_risk']:
            direction = predictions('cat_direction438', phase, cache).set_index('ts_ns').reindex(f.ts_ns)
        for j, side in enumerate(SIDES):
            allowed = preferred == j
            if direction is not None:
                allowed &= direction['p_up' if side == 'long' else 'p_down'].to_numpy() > .5
            if gate == 'amplitude':
                amplitude = predictions('cat_amplitude438', phase, cache).set_index('ts_ns').reindex(f.ts_ns)
                allowed &= amplitude.ev_range8.to_numpy() >= f.spread.to_numpy() + 1.2 + 1.
            if gate in ['space', 'risk']:
                ex = predictions('lgb_excursion438', phase, cache).set_index('ts_ns').reindex(f.ts_ns)
                allowed &= ex[f'q80_mfe_{side}'].to_numpy() >= 1.
                if gate == 'risk':
                    allowed &= ex[f'q80_mae_{side}'].to_numpy() <= 10.
            if gate == 'quantile_risk':
                lower = f[[f'q{q}_fixed8_{side}' for q in [10, 50, 90]]].min(axis=1).to_numpy()
                allowed &= lower > -10.
            score = values[:, j] - threshold
            s[f'pred_{side}'] = np.where(allowed, score, -1.)
    obs = f[META+['p_down', 'p_flat', 'p_up']].copy() if recipe['kind'] in ['reverse', 'factor'] else None
    if obs is not None:
        p = obs[['p_down', 'p_flat', 'p_up']].to_numpy(np.float64)
        obs[['p_down', 'p_flat', 'p_up']] = p/p.sum(axis=1, keepdims=True)
    if recipe['kind'] == 'factor':
        if 'factors' not in cache:
            meta, x, _ = load()
            cache['factors'] = (pd.Index(meta.ts_ns), x)
        ix, x = cache['factors']
        positions = ix.get_indexer(f.ts_ns)
        assert (positions >= 0).all()
        for n in ['ofi1_3s', 'weighted_imbalance', 'micro_offset', 'momentum_3s']:
            obs[n] = x[positions, FEATURES.index(n)]
    return s, obs


def evaluate(phases, chosen_only=False, available_only=False):
    books = joblib.load(ROOT/OLD['books_path'])
    rows, daily = [], []
    chosen_ids = set(read(OUT/'frozen_selection.json')['chosen_ids']) if chosen_only else set()
    recipes_all = recipes()
    for phase in phases:
        cache = {}
        for count, recipe in enumerate(recipes_all):
            if available_only and not recipe['model'].startswith(('blend_', 'stack_')):
                if not (OUT/'checkpoints'/f"{recipe['model']}_{phase}.json").exists():
                    continue
            stresses = ['base'] + (['latency500', 'extra_half_tick', 'extra_fee20'] if recipe['id'] in chosen_ids else [])
            s, obs = signals(recipe, phase, cache)
            signal_path = OUT/'signals'/f"{recipe['id']}_{phase}.parquet"
            # These inference streams allow independent execution replay without retraining.
            if recipe['id'] in chosen_ids:
                s.to_parquet(signal_path, index=False)
            for stress in stresses:
                ex, cost = scenarios(stress)
                tag = f"{recipe['id']}_{phase}_{stress}"
                check = OUT/'trades'/f'{tag}.json'
                if check.exists():
                    item = read(check)
                    record = item['record']
                    rows.append(record)
                    daily.extend(item['daily'])
                    continue
                t, audit = simulate(s, policy(recipe['horizon'], recipe['kind']), books, obs, ex, cost,
                                    resolver=factor_resolve if recipe['kind'] == 'factor' else resolve)
                csv(OUT/'trades'/f'{tag}.csv', t)
                record = dict(**recipe, phase=phase, stress=stress, tag=tag, **statistics(t, audit))
                day_records = [dict(id=recipe['id'], model=recipe['model'], phase=phase, stress=stress,
                    day=day, **statistics(t[t.trade_date.eq(day)], {})) for day in s.trade_date.unique()]
                dump(check, dict(record=record, daily=day_records, audit=audit))
                rows.append(record)
                daily.extend(day_records)
            if count % 50 == 0:
                print('REPLAY', phase, count, '/', len(recipes_all), flush=True)
    suffix = 'precompute' if available_only else 'final' if chosen_only else 'early'
    csv(OUT/f'strategy_{suffix}.csv', pd.DataFrame(rows))
    csv(OUT/f'daily_{suffix}.csv', pd.DataFrame(daily))
    return pd.DataFrame(rows)


def select(early):
    rank = early.groupby('id').agg(net=('net_cny', 'sum'), trades=('trades', 'sum'),
        dd=('mtm_drawdown', 'max'), min_day_net=('net_cny', 'min'), unresolved=('unresolved_positions', 'sum')).reset_index()
    rank['utility'] = rank.net - .25*rank.dd
    choices = []
    all_recipes = recipes()
    for version in range(1, 31):
        ids = [r['id'] for r in all_recipes if version in r['versions']]
        if not ids:
            continue
        subset = rank[rank.id.isin(ids)]
        active = subset[(subset.trades >= 3) & (subset.unresolved == 0)]
        table = active if len(active) else subset
        best = table.sort_values(['utility', 'id'], ascending=[False, True]).iloc[0]
        r = next(r for r in all_recipes if r['id'] == best.id)
        choices.append(dict(version=version, **r, early_net=float(best.net), early_trades=int(best.trades),
                            early_pass=bool(best.min_day_net > 0 and best.trades >= 3 and best.unresolved == 0)))
    selection = dict(choices=choices, chosen_ids=sorted({r['id'] for r in choices}),
                     independent_unseen=False, production_policy='cash')
    path = OUT/'frozen_selection.json'
    if path.exists():
        assert read(path) == selection
    else:
        dump(path, selection)
    csv(OUT/'early_ranking.csv', rank.sort_values('utility', ascending=False))
    print('FROZEN', len(choices), len(selection['chosen_ids']), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('phase', choices=['early', 'final'])
    p.add_argument('--precompute', action='store_true')
    args = p.parse_args()
    if args.precompute:
        assert args.phase == 'early'
        evaluate(PHASES[:2], available_only=True)
    elif args.phase == 'early':
        select(evaluate(PHASES[:2]))
    else:
        evaluate(['final'], True)
