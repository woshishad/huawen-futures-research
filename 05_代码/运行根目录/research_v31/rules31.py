"""Re-evaluate original rules and rediscover opportunity conditions on past days."""
from common31 import *
from rules13 import directions, RULES
from scipy.stats import rankdata
import argparse


def discover(meta, x, labels):
    path = OUT/'rule_selection.json'
    if path.exists():
        return read(path)
    train, _, _ = split(meta, labels, PHASES[0], 8, ['h8_long', 'h8_short'])
    values = np.asarray(x[train], float)
    rows = []
    for side in SIDES:
        event = labels[f'h8_{side}'].iloc[train].to_numpy() > 0
        base = event.mean()
        for j, name in enumerate(FEATURES):
            for sense, q in [('high', .8), ('low', .2)]:
                threshold = float(np.quantile(values[:, j], q))
                mask = values[:, j] >= threshold if sense == 'high' else values[:, j] <= threshold
                if mask.sum() < 100 or mask.mean() > .5:
                    continue
                hits = int((event & mask).sum())
                # Beta shrinkage toward the training base rate avoids tiny bins.
                rate = (hits + 100 * base)/(int(mask.sum()) + 100)
                rows.append(dict(side=side, factor=name, direction=sense, threshold=threshold,
                                 train_samples=int(mask.sum()), train_hits=hits, lift=float(rate/base)))
    rank = pd.DataFrame(rows).sort_values(['lift', 'factor'], ascending=[False, True])
    selected = []
    for side in SIDES:
        g = rank[rank.side.eq(side)].drop_duplicates('factor').head(8)
        for i, r in enumerate(g.to_dict('records')):
            selected.append(dict(id=f'new_{side}_{i:02d}', side=side, conditions=[r], origin='train15_16_new_cost'))
        selected.append(dict(id=f'new_{side}_top2', side=side, conditions=g.head(2).to_dict('records'), origin='train15_16_new_cost'))
    old = read(WORKSPACE/'04_实验结果/v17_盈利机会画像/规则条件.json')['rules']
    selected += [dict(r, id='old_'+r['id'], origin='historical_frozen_condition') for r in old]
    result = dict(rules=selected, train_days=DATES[:2], training_last_ns=int(meta.ts_ns.iloc[train].max()),
                  labels_last_ns=int(labels.last_ns.iloc[train].max()), independent_unseen=False)
    csv(OUT/'rule_train_profile.csv', rank)
    dump(path, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['early', 'final'])
    args = parser.parse_args()
    freeze()
    meta, x, labels = load()
    chosen = discover(meta, x, labels)
    raw = pd.read_parquet(ROOT/'output_v13/data.parquet').set_index('ts_ns').loc[meta.ts_ns].reset_index()
    for j, n in enumerate(FEATURES):
        raw[n] = x[:, j]
    rule_signals = directions(raw)
    templates = [(name, 'v13', np.asarray(signs)) for name, signs in rule_signals.items()]
    for r in chosen['rules']:
        mask = np.ones(len(meta), bool)
        for c in r['conditions']:
            values = x[:, FEATURES.index(c['factor'])]
            mask &= values >= c['threshold'] if c['direction'] == 'high' else values <= c['threshold']
        templates.append((r['id'], 'v17', np.where(mask, 1 if r['side'] == 'long' else -1, 0)))
    del raw
    books = joblib.load(ROOT/OLD['books_path'])
    results, profiles = [], []
    phases = PHASES[:2] if args.phase == 'early' else ['final']
    selection_file = OUT/'rule_frozen_selection.json'
    if args.phase == 'final':
        assert selection_file.exists()
    for phase in phases:
        _, dates = FOLDS[phase]
        use = meta.trade_date.isin(dates).to_numpy()
        for name, version, sign in templates:
            s = meta.loc[use, META].copy()
            s['pred_long'] = np.where(sign[use] == 1, 1., -1.)
            s['pred_short'] = np.where(sign[use] == -1, 1., -1.)
            for h in [8, 60]:
                tag = f'rule_{name}_h{h}_{phase}'
                t, audit = simulate(s, policy(h), books)
                csv(OUT/'trades'/f'{tag}.csv', t)
                results.append(dict(rule=name, version=version, horizon=h, phase=phase, tag=tag, **statistics(t, audit)))
            for side, v in [('long', 1), ('short', -1)]:
                selected = use & (sign == v)
                y = labels.loc[selected, f'h8_{side}'].dropna()
                baseline = labels.loc[use, f'h8_{side}'].dropna()
                profiles.append(dict(rule=name, version=version, side=side, phase=phase, samples=len(y),
                    opportunity_rate=float((y>0).mean()) if len(y) else None,
                    baseline_rate=float((baseline>0).mean()), mean_net_ticks=float(y.mean()) if len(y) else None))
        print('RULE REPLAY', phase, len(templates), flush=True)
    result = pd.DataFrame(results)
    csv(OUT/f'rule_results_{args.phase}.csv', result)
    csv(OUT/f'rule_opportunities_{args.phase}.csv', pd.DataFrame(profiles))
    if args.phase == 'early':
        rank = result.groupby(['rule', 'version', 'horizon'], as_index=False).agg(net=('net_cny', 'sum'),
              trades=('trades', 'sum'), dd=('mtm_drawdown', 'max'), min_day_net=('net_cny', 'min'))
        rank['utility'] = rank.net - .25*rank.dd
        choices = []
        for version in ['v13', 'v17']:
            g = rank[rank.version.eq(version)]
            active = g[g.trades >= 3]
            r = (active if len(active) else g).sort_values(['utility', 'rule'], ascending=[False, True]).iloc[0]
            choices.append(dict(r.to_dict(), early_pass=bool(r.min_day_net > 0)))
        dump(selection_file, dict(choices=choices, independent_unseen=False))


if __name__ == '__main__':
    main()
