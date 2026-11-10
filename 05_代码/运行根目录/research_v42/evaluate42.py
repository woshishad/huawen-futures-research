"""Forward evaluation and precision-first opportunity gate selection."""
from common42 import *
from metrics42 import recognition, metrics
import argparse


def prediction(model, phase):
    return pd.read_parquet(OUT / 'predictions' / f'{model}_{phase}.parquet')


def blend_selection():
    scores = pd.concat([pd.read_csv(OUT / 'checkpoints' / f'{m}_{p}_scores.csv')
                        for m in CONFIGS for p in PHASES[:2]], ignore_index=True)
    side = scores[scores.day.eq('all') & scores.target.isin(BINARY[:2])]
    ap = side.groupby(['model', 'phase']).average_precision.mean().groupby('model').mean()
    trees = [c['id'] for c in TREE]; neural = [c['id'] for c in NEURAL]
    value = dict(tree=ap.loc[ap.index.intersection(trees)].idxmax(),
                 neural=ap.loc[ap.index.intersection(neural)].idxmax(),
                 criterion='mean long/short opportunity AP on early folds')
    path = OUT / 'blend_selection.json'
    if path.exists():
        assert read(path) == value
    else:
        dump(path, value)
    return value


def ensemble(phase, blend, meta, labels):
    a = prediction(blend['tree'], phase); b = prediction(blend['neural'], phase)
    np.testing.assert_array_equal(a.ts_ns, b.ts_ns)
    cols = PROBS + TARGETS + OPROB + ['raw_' + c for c in TARGETS + OPROB]
    a[cols] = (a[cols].to_numpy() + b[cols].to_numpy()) / 2.
    a.to_parquet(OUT / 'predictions' / f'blend_{phase}.parquet', index=False)
    bundle = joblib.load(OUT / 'models' / f"{blend['tree']}_{phase}.joblib")
    truth = labels[meta.trade_date.isin(FOLDS[phase][1])].reset_index(drop=True)
    csv(OUT / 'checkpoints' / f'blend_{phase}_scores.csv', metrics(a, truth, bundle, 'blend', phase))


def select_early(scores):
    s = scores[scores.domain.eq('all_points') & scores.day.eq('all')]
    grouped = s.groupby(['model', 'mode', 'threshold', 'vol_gate']).agg(
        precision=('precision', 'mean'), recall=('recall', 'mean'),
        min_signals=('scored_signals', 'min'), min_precision=('precision', 'min'),
        scored_signals=('scored_signals', 'sum'), hits=('true_positive', 'sum')).reset_index()
    rank = grouped[grouped['mode'].eq('entry_cost1')].sort_values(
        ['min_precision', 'precision', 'recall', 'scored_signals', 'model', 'threshold', 'vol_gate'],
        ascending=[False, False, False, False, True, False, True])
    eligible = rank[rank.min_signals.ge(20) & rank.min_precision.ge(.60)]
    official = eligible.iloc[0].to_dict() if len(eligible) else None
    active = rank[rank.min_signals.ge(1)]
    # This fallback is diagnostic only; it never relaxes the CNY120 floor.
    fallback = rank[(rank.model == 'cat_top96') & np.isclose(rank.threshold, .5)
                    & np.isclose(rank.vol_gate, 1.)]
    diagnostic = official or (active.iloc[0].to_dict() if len(active) else fallback.iloc[0].to_dict())
    value = dict(roles=dict(entry_cost1=official, diagnostic_cost1=diagnostic),
        recognition_qualified=official is not None,
        criterion='minimum20 known signals/day and60pct chosen-side precision each early day; else diagnostic only',
        early_hash=digest(OUT/'recognition_early.csv'))
    path = OUT/'selection.json'
    if path.exists():
        assert read(path) == value
    else:
        dump(path, value)
    csv(OUT/'early_ranking.csv', rank)
    return value


def frozen_scores(scores, selection):
    """Apply early choices without choosing again on the final dates."""
    pieces = []
    for role, selected in selection['roles'].items():
        if selected is None:
            continue
        # 'mode' is also a DataFrame method; attribute access silently selects
        # no rows instead of looking up the score column.
        mask = ((scores['model'] == selected['model']) &
                (scores['mode'] == selected['mode']) &
                np.isclose(scores['threshold'], selected['threshold']) &
                np.isclose(scores['vol_gate'], selected['vol_gate']))
        g = scores.loc[mask].copy()
        if g.empty:
            raise ValueError(f'Frozen selection {role} has no matching scores')
        if g.duplicated(['phase', 'domain', 'day']).any():
            raise ValueError(f'Frozen selection {role} has duplicate score rows')
        g.insert(0, 'role', role)
        pieces.append(g)
    if pieces:
        return pd.concat(pieces, ignore_index=True)
    return pd.DataFrame(columns=['role', *scores.columns])


def main(phase):
    freeze(); meta, labels, _, _ = load()
    blend = blend_selection() if phase == 'early' else read(OUT / 'blend_selection.json')
    rows = []
    for ph in (PHASES[:2] if phase == 'early' else ['final']):
        ensemble(ph, blend, meta, labels)
        truth = labels[meta.trade_date.isin(FOLDS[ph][1])].reset_index(drop=True)
        for model in [*CONFIGS, 'blend']:
            rows.append(recognition(prediction(model, ph), truth, model, ph))
            print('SCORED', model, ph, flush=True)
    scores = pd.concat(rows, ignore_index=True); csv(OUT / f'recognition_{phase}.csv', scores)
    if phase == 'early':
        print('SELECTION', select_early(scores), flush=True)
    else:
        chosen = frozen_scores(scores, read(OUT / 'selection.json'))
        csv(OUT / 'selected_final.csv', chosen)
        if len(chosen): print(chosen[chosen.day.eq('all') & chosen.domain.eq('all_points')].to_string(index=False), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('phase', choices=['early', 'final'])
    main(p.parse_args().phase)
