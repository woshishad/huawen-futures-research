"""Separate direction and economic selections, using only the early folds."""
from common34 import *


def rank(scores):
    assert set(scores.phase.unique()) == set(PHASES[:2]), 'Final dates cannot select models'
    s = scores[scores.day.eq('all')]
    rows = []
    for model, g in s.groupby('model'):
        c = CONFIG_BY_ID[model]; d = g[g.target.eq('direction')]; n = g[g.target.ne('direction')]
        assert len(d) == 2 and len(n) == 4
        rows.append(dict(model=model, family=c['family'], history_seconds=c['seconds'],
            kind=c['kind'], learning_rate=c.get('lr'), rounds=c.get('rounds'),
            max_epochs=c.get('max_epochs'), baseline=c.get('baseline', False),
            accuracy=d.accuracy.mean(), logloss=d.logloss.mean(), balanced_accuracy=d.balanced_accuracy.mean(),
            rmse_bps=n.rmse_bps.mean(), baseline_rmse_bps=n.baseline_rmse_bps.mean(),
            budget=c.get('rounds', c.get('max_epochs', 300 if c['kind'] == 'cat' else 220 if c['kind'] == 'lgb' else 8))))
    return pd.DataFrame(rows)


def select(table):
    choices = []
    for family, g in table.groupby('family'):
        for role, cols, ascend in [('accuracy', ['accuracy', 'logloss', 'budget', 'model'], [False, True, True, True]),
                                   ('logloss', ['logloss', 'accuracy', 'budget', 'model'], [True, False, True, True]),
                                   ('net_rmse', ['rmse_bps', 'accuracy', 'budget', 'model'], [True, False, True, True])]:
            row = g.sort_values(cols, ascending=ascend).iloc[0]
            choices.append(dict(family=family, role=role, model=row.model, early_accuracy=row.accuracy,
                                early_logloss=row.logloss, early_rmse_bps=row.rmse_bps))
    return choices


def main():
    freeze(); frames = []
    for c in CONFIGS:
        for phase in PHASES[:2]:
            folder = prior.OUT if c.get('baseline') else OUT
            frames.append(pd.read_csv(folder / 'checkpoints' / f"{c['id']}_{phase}_scores.csv"))
    scores = pd.concat(frames, ignore_index=True); csv(OUT / 'early_scores.csv', scores)
    ranking = rank(scores); csv(OUT / 'parameter_ranking.csv', ranking.sort_values('accuracy', ascending=False))
    roles = select(ranking)
    chosen = sorted({r['model'] for r in roles} | set(CONTROLS) | {c['id'] for c in BASELINES})
    selection = dict(roles=roles, models=chosen, dates=PHASES[:2], controls=CONTROLS,
                     early_scores_hash=digest(OUT / 'early_scores.csv'), plan_hash=digest(OUT / 'plan.json'),
                     independent_unseen=False)
    p = OUT / 'model_selection.json'
    if p.exists(): assert read(p) == selection
    else: dump(p, selection)
    print('FROZEN_MODELS', selection, flush=True)


if __name__ == '__main__': main()
