"""Preserve and correct the one-tick factor-exit comparison after audit."""
from common31 import *
import argparse
import shutil

BACKUP = OUT/'corrections/factor_pullback'


def snapshot():
    from evaluate31 import recipes
    BACKUP.mkdir(parents=True, exist_ok=True)
    paths = [Path(__file__).with_name('execution31.py')]
    paths += [OUT/name for name in ['strategy_early.csv', 'strategy_final.csv',
        'daily_early.csv', 'daily_final.csv', 'strategy_precompute.csv', 'daily_precompute.csv',
        'early_ranking.csv', 'frozen_selection.json', 'selection_hash.json']]
    for recipe in recipes():
        if recipe['kind'] == 'factor':
            paths.extend((OUT/'trades').glob(f"{recipe['id']}_*"))
    hashes = {}
    for path in paths:
        if not path.exists():
            continue
        target = BACKUP/path.name
        if not target.exists():
            shutil.copy2(path, target)
        assert digest(path) == digest(target), path
        hashes[str(path.relative_to(WORKSPACE))] = digest(path)
    dump(BACKUP/'before.json', hashes)


def correct():
    from evaluate31 import recipes, signals, select
    from execution31 import factor_resolve
    before = read(BACKUP/'before.json')
    frozen = read(OUT/'evaluation_plan.json')['code']['execution31.py']
    assert digest(BACKUP/'execution31.py') == frozen
    books = joblib.load(ROOT/OLD['books_path'])
    affected, changes, daily = [], [], []
    for phase in PHASES:
        cache = {}
        for recipe in recipes():
            if recipe['kind'] != 'factor':
                continue
            s, obs = signals(recipe, phase, cache)
            tag = f"{recipe['id']}_{phase}_base"
            old = read(BACKUP/f'{tag}.json')
            trades, audit = simulate(s, policy(recipe['horizon'], recipe['kind']), books,
                                    obs, EX, COST, resolver=factor_resolve)
            record = dict(**recipe, phase=phase, stress='base', tag=tag, **statistics(trades, audit))
            days = [dict(id=recipe['id'], model=recipe['model'], phase=phase, stress='base',
                         day=day, **statistics(trades[trades.trade_date.eq(day)], {}))
                    for day in s.trade_date.unique()]
            csv(OUT/'trades'/f'{tag}.csv', trades)
            dump(OUT/'trades'/f'{tag}.json', dict(record=record, daily=days, audit=audit))
            affected.append(record)
            daily.extend(days)
            changes.append(dict(tag=tag, old_trades=old['record']['trades'], new_trades=len(trades),
                old_net=old['record']['net_cny'], new_net=record['net_cny']))
            print('CORRECTED', changes[-1], flush=True)
    affected, daily = pd.DataFrame(affected), pd.DataFrame(daily)
    for suffix in ['early', 'final', 'precompute']:
        path = OUT/f'strategy_{suffix}.csv'
        if not path.exists():
            continue
        table = pd.read_csv(path).set_index('tag')
        patch = affected.set_index('tag')
        common = table.index.intersection(patch.index)
        for col in table.columns.intersection(patch.columns).difference(['versions']):
            table.loc[common, col] = patch.loc[common, col]
        csv(path, table.reset_index())
        path = OUT/f'daily_{suffix}.csv'
        table = pd.read_csv(path)
        keys = ['id', 'phase', 'stress', 'day']
        table, patch = table.set_index(keys), daily.set_index(keys)
        common = table.index.intersection(patch.index)
        for col in table.columns.intersection(patch.columns):
            table.loc[common, col] = patch.loc[common, col]
        csv(path, table.reset_index())
    select(pd.read_csv(OUT/'strategy_early.csv'))
    assert digest(OUT/'frozen_selection.json') == read(OUT/'selection_hash.json')['sha256']
    csv(BACKUP/'changes.csv', pd.DataFrame(changes))
    dump(OUT/'implementation_correction.json', dict(
        reason='Floating subtraction in tick units missed exactly one tick of profit pullback; compare cash amounts instead.',
        source='execution31.py', before_sha256=frozen,
        after_sha256=digest(Path(__file__).with_name('execution31.py')),
        affected_replays=len(changes), changed_result_rows=sum(r['old_trades'] != r['new_trades'] or r['old_net'] != r['new_net'] for r in changes),
        selection_recomputed_from_early_only=True, selection_unchanged=True,
        backup=str(BACKUP.relative_to(WORKSPACE)), original_files=before))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['snapshot', 'correct'])
    args = parser.parse_args()
    snapshot() if args.action == 'snapshot' else correct()
