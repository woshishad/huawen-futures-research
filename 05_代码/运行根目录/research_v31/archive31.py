"""Catalogue every saved prediction; common-policy replay is not a model refit."""
from common31 import *
import pyarrow.parquet as pq


def variants(frame):
    cols = set(frame)
    if {'pred_long', 'pred_short'} <= cols:
        yield 'net', 'pred_long', 'pred_short', 8, 0.
    elif {'long_score', 'short_score'} <= cols:
        edge = np.allclose(frame.long_score + frame.short_score, 0., atol=1e-7)
        h = int(frame.horizon.iloc[0]) if 'horizon' in frame else 8
        yield 'direction_edge' if edge else 'net', 'long_score', 'short_score', h, .2 if edge else 0.
    elif {'mean_long', 'mean_short'} <= cols:
        yield 'mean', 'mean_long', 'mean_short', 8, 0.
    elif {'p_up', 'p_down'} <= cols:
        yield 'direction', 'p_up', 'p_down', 8, .5
    for h in [5, 8, 10, 30, 60, 120]:
        for pattern in ['pred_{h}_{s}', 'net_{h}_{s}', 'ev_h{h}_{s}', 'ev_{s}{h}']:
            long, short = [pattern.format(h=h, s=s) for s in SIDES]
            if long in cols and short in cols:
                yield pattern.format(h=h, s='both'), long, short, h, 0.


def main():
    freeze()
    meta = pd.concat([
        pd.read_parquet(ROOT / 'output_v2/research_dataset.parquet', columns=META),
        pd.read_parquet(ROOT / 'output_v15/metadata.parquet', columns=META),
    ], ignore_index=True).drop_duplicates('ts_ns').set_index('ts_ns')
    books = joblib.load(ROOT / OLD['books_path'])
    inventory, results = [], []
    for folder in sorted((WORKSPACE / '04_实验结果').iterdir()):
        if not folder.is_dir() or folder == OUT:
            continue
        paths = sorted(p for p in folder.rglob('*.parquet') if
                       any(s in p.parts for s in ['predictions', 'signals', 'adjusted']))
        for path in paths:
            relative = str(path.relative_to(WORKSPACE))
            tag = identifier(relative)
            checkpoint = OUT / 'archive' / f'{tag}.json'
            if checkpoint.exists():
                saved = read(checkpoint)
                assert saved['input_hash'] == digest(path)
                inventory.append(saved['inventory'])
                results.extend(saved['results'])
                continue
            frame = pd.read_parquet(path)
            inv = dict(version=folder.name, file=relative, total_rows=len(frame),
                       columns='|'.join(frame.columns), status='auxiliary_prediction', replays=0)
            records = []
            if 'ts_ns' in frame and 'trade_date' in frame:
                f = frame[frame.trade_date.isin(DATES[4:])].copy().reset_index(drop=True)
                inv['final_rows'] = len(f)
                if not len(f):
                    inv['status'] = 'early_prediction_catalogued'
                else:
                    if set(META) <= set(f):
                        base = f[META].copy()
                    else:
                        missing = ~f.ts_ns.isin(meta.index)
                        if missing.any():
                            raise ValueError(f'{path}: {int(missing.sum())} missing metadata rows')
                        base = meta.loc[f.ts_ns].reset_index()
                    assert base.ts_ns.is_unique
                    for name, long, short, h, threshold in variants(f):
                        signal = base.copy()
                        signal['pred_long'] = f[long].to_numpy() - threshold
                        signal['pred_short'] = f[short].to_numpy() - threshold
                        if not np.isfinite(signal[['pred_long', 'pred_short']]).all().all():
                            raise ValueError(f'{path}: nonfinite inference')
                        # Sparse positive signals retain their timing. We do not add
                        # cost differences to predictions trained on old targets.
                        for kind in ['fixed', 'protected']:
                            pid = f'{tag}_{identifier(name)}_{kind}'
                            p = policy(h, kind)
                            t, audit = simulate(signal, p, books)
                            csv(OUT / 'archive' / f'{pid}_trades.csv', t)
                            records.append(dict(version=folder.name, source=relative, tag=pid,
                                score=name, horizon=h, policy=kind, threshold=threshold,
                                interpretation='frozen_prediction_common_execution', **statistics(t, audit)))
                    if not records and {'direction', 'eligible'} <= set(f):
                        s = base.copy()
                        for side, sign in [('long', 1), ('short', -1)]:
                            s[f'pred_{side}'] = np.where(f.eligible & f.direction.eq(sign), 1., -1.)
                        t, audit = simulate(s, policy(8), books)
                        csv(OUT / 'archive' / f'{tag}_strategy_trades.csv', t)
                        records.append(dict(version=folder.name, source=relative, tag=f'{tag}_strategy',
                            score='frozen_rule', horizon=8, policy='protected', threshold=0.,
                            interpretation='frozen_prediction_common_execution', **statistics(t, audit)))
                    if records:
                        inv['status'] = 'replayed_common_execution'
                        inv['replays'] = len(records)
            inventory.append(inv)
            results.extend(records)
            dump(checkpoint, dict(input_hash=digest(path), inventory=inv, results=records))
        print('ARCHIVE', folder.name, len(paths), 'cumulative replays', len(results), flush=True)
    csv(OUT / 'archive_inventory.csv', pd.DataFrame(inventory))
    csv(OUT / 'archive_results.csv', pd.DataFrame(results))
    dump(OUT / 'archive_complete.json', dict(prediction_files=len(inventory), replays=len(results),
         note='Common execution comparison; early predictions and auxiliary forecasts separately catalogued. No claim that all historical hyperparameter checkpoints were retrained.'))


if __name__ == '__main__':
    main()
