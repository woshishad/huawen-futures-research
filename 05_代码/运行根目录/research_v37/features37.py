"""Materialize the existing new-cost causal factors before reading new labels."""
from common37 import *


def main():
    freeze()
    meta = pd.read_parquet(v33.OUT / 'metadata.parquet')
    factors = np.load(v33.OUT / 'full_factors.npy', mmap_mode='r')
    x = np.asarray(factors[meta.factor_row.to_numpy()], dtype=np.float32)
    assert x.shape == (len(meta), 438) and np.isfinite(x).all()
    meta.to_parquet(OUT / 'metadata.parquet', index=False)
    np.save(OUT / 'factors.npy', x)
    csv(OUT / 'feature_catalog.csv', pd.DataFrame(dict(index=np.arange(438), feature=FEATURES)))
    dump(OUT / 'features_ready.json', dict(rows=len(meta), features=438,
         provenance='v33 causal full438 snapshots,36cost columns already updated',
         files={n: digest(OUT / n) for n in ['metadata.parquet', 'factors.npy']}))
    print('FEATURES_READY', x.shape, flush=True)


if __name__ == '__main__':
    main()
