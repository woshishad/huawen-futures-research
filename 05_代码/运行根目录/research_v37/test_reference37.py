"""Randomized gated entries with separate reversal probabilities and costs."""
from test37 import EconomicTests
from common37 import *
from execution37 import simulate
from reference37 import replay
from dataclasses import replace


def main():
    count = 0
    for seed in range(4):
        _, s = EconomicTests().market(seed)
        rng = np.random.default_rng(seed)
        pt = np.arange(0, 30*NS, NS//2, dtype=np.int64)
        side = np.where((pt//(4*NS)) % 2, -1, 1)
        s.update(pt=pt, probs=np.array([[.1, .1, .8] if z == 1 else [.8, .1, .1] for z in side]),
                 entry_sign=np.where(rng.random(len(pt)) > .3, side, 0), spread=np.ones(len(pt)))
        s['av'][:] = 1 if seed % 2 else 5; s['bv'][:] = 1 if seed % 2 else 5
        for spec in POLICIES.values():
            for scope in ['none', 'all', 'latest']:
                policy = dict(spec, scope=scope)
                for cap in [1, 10]:
                    for cost, latency in [(COST, .1), (replace(COST, slip_ticks=1), .5)]:
                        t, _, _, _ = simulate([s], policy, cap=cap, cost=cost, latency=latency)
                        ref = replay([s], policy, .5, cap, cost=cost, latency=latency)
                        assert len(t) == len(ref)
                        if len(t):
                            pd.testing.assert_frame_equal(ref, t[ref.columns], check_dtype=False)
                        count += 1
    print('PASS randomized independent execution comparisons', count, flush=True)


if __name__ == '__main__':
    main()
