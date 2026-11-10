"""Compare two execution implementations on reproducible synthetic markets."""
from test36 import fixture, UP, DOWN, FLAT
from common36 import POLICIES, np, pd
from execution36 import simulate
from reference36 import replay


def main():
    count = 0
    for seed in range(5):
        rng = np.random.default_rng(seed)
        signals = [(i*.5, [UP, DOWN, FLAT][int(rng.integers(3))]) for i in range(60)]
        sessions, _, _ = fixture(signals, depth=1 if seed % 2 else 5)
        drift = np.r_[0, rng.integers(-2, 3, len(sessions[0]['qt'])-1)].cumsum()
        sessions[0]['bid'] += drift
        sessions[0]['ask'] += drift
        for name, policy in POLICIES.items():
            for cap in [1, 10]:
                trades, _, _, _ = simulate(sessions, policy, cap=cap)
                reference = replay(sessions, policy, .5, cap)
                assert len(trades) == len(reference), (seed, name, cap)
                if len(trades):
                    pd.testing.assert_frame_equal(reference, trades[reference.columns], check_dtype=False)
                count += 1
    print('PASS independent randomized comparisons', count, flush=True)


if __name__ == '__main__':
    main()
