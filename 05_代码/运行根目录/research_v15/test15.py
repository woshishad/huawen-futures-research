"""核验完整438因子沿时间展开，包括过去时点取值和缺行处理。"""

from common15 import *
from sequence15 import metadata, FactorWindows, training_rows
from unittest import TestCase, main


def fixture(n=301, interval_ns=500_000_000):
    """每个因子每条历史记录都有不同数值，可检测误用当前向量广播。"""
    t = np.arange(n, dtype=np.int64) * interval_ns
    data = pd.DataFrame(dict(ts_ns=t, trade_date="2026-06-15", session_id="test",
                             close_ns=10**13, spread=1.))
    stream = pd.DataFrame(dict(ts_ns=t, block_id=0, gap_seconds=interval_ns / 1e9))
    values = (np.arange(n)[:, None] * 1000 + np.arange(438)[None, :]).astype(np.float32)
    return data, stream, values


class FullFactorTests(TestCase):
    """测试目标是每条快照全因子，而不只是盘口原始字段或当前因子。"""

    def test_dimensions(self):
        d, s, v = fixture()
        b = FactorWindows(metadata(d, s), v)
        self.assertEqual([b.width(sec) for sec in CAPACITY], [441, 56448, 112896])

    def test_every_factor_every_timestamp(self):
        d, s, v = fixture()
        b = FactorWindows(metadata(d, s), v)
        for sec, first in ((60, 120), (120, 0)):
            x = b.matrix([240], sec).reshape(CAPACITY[sec], -1)
            n = 241 - first
            np.testing.assert_array_equal(x[:n, :438], v[first:241][::-1])
            self.assertEqual(x[:, -1].sum(), n)
            self.assertTrue((x[n:] == 0).all())

    def test_current_only(self):
        d, s, v = fixture()
        b = FactorWindows(metadata(d, s), v)
        np.testing.assert_array_equal(b.matrix([240], 0)[0, :438], v[240])

    def test_current_not_broadcast_into_history(self):
        d, s, v = fixture()
        b = FactorWindows(metadata(d, s), v)
        x = b.matrix([240], 120).reshape(256, -1)
        self.assertEqual(x[240, 437], 437)
        self.assertEqual(x[0, 437], 240437)

    def test_history_missing_rejected(self):
        d, s, v = fixture()
        keep = np.arange(len(d)) != 100
        b = FactorWindows(metadata(d[keep], s), v[keep])
        row = np.flatnonzero(b.times == 120_000_000_000)[0]
        self.assertFalse(b.indices[120][3][row])
        with self.assertRaises(AssertionError):
            b.matrix([row], 120)

    def test_block_reset_rejected(self):
        d, s, v = fixture()
        s.loc[100:, "block_id"] = 1
        b = FactorWindows(metadata(d, s), v)
        self.assertFalse(b.indices[120][3][240])

    def test_no_future_factor_reads(self):
        d, s, v = fixture()
        b = FactorWindows(metadata(d, s), v)
        before = b.matrix([240], 120)
        v[241:] *= -500
        np.testing.assert_array_equal(before, b.matrix([240], 120))

    def test_future_suffix_deletion(self):
        d, s, v = fixture()
        b = FactorWindows(metadata(d, s), v)
        prefix = FactorWindows(metadata(d.iloc[:241], s.iloc[:241]), v[:241])
        np.testing.assert_array_equal(b.matrix([240], 120), prefix.matrix([240], 120))

    def test_actual_time_ages(self):
        d, s, v = fixture()
        d.loc[100:, "ts_ns"] += 123_456_789
        s.ts_ns = d.ts_ns
        b = FactorWindows(metadata(d, s), v)
        x = b.matrix([240], 60).reshape(128, -1)
        n = int(x[:, -1].sum())
        expected = ((b.times[240] - b.times[240 - np.arange(n)]) / 1e9).astype(np.float32)
        np.testing.assert_array_equal(x[:n, -3], expected)

    def test_overflow_not_truncated(self):
        d, s, v = fixture(1301, 100_000_000)
        b = FactorWindows(metadata(d, s), v)
        self.assertFalse(b.indices[120][3][1200])

    def test_large_batch_rejected(self):
        d, s, v = fixture()
        b = FactorWindows(metadata(d, s), v)
        with self.assertRaises(MemoryError):
            b.matrix(np.full(2000, 240), 120)

    def test_training_boundary(self):
        d, s, v = fixture()
        m = metadata(d, s)
        lab = pd.DataFrame(dict(net_long=0., net_short=0., exit_long=d.ts_ns + 8_000_000_000,
                                exit_short=d.ts_ns + 8_000_000_000))
        r = training_rows(m, lab, np.ones(len(m), bool), ["2026-06-15"], 20_000_000_000)
        np.testing.assert_array_equal(r, [0, 16])


if __name__ == "__main__":
    main()
