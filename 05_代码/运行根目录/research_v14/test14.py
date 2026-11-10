"""完整快照窗口的边界、因果性、容量和训练取样测试。"""

from sequence14 import *
from unittest import TestCase, main
from unittest.mock import patch


def fixture(n=301):
    """构造每0.5秒一条的有效行情，避免测试依赖实际盈利标签。"""
    d = pd.DataFrame({name: np.arange(n, dtype=float) + 1000 for name in RAW})
    d["ts_ns"] = np.arange(n, dtype=np.int64) * 500_000_000
    d["trade_date"] = "2026-06-15"
    d["session_id"], d["session_name"] = "test", "夜盘"
    d["feature_valid"] = True
    d["clock_offset_ms"], d["market_clock_missing"] = 0., False
    return d


class SequenceTests(TestCase):
    """逐条输入必须可还原，不能通过截短或拼接休市满足长窗口。"""

    def test_inclusive_bounds(self):
        s = indexed_stream(fixture())
        a, b, n, ok = window_index(s, [120_000_000_000], 120)
        self.assertEqual((a[0], b[0], n[0], ok[0]), (0, 240, 241, True))

    def test_partial_history_rejected(self):
        s = indexed_stream(fixture())
        self.assertFalse(window_index(s, [119_500_000_000], 120)[3][0])

    def test_invalid_breaks_history(self):
        d = fixture()
        d.loc[100, "feature_valid"] = False
        self.assertFalse(window_index(indexed_stream(d), [120_000_000_000], 120)[3][0])

    def test_gap_breaks_history(self):
        d = fixture()
        d.loc[100:, "ts_ns"] += 10_000_000_000
        self.assertFalse(window_index(indexed_stream(d), [130_000_000_000], 120)[3][0])

    def test_counter_reset_breaks_history(self):
        d = fixture()
        d.loc[100:, "trade_volume"] -= 1000
        self.assertFalse(window_index(indexed_stream(d), [120_000_000_000], 120)[3][0])

    def test_session_breaks_history(self):
        d = fixture()
        d.loc[100:, "session_id"] = "next"
        self.assertFalse(window_index(indexed_stream(d), [120_000_000_000], 120)[3][0])

    def test_overflow_rejected(self):
        d = fixture(1301)
        d["ts_ns"] = np.arange(len(d), dtype=np.int64) * 100_000_000
        self.assertFalse(window_index(indexed_stream(d), [120_000_000_000], 120)[3][0])

    @patch("sequence14.current_features", return_value=["context"])
    def test_full_window_reconstruction_and_padding(self, _):
        s = indexed_stream(fixture())
        data = pd.DataFrame({"ts_ns": [120_000_000_000], "context": [7.]})
        b = MatrixBuilder(s, data)
        x = b.matrix([0], 120)[0]
        seq = x[:CAPACITY[120] * len(CHANNELS)].reshape(CAPACITY[120], -1)
        self.assertEqual(seq[:, -1].sum(), 241)
        np.testing.assert_array_equal(seq[:241, RAW.index("bid_volume5")], s.bid_volume5.iloc[:241].to_numpy()[::-1])
        np.testing.assert_array_equal(seq[:241, RAW.index("trade_volume")], np.arange(0, -241, -1))
        np.testing.assert_array_equal(seq[:241, len(RAW)], np.arange(241) * .5)
        self.assertTrue((seq[241:] == 0).all())

    @patch("sequence14.current_features", return_value=["context"])
    def test_future_perturbation(self, _):
        d = fixture()
        data = pd.DataFrame({"ts_ns": [120_000_000_000], "context": [7.]})
        expected = MatrixBuilder(indexed_stream(d), data).matrix([0], 120)
        d.loc[d.ts_ns > 120_000_000_000, RAW] *= 50
        actual = MatrixBuilder(indexed_stream(d), data).matrix([0], 120)
        np.testing.assert_array_equal(expected, actual)
        prefix = MatrixBuilder(indexed_stream(d[d.ts_ns <= 120_000_000_000]), data).matrix([0], 120)
        np.testing.assert_array_equal(expected, prefix)

    def test_training_boundary_and_buckets(self):
        d = fixture(40)
        d["spread"], d["close_ns"] = 1., 10**12
        labels = pd.DataFrame({"net_long": np.zeros(len(d)), "net_short": np.zeros(len(d)),
                               "exit_long": d.ts_ns + 8_000_000_000, "exit_short": d.ts_ns + 8_000_000_000})
        rows = training_rows(d, labels, np.ones(len(d), bool), ["2026-06-15"], 20_000_000_000)
        np.testing.assert_array_equal(rows, [0, 4, 8, 12, 16])

    def test_no_forbidden_fields(self):
        self.assertFalse(set(RAW) & {"close_price", "settlement_price", "persist_timestamp_ns", "seq"})
        self.assertEqual(len(set(RAW)), 32)


if __name__ == "__main__":
    main()
