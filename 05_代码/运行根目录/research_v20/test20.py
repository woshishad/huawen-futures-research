"""Holding-window tests cover delay, quote side, trailing causality and sessions."""

from common20 import *
from execution20 import resolve, outcomes, simulate
from types import SimpleNamespace
import unittest


class HoldingTests(unittest.TestCase):
    def fixture(self, times, prices, short=False, close=200.):
        bid = np.asarray(prices, float)
        ask = bid+.1
        if short:
            bid, ask = 200.-ask, 200.-bid
        q = pd.DataFrame(dict(ts_ns=np.rint(np.asarray(times)*1e9).astype(np.int64),
                              bid_price1=bid, ask_price1=ask, bid_volume1=10., ask_volume1=10.))
        row = SimpleNamespace(ts_ns=0, trade_date=DATES[3], session_id="s", spread=1., close_ns=int(close*1e9))
        return row, q

    def test_longer_window_can_realize_move_after_eight_seconds(self):
        row, q = self.fixture([0, .5, 8.5, 10, 10.5, 15.5], [100, 100, 100, 100.8, 100.7, 100.7])
        old = resolve(row, book_arrays(q), "long", POLICIES["hold8"])
        new = resolve(row, book_arrays(q), "long", POLICIES["hold15"])
        self.assertAlmostEqual(old["net_cny"], -580.)
        self.assertEqual(new["trigger_ns"], 10_000_000_000)
        self.assertEqual(new["exit_ns"], 10_500_000_000)
        self.assertAlmostEqual(new["net_cny"], 120.)

    def test_short_uses_bid_entry_ask_exit(self):
        row, q = self.fixture([0, .5, 8.5, 10, 10.5, 15.5], [100, 100, 100, 100.8, 100.7, 100.7], short=True)
        new = resolve(row, book_arrays(q), "short", POLICIES["hold15"])
        self.assertAlmostEqual(new["entry_price"], q.bid_price1.iloc[1]-.1)
        self.assertAlmostEqual(new["exit_price"], q.ask_price1.iloc[4]+.1)
        self.assertAlmostEqual(new["net_cny"], 120.)

    def test_trailing_uses_only_peak_observed_before_trigger(self):
        row, q = self.fixture([0, .5, 1, 2, 3, 3.5, 5, 60.5], [100, 100, 101, 101.5, 101.2, 101.1, 110, 110])
        result = resolve(row, book_arrays(q), "long", POLICIES["trail60"])
        self.assertEqual(result["trigger_ns"], 3_000_000_000)
        self.assertEqual(result["reason"], "移动止盈")
        self.assertAlmostEqual(result["net_cny"], 520.)
        changed = q.copy()
        changed.loc[changed.ts_ns > 3_500_000_000, ["bid_price1", "ask_price1"]] += 50
        self.assertEqual(result, resolve(row, book_arrays(changed), "long", POLICIES["trail60"]))

    def test_session_deadline_is_known_and_clipped(self):
        row, q = self.fixture([0, .5, 8.5, 98, 98.5, 100], [100]*6, close=100)
        result = resolve(row, book_arrays(q), "long", POLICIES["hold120"])
        self.assertEqual(result["trigger_ns"], 98_000_000_000)
        self.assertEqual(result["exit_ns"], 98_500_000_000)
        self.assertTrue(result["session_clipped"])
        self.assertEqual(result["reason"], "时段结束")

    def test_exit_gap_does_not_get_backfilled(self):
        row, q = self.fixture([0, .5, 8.5, 130], [100]*4)
        result = resolve(row, book_arrays(q), "long", POLICIES["hold30"])
        self.assertEqual(result["exit_ns"], 130_000_000_000)
        self.assertGreater(result["max_quote_gap"], 5.)

    def test_unresolved_exit_keeps_position_and_stops_replay(self):
        row, q = self.fixture([0, .5, 2, 3], [100]*4)
        scores = pd.DataFrame([vars(row), {**vars(row), "ts_ns": 2_000_000_000}])
        scores["pred_long"], scores["pred_short"] = 1., -1.
        trades, audit = simulate(scores, POLICIES["hold30"], books={"s": q})
        self.assertEqual(len(trades), 0)
        self.assertEqual(audit["unresolved_positions"], 1)
        self.assertEqual(audit["signals"], 1)

    def test_integer_nanoseconds_survive_outcome_storage(self):
        row, q = self.fixture([0, .5, 8.5], [100]*3)
        shift = 1_780_000_000_000_000_123
        q["ts_ns"] += shift
        row.ts_ns += shift
        row.close_ns += shift
        frame = pd.DataFrame([vars(row)])
        labels = outcomes(frame, {"s": q}, POLICIES["hold8"])
        self.assertEqual(int(labels.exit_ns_long.iloc[0]), shift+8_500_000_000)
        self.assertEqual(str(labels.exit_ns_long.dtype), "Int64")

    def test_historical_ranks_do_not_depend_on_later_scores(self):
        reference = pd.DataFrame(dict(ts_ns=np.arange(100)*1_000_000_000, trade_date=DATES[2], session_id="s",
                                      close_ns=1_000_000_000_000, spread=1., event_long=np.arange(100), event_short=1.))
        current = reference.iloc[:2].copy()
        current.ts_ns += 200_000_000_000
        current.event_long = [101., 1000.]
        first, info = rank_signals(current.iloc[:1], reference, "event")
        all_rows, _ = rank_signals(current, reference, "event")
        pd.testing.assert_frame_equal(first, all_rows.iloc[:1])
        self.assertGreater(first.pred_long.iloc[0], 0)
        self.assertLess(first.pred_short.iloc[0], 0)
        self.assertLess(info["last_reference_ns"], info["next_ns"])


if __name__ == "__main__":
    unittest.main()
