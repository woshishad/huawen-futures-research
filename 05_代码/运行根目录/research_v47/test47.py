"""Behavior tests for v47 causal rule gates and one-lot execution."""
import inspect
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from common47 import NS, PRED, RULE_FEATURES, recipe, rule_frame
from execution47 import prepare_sessions, simulate


def signal_frame(bid_ticks, valid_until=None, step=.05):
    """Small quote-aligned prediction fixture; prices are on the 0.1 tick grid."""
    n = len(bid_ticks)
    qt = np.arange(n, dtype=np.int64) * int(step * NS)
    bid_ticks = np.asarray(bid_ticks, dtype=int)
    ask_ticks = bid_ticks + 1
    books = {
        "2026-06-23_test": pd.DataFrame({
            "ts_ns": qt,
            "bid_price1": bid_ticks * .1,
            "ask_price1": ask_ticks * .1,
            "bid_volume1": np.full(n, 20.),
            "ask_volume1": np.full(n, 20.),
        })
    }
    active = np.ones(n, dtype=bool) if valid_until is None else np.arange(n) < valid_until
    f = pd.DataFrame({
        "ts_ns": qt,
        "trade_date": "2026-06-23",
        "session_id": "2026-06-23_test",
        "close_ns": 100 * NS,
        "p_down": np.where(active, .05, .9),
        "p_flat": np.full(n, .05),
        "p_up": np.where(active, .9, .05),
        "p_cost_short": np.full(n, .05),
        "p_cost_long": np.where(active, .9, .05),
        "return10_bps": np.zeros(n),
        "max_up10_bps": np.zeros(n),
        "max_down10_bps": np.zeros(n),
        "rv10_bps": np.zeros(n),
        "model_sign": np.where(active, 1, 0).astype(np.int8),
        "rule_hard": active.astype(np.int8),
        "rule_vote3": active.astype(np.int8),
        "rule_votes": np.where(active, 5, 0).astype(np.int8),
    })
    return f, books


class Tests(unittest.TestCase):
    def test_zero_factor_is_neutral_and_future_suffix_is_ignored(self):
        x = np.zeros((4, 515), dtype=float)
        cols = list(RULE_FEATURES.values())
        x[1, cols] = [1., 0., -1., 1., 0.]
        f = pd.DataFrame({
            "label_row": [1], "p_down": [.05], "p_flat": [.05], "p_up": [.9],
        })
        with patch("common47.np.load", return_value=x):
            a = rule_frame(f)
        self.assertEqual(int(a.rule_votes.iloc[0]), 2)
        self.assertEqual(int(a.rule_active.iloc[0]), 3)
        self.assertFalse(bool(a.rule_hard.iloc[0]))
        self.assertFalse(bool(a.rule_vote3.iloc[0]))

        # Changing rows after the decision timestamp cannot change its rule.
        x[2:, cols] = 10000.
        with patch("common47.np.load", return_value=x):
            b = rule_frame(f)
        pd.testing.assert_frame_equal(a, b)

    def test_rule_code_does_not_read_future_labels(self):
        source = inspect.getsource(rule_frame)
        self.assertNotIn("labels.parquet", source)
        self.assertIn("frame.label_row", source)
        self.assertIn("V44_FEATURES", source)

    def test_long_entry_uses_ask_and_delayed_take_profit_exit_uses_bid(self):
        # The bid jumps enough to trigger TP, then falls before the delayed exit.
        f, books = signal_frame([5000, 5000, 5005, 4999], step=.1)
        cfg = recipe("fixture", "none", .5, .275, "matched60")
        trades, stats, _, _, orders = simulate(
            prepare_sessions(f, books), cfg, latency=.1, trace=True
        )
        self.assertEqual(len(trades), 1)
        t = trades.iloc[0]
        self.assertEqual(int(t.entry_ticks), 5001)  # ask at the delayed fill
        self.assertEqual(int(t.exit_ticks), 4999)   # bid at the delayed close
        self.assertEqual(t.exit_reason, "take_profit")
        self.assertEqual(t.net_cny, -320.)
        self.assertGreater(int(t.exit_ns), int(orders.loc[orders.kind.eq("exit_submit"), "ts_ns"].iloc[0]))
        self.assertEqual(t.fee_cny, 20.)
        self.assertEqual(t.slippage_cny, 100.)
        self.assertNotIn("mid_price", trades.columns)
        self.assertEqual(stats["unresolved"], 0)

    def test_pending_and_active_capacity_is_ten_and_every_order_is_one_lot(self):
        n = 120
        bids = np.r_[np.full(35, 5000), np.full(n - 35, 5005)]
        f, books = signal_frame(bids, valid_until=20)
        cfg = recipe("capacity_fixture", "none", .5, .275, "matched60")
        cfg.update(spacing=0, daily_cap=15, cap=10)
        trades, stats, _, curve, orders = simulate(
            prepare_sessions(f, books), cfg, latency=.5, trace=True
        )
        self.assertEqual(stats["unresolved"], 0)
        self.assertEqual(stats["max_reserved_lots"], 10)
        self.assertTrue((curve.positions + curve.pending <= 10).all())
        self.assertTrue((orders.lots == 1).all())
        self.assertTrue((orders.kind.isin({
            "entry_submit", "entry_fill", "entry_cancel_timeout", "entry_cancel_quote",
            "entry_cancel_session", "entry_cancel_daystop", "exit_submit", "exit_fill",
        })).all())
        self.assertGreaterEqual(len(trades), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
