"""第八版因果性、训练边界、费用与多空执行回归测试。"""

import sys
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import experiment as exp
from signal_audit import decompose
from common import Fees, Execution, TICK_VALUE
from market import executable_labels


class FactorTests(unittest.TestCase):
    """用历史真实片段验证因子前缀和训练选择，不向未来借统计量。"""

    @classmethod
    def setUpClass(cls):
        cls.data = pd.read_parquet(exp.ROOT / "output_v7/dataset.parquet").iloc[:1600].copy()

    def test_count_finite_prefix(self):
        full, dictionary = exp.expand(self.data)
        prefix, _ = exp.expand(self.data.iloc[:1000])
        names = [r["因子"] for r in dictionary]
        self.assertEqual(len(names), 42)
        self.assertTrue(np.isfinite(full[names]).all().all())
        pd.testing.assert_frame_equal(full.loc[:999, names], prefix[names])

    def test_targets_do_not_change_factors(self):
        other = self.data.copy()
        other.loc[:, [c for c in other if c.startswith("target_") and c.endswith(("long", "short"))]] = 1e10
        before, dictionary = exp.expand(self.data)
        after, _ = exp.expand(other)
        names = [r["因子"] for r in dictionary]
        pd.testing.assert_frame_equal(before[names], after[names])

    def test_context_reset(self):
        data = self.data.copy()
        data.loc[800:, "context_id"] = "新的连续片段"
        values, _ = exp.expand(data)
        self.assertTrue((values.filter(regex="^v8_delta_").iloc[800] == 0).all())

    def test_training_excludes_future(self):
        data, dictionary = exp.expand(self.data)
        data.loc[800:, "trade_date"] = exp.DATES[1]
        features = [r["因子"] for r in dictionary]
        config = {"kind": "ridge", "features": "pool", "horizon": 5}
        plan = {"pool_features": features}
        first = exp.fit(config, data, exp.DATES[:1], plan, 1)
        changed = data.copy()
        changed.loc[800:, features] += 1e8
        changed.loc[800:, ["target_5_long", "target_5_short"]] = 1e6
        second = exp.fit(config, changed, exp.DATES[:1], plan, 1)
        np.testing.assert_array_equal(first["models"].coef_, second["models"].coef_)
        np.testing.assert_array_equal(first["scaler"]["mean"], second["scaler"]["mean"])
        self.assertLess(first["training_last_ns"], int(data.ts_ns.iloc[800]))

    def test_tail_selection_only_sees_argument(self):
        data, dictionary = exp.expand(self.data)
        features = [r["因子"] for r in dictionary]
        names, rank = exp.select_features(data.iloc[:800], features, 5, limit=10)
        self.assertLessEqual(len(names), 10)
        self.assertTrue(set(names) <= set(features))
        self.assertTrue(all(np.isfinite(v) for v in rank.values()))


class ExecutionTests(unittest.TestCase):
    """可控盘口覆盖方向正确且盈利、方向正确仍亏、无交易和成本冲击。"""

    def sample(self, sign, magnitude):
        """在延迟入场后移动给定跳数；价格始终位于0.1元最小跳动网格。"""
        ts = np.arange(20, dtype=np.int64) * int(1e9)
        ticks = np.full(20, 7000)
        ticks[3:] += sign * magnitude
        quotes = pd.DataFrame({"ts_ns": ts, "bid_price1": ticks*.1, "ask_price1": (ticks+1)*.1,
                               "bid_volume1": 10., "ask_volume1": 10.})
        data = pd.DataFrame({"ts_ns": [0], "trade_date": [exp.DATES[0]], "session_id": ["s"],
                             "close_ns": [int(100e9)], "spread": [1.],
                             "pred_long": [1. if sign == 1 else -10.], "pred_short": [1. if sign == -1 else -10.]})
        return data, {"s": quotes}

    def test_long_short_profitable_execution(self):
        for sign in (1,-1):
            scores, books = self.sample(sign, 10)
            trades, audit = exp.simulate(scores, books, Fees(), Execution(), 5)
            self.assertEqual(len(trades), 1)
            self.assertEqual(trades.direction.iloc[0], sign)
            self.assertAlmostEqual(trades.net_cny.iloc[0], 420.)
            self.assertEqual(audit["unresolved_positions"], 0)
            exp.trade_checks(trades, scores, books, Fees(), 5, 0., Execution())

    def test_correct_direction_can_lose(self):
        for sign in (1,-1):
            scores, books = self.sample(sign, 2)
            trades, _ = exp.simulate(scores, books, Fees(), Execution(), 5)
            self.assertAlmostEqual(trades.net_cny.iloc[0], -380.)

    def test_decomposition_matches_labels_and_cost(self):
        scores, books = self.sample(-1, 10)
        labels = executable_labels(scores, books, Fees())
        scores["pred_5_long"], scores["pred_5_short"] = scores.pred_long, scores.pred_short
        detail = decompose(scores, labels, books, Fees(), Execution(), 5)
        self.assertEqual(detail.direction.iloc[0], -1)
        self.assertAlmostEqual(detail.net_cny.iloc[0], 420.)
        self.assertAlmostEqual(detail.after_entry_ticks.iloc[0], 10.)

    def test_negative_expectation_never_enters(self):
        scores, books = self.sample(1, 10)
        scores[["pred_long", "pred_short"]] = -1.
        trades, audit = exp.simulate(scores, books, Fees(), Execution(), 5)
        self.assertEqual(len(trades), 0)
        self.assertIsNone(exp.statistics(trades, audit)["win_rate"])

    def test_current_spread_filter(self):
        scores, books = self.sample(1, 10)
        scores.spread = 2.
        trades, _ = exp.simulate(scores, books, Fees(), Execution(), 5, max_spread=1)
        self.assertEqual(len(trades), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
