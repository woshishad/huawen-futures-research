"""第四版扩展、分组和训练内选择的回归测试。"""

import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from test_research_v2 import synthetic_stream
from sc_features_v3 import make_extended_decisions
from sc_features_v4 import make_combination_decisions, causal_decay, displayed_sweep, volume_anchor
from sc_factor_search_v4 import build_packs, CORE, CombinationSearch, candidate_key


class FactorCombinationTests(unittest.TestCase):
    """扩展因子和选择规则必须遵守因果性及独立验证边界。"""

    def test_prefix_causality(self):
        """完整行情与截断历史的因子前缀完全一致，包括累计量时钟。"""
        stream = synthetic_stream(240)
        full, _, _, features, _ = make_combination_decisions(stream)
        prefix, _, _, _, _ = make_combination_decisions(stream.iloc[:171].copy())
        observed = full[full.ts_ns<=stream.ts_ns.iloc[170]].reset_index(drop=True)
        pd.testing.assert_frame_equal(observed[features+["ts_ns"]], prefix[features+["ts_ns"]])

    def test_prior_coverage_and_complete_packs(self):
        """不因新增因子缩减旧样本，分组恰好覆盖每个因子一次。"""
        stream = synthetic_stream(200)
        old, _, prior = make_extended_decisions(stream)
        new, _, _, names, info = make_combination_decisions(stream)
        pd.testing.assert_frame_equal(old[prior+["ts_ns"]], new[prior+["ts_ns"]])
        self.assertEqual(len(names), 264)
        packs = build_packs(names, info)
        self.assertEqual(len(CORE), 28)
        self.assertEqual(len(set(CORE+[f for group in packs.values() for f in group])), len(names))

    def test_continuous_time_half_life(self):
        """真实时间推进一个半衰期后，上一状态权重恰好减半。"""
        ts = np.array([0, 3, 6], dtype=np.int64)*int(1e9)
        np.testing.assert_allclose(causal_decay([0, 1, 1], ts, 3), [0, .5, .75])

    def test_sweep_does_not_invent_unseen_depth(self):
        """五档不足目标数量时返回覆盖率，而不是臆造剩余档位。"""
        price = np.array([[100, 100.1, 100.2, 100.3, 100.4]])
        quantity = np.ones((1, 5))
        result, coverage = displayed_sweep(price, quantity, 10)
        self.assertAlmostEqual(result[0], 100.2)
        self.assertAlmostEqual(coverage[0], .5)

    def test_volume_clock_cannot_select_future_equal_volume(self):
        """累计量的重复值不会导致选取后续快照。"""
        volume = np.array([0, 0, 5, 5, 5, 10, 10, 10, 20])
        index, enough = volume_anchor(volume, 5)
        self.assertTrue((index<=np.arange(len(volume))).all())
        np.testing.assert_array_equal(enough, volume>=5)
        self.assertEqual(index[5], 4)

    def test_search_rejects_holdout_dates(self):
        """搜索对象构造阶段就禁止后续日期进入，避免适配器误传标签。"""
        d = pd.DataFrame({"trade_date": ["2026-06-18"]})
        with self.assertRaises(ValueError):
            CombinationSearch(d, [], {}, Path("."))

    def test_stability_and_size_tie_break(self):
        """完全同分时选更精简组合，不以测试成绩决定同分排序。"""
        a = {"score": .45, "mean_feature_count": 100, "candidate_id": "a"}
        b = {"score": .45, "mean_feature_count": 28, "candidate_id": "b"}
        self.assertEqual(CombinationSearch.best([a, b]), b)
        self.assertNotEqual(candidate_key(["x"]), candidate_key(["x"], 32))


if __name__ == "__main__":
    unittest.main()
