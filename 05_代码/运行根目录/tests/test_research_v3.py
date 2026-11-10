"""扩展因子的因果性、同覆盖对照及模型样本边界测试。"""

import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from test_research_v2 import synthetic_stream
from sc_features_v2 import make_decisions
from sc_features_v3 import make_extended_decisions, age_since_event
from sc_models_v3 import fit_model, predict_balanced, natural_probabilities, training_weights


class ExtendedResearchTests(unittest.TestCase):
    """新因子不能改变历史信息边界和对照样本覆盖。"""

    def test_all_extended_features_are_prefix_causal(self):
        """截断未来后，全部扩展因子在历史前缀保持一致。"""
        stream = synthetic_stream(260)
        full, _, names = make_extended_decisions(stream)
        prefix, _, _ = make_extended_decisions(stream.iloc[:181].copy())
        old = full[full.ts_ns<=stream.ts_ns.iloc[180]].reset_index(drop=True)
        pd.testing.assert_frame_equal(old[names+["ts_ns"]], prefix[names+["ts_ns"]])

    def test_decision_coverage_unchanged(self):
        """新增长窗口不删除第二版的决策时点，也不使用未来填充。"""
        stream = synthetic_stream(260)
        old, base = make_decisions(stream)
        new, _, names = make_extended_decisions(stream)
        pd.testing.assert_frame_equal(old[base+["ts_ns"]], new[base+["ts_ns"]])
        self.assertGreater(len(names), 150)
        self.assertTrue(np.isfinite(new[names]).all().all())

    def test_reset_after_bad_depth(self):
        """异常五档后不允许新因子跨异常期累计历史。"""
        stream = synthetic_stream(300)
        stream.loc[150, "feature_valid"] = False
        new, _, _ = make_extended_decisions(stream)
        start = stream.ts_ns.iloc[151]
        self.assertFalse(((new.ts_ns>=start)&(new.ts_ns<start+int(30e9))).any())
        self.assertLessEqual(new[new.ts_ns>=start].history_available_seconds.iloc[0], 31)

    def test_age_only_reads_observed_events(self):
        """没有事件的等待时间递增，遇到当条事件归零。"""
        ts = np.arange(5, dtype=np.int64)*int(1e9)
        np.testing.assert_array_equal(age_since_event([False, False, True, False, False], ts), [0, 1, 0, 1, 2])

    def test_classification_training_does_not_require_pnl(self):
        """方向训练仅使用y8是否已知，不要求未来收益标签也完整。"""
        d = pd.DataFrame({"x": np.arange(600)%7, "y8": np.tile([-1, 0, 1], 200),
                          "trade_date": "d", "net_long": np.nan, "net_short": np.nan})
        spec = {"name": "测试", "kind": "hist", "features": "base", "iterations": 2}
        bundle = fit_model(spec, d, ["x"], ["x"], {})
        self.assertEqual(bundle["train_rows"], len(d))
        before = predict_balanced(bundle, d)
        d["y8"], d["net_long"] = 99, -1e9
        np.testing.assert_allclose(before, predict_balanced(bundle, d))

    def test_class_weights_and_prior_correction(self):
        """类别平衡权重各类总和一致，先验恢复产生合法概率。"""
        d = pd.DataFrame({"trade_date": ["a"]*6+["b"]*3, "y8": [-1, -1, 0, 0, 0, 1, -1, 0, 1]})
        weights, prior = training_weights(d)
        sums = [weights[d.y8==c].sum() for c in [-1, 0, 1]]
        np.testing.assert_allclose(sums, np.repeat(sums[0], 3))
        np.testing.assert_allclose(natural_probabilities(np.ones((1, 3))/3, prior)[0], prior)


if __name__ == "__main__":
    unittest.main()
