"""Small deterministic tests for dynamic prediction exits."""
import unittest
import numpy as np
import pandas as pd
from common35 import POLICIES
from execution28 import prediction_trigger


class DynamicExitTests(unittest.TestCase):
    def test_immediate_reverse_uses_first_new_prediction(self):
        qt = np.arange(10, dtype=np.int64) * 1_000_000_000
        arrays = (qt, np.ones(10), np.ones(10), np.ones(10), np.ones(10))
        obs = pd.DataFrame(dict(ts_ns=qt, p_down=[.3, .6, .6, .3, .3, .3, .3, .3, .3, .3],
                                p_flat=.1, p_up=[.6, .3, .3, .6, .6, .6, .6, .6, .6, .6]))
        hit = prediction_trigger(arrays, obs, 0, 8_000_000_000, 'long', 0.)
        self.assertEqual(hit['ts_ns'], 1_000_000_000)

    def test_confirmation_resets_on_direction_resume(self):
        qt = np.arange(10, dtype=np.int64) * 1_000_000_000
        arrays = (qt, np.ones(10), np.ones(10), np.ones(10), np.ones(10))
        obs = pd.DataFrame(dict(ts_ns=qt, p_down=[.3, .6, .6, .3, .6, .6, .6, .3, .3, .3],
                                p_flat=.1, p_up=[.6, .3, .3, .6, .3, .3, .3, .6, .6, .6]))
        hit = prediction_trigger(arrays, obs, 0, 8_000_000_000, 'long', 2.)
        self.assertEqual(hit['ts_ns'], 6_000_000_000)

    def test_policy_grid_contains_user_rule_and_control(self):
        self.assertEqual(POLICIES['fixed8']['horizon'], 8)
        self.assertTrue(POLICIES['reverse60']['reverse'])
        self.assertEqual(POLICIES['confirm120']['confirm'], 2.)


if __name__ == '__main__':
    unittest.main()
