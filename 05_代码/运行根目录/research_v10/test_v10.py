"""第十版边界验证：未来隔离、收益分位数和多空真实成交。"""

import unittest
import torch
from common_v10 import *
from models_v10 import fit, predict
from net_v10 import Network, LeftConv, purge
from policy_v10 import calibrate, calibrated, signals, simulate, statistics, project_mean
from test_v9 import synthetic
from market import executable_labels
from audit import trade_checks


def scores(sign=1, mean=2., low=-8.):
    """人工有利行情验证买卖方向，不借真实结果生成模型特征。"""
    data, books = synthetic(sign)
    values = np.array([[mean, -10.]]) if sign==1 else np.array([[-10., mean]])
    q = np.stack([values-2., values, values+2.], axis=-1)
    q[:, 0 if sign==1 else 1, 0] = low
    return package(data, values, q), books


class Tests(unittest.TestCase):
    """以有经济含义的边界用例核对标签、执行和训练。"""
    def test_labels_and_both_directions(self):
        for sign in (-1, 1):
            s, books = scores(sign)
            d = executable_labels(s, books, Fees())
            policy = dict(threshold=0., q10_floor=-10., spread=1)
            trades, audit = simulate(s, books, Fees(), policy)
            self.assertEqual(trades.direction.iloc[0], sign)
            self.assertEqual(trades.net_cny.iloc[0], 620.)
            self.assertEqual(trades.net_cny.iloc[0]/TICK_VALUE, target(d)[0, 0 if sign==1 else 1])
            self.assertEqual(trade_checks(trades, signals(s, policy), books, Fees(), 8, 0., Execution()), 1)

    def test_downside_filter_does_not_read_future(self):
        s, books = scores(low=-12.)
        off = dict(threshold=0., q10_floor=None, spread=1)
        on = dict(threshold=0., q10_floor=-10., spread=1)
        self.assertEqual(len(simulate(s, books, Fees(), off)[0]), 1)
        self.assertEqual(len(simulate(s, books, Fees(), on)[0]), 0)
        s["target_8_long"] = 1e8
        self.assertEqual(len(simulate(s, books, Fees(), on)[0]), 0)

    def test_costs_and_nonpositive_expectation(self):
        s, books = scores(mean=-1.)
        t, a = simulate(s, books, Fees(), dict(threshold=0., q10_floor=None, spread=3))
        self.assertEqual(len(t), 0)
        self.assertIsNone(statistics(t, a)["win_rate"])

    def test_mean_physical_constraint(self):
        raw = np.array([[2., 3.], [3., -9.], [-4., -3.]])
        p = project_mean(raw)
        self.assertTrue((p.sum(axis=1)<=0).all())
        np.testing.assert_array_equal(p[:, 0]-p[:, 1], raw[:, 0]-raw[:, 1])

    def test_quantile_order_and_loss(self):
        s, _ = scores()
        self.assertTrue((np.diff(arrays(s)[1], axis=-1)>=0).all())
        self.assertAlmostEqual(float(pinball(np.zeros((1, 2)), np.zeros((1, 2, 3))).sum()), 0.)
        self.assertTrue((pinball(np.ones((1, 2)), np.zeros((1, 2, 3)))>0).all())

    def test_calibration_time_boundary_and_future_invariance(self):
        s, books = scores()
        d = executable_labels(s, books, Fees())
        cal = calibrate(s, d)
        with self.assertRaises(AssertionError):
            calibrated(s, cal)
        future = d.copy()
        future.ts_ns += int(100e9)
        future[[f"target_8_{side}" for side in SIDES]] = 1e8
        self.assertEqual(cal, calibrate(s, pd.concat([d, future], ignore_index=True)))

    def test_neural_order_and_causality(self):
        torch.set_num_threads(1)
        for kind in ("mlp", "tcn", "gru"):
            net = Network(kind, 398).eval()
            self.assertLess(sum(p.numel() for p in net.parameters()), 150000)
            mean, q = net(torch.ones(4, 398), torch.ones(4, 32, 18))
            self.assertEqual(tuple(mean.shape), (4, 2))
            self.assertTrue((torch.diff(q, dim=-1)>=0).all())
        conv = LeftConv(4, 2).eval()
        x = torch.randn(2, 4, 20)
        before = conv(x)
        x[:, :, 10:] += 1000
        torch.testing.assert_close(before[:, :, :10], conv(x)[:, :, :10])

    def test_purge_actual_exit(self):
        d = pd.DataFrame({"ts_ns":np.arange(1000, dtype=np.int64)*int(1e9)})
        d["target_8_exit_ns"] = d.ts_ns+int(8e9)
        d.loc[0, "target_8_exit_ns"] = int(999e9)
        train, valid = purge(d, np.arange(len(d)))
        self.assertNotIn(0, train)
        self.assertLess(d.ts_ns.iloc[train].max()+int(10e9), d.ts_ns.iloc[valid].min())

    def test_tree_fit_future_isolation_and_quantile_support(self):
        d = pd.read_parquet(ROOT/"output_v9/dataset.parquet").iloc[:1800].copy()
        d.loc[d.index[900:], "trade_date"] = DATES[1]
        plan = dict(pool_features=SEQUENCE, cpu_threads=1)
        changed = d.copy()
        changed.loc[changed.index[900:], SEQUENCE] += 1e6
        changed.loc[changed.index[900:], [f"target_8_{s}" for s in SIDES]] = 1e6
        for kind in ("lgb", "cat"):
            config = dict(id="unit", kind=kind, factors="pool", rounds=3, depth=2,
                          leaves=3, minimum=20, regularization=30., window=0)
            a = fit(config, d, DATES[:1], plan, DATES[1])
            b = fit(config, changed, DATES[:1], plan, DATES[1])
            pa, pb = predict(a, d, np.arange(100)), predict(b, d, np.arange(100))
            pd.testing.assert_frame_equal(pa, pb)
            self.assertTrue((np.diff(arrays(pa)[1], axis=-1)>=0).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
