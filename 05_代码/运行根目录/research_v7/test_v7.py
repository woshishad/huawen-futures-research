"""第七版无训练测试：因果因子、时间序列、网络前向、组合与相对评价。"""

import argparse
from dataclasses import replace, asdict
from pathlib import Path
import sys
import unittest
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, Fees, Execution, HORIZONS, TARGETS, META, DATES, dump, digest, read, current_eligible
sys.path.insert(0, str(ROOT / "tests"))
from test_research_v2 import synthetic_stream
from sc_features_v2 import make_decisions, quote_lookup
from sc_features_v3 import make_extended_decisions
from market import execution_features, executable_labels
from factors import extend, sequence_index, SEQUENCE_FEATURES, block_factors
from preprocess import components, net_predictions, fit_preprocess, transform, sequence_batch, weights
from neural import SmallNet, CausalConv, purge_split
from learners import configurations, ensembles, combine, tree_estimator
from scoring import choose_threshold, simulate, evaluate_search
from benchmarks import relative, holding
import run as runner
import audit_v7 as auditing


def sample(n=3000):
    """构造完整因子样本；只做历史计算和标签，不训练。"""
    stream = synthetic_stream(n)
    d, _, base = make_extended_decisions(stream)
    d, extra = execution_features(d, stream)
    d, dictionary = extend(d, stream, Fees())
    books = quote_lookup(stream)
    d = executable_labels(d, books, Fees())
    return d, stream, books, base + extra + [r["因子"] for r in dictionary]


class FactorTests(unittest.TestCase):
    """截断未来不能改变过去特征，异常后必须重置。"""

    def test_seventy_two_features_and_prefix(self):
        stream = synthetic_stream(300)
        d, _ = make_decisions(stream)
        full, dictionary = extend(d, stream, Fees())
        names = [r["因子"] for r in dictionary]
        self.assertEqual(len(set(names)), 72)
        cutoff = int(d.ts_ns.iloc[100])
        prefix, _ = extend(d[d.ts_ns <= cutoff], stream[stream.ts_ns <= cutoff], Fees())
        pd.testing.assert_frame_equal(prefix[names], full.loc[prefix.index, names])
        self.assertTrue(np.isfinite(full[names]).all().all())

    def test_snapshot_changes_are_not_claimed_as_cancellations(self):
        stream = synthetic_stream(3)
        values, _ = block_factors(stream, 2.8)
        self.assertTrue((values.filter(regex='new_visible|lost_visible').iloc[0] == 0).all())
        self.assertTrue((values.filter(regex='uncovered').to_numpy() >= 0).all())
        self.assertTrue((values.filter(regex='uncovered').to_numpy() <= 1).all())

    def test_bad_feature_resets_history(self):
        stream = synthetic_stream(300)
        stream.loc[120, "feature_valid"] = False
        d, _ = make_decisions(stream)
        extended, _ = extend(d, stream, Fees())
        split = stream.ts_ns.iloc[120]
        self.assertFalse(((extended.ts_ns > split) & (extended.ts_ns < split + int(30e9))).any())
        self.assertTrue(np.isfinite(extended.filter(regex='^v7_')).all().all())

    def test_sequence_asof_and_context(self):
        d = pd.DataFrame({"ts_ns": np.array([0, .4, 1.2, 2.3, 3.4, 4.5]) * 1e9,
                          "context_id": ["a", "a", "a", "b", "b", "b"]})
        d.ts_ns = d.ts_ns.astype(np.int64)
        ix, age = sequence_index(d, steps=3)
        self.assertEqual(ix[3, 0], -1)
        self.assertEqual(ix[2, 1], 0)
        np.testing.assert_array_equal(ix[:, -1], np.arange(len(d)))
        for j, lag in enumerate((2, 1, 0)):
            good = ix[:, j] >= 0
            self.assertTrue((d.ts_ns.to_numpy()[ix[good, j]] <= d.ts_ns.to_numpy()[good] - int(lag * 1e9)).all())
        prefix, _ = sequence_index(d.iloc[:4], steps=3)
        np.testing.assert_array_equal(prefix, ix[:4])

    def test_missing_sequence_has_mask(self):
        x = np.ones((3, 2), dtype=np.float32)
        ix = np.array([[-1, 0], [0, 1], [1, 2]])
        ages = np.array([[0, 0], [1, 0], [1, 0]], dtype=np.float32)
        result = sequence_batch(x, ix, ages, np.array([0, 1]), 2)
        np.testing.assert_array_equal(result[0, 0], [0, 0, 0, 1])


class PreprocessTests(unittest.TestCase):
    """只在训练行拟合预处理、因子筛选与标签变换。"""

    @classmethod
    def setUpClass(cls):
        cls.data, _, _, cls.features = sample()

    def test_components_roundtrip(self):
        d = self.data[self.data[TARGETS].notna().all(axis=1)]
        np.testing.assert_allclose(net_predictions(components(d)), d[TARGETS], atol=1e-8)

    def test_future_cannot_change_selected_factors_or_scale(self):
        d = self.data.copy()
        rows = np.arange(900)
        before = fit_preprocess(d, rows, self.features, True)
        d.loc[d.index[1000:], self.features] += 1e6
        d.loc[d.index[1000:], TARGETS] = 1e9
        after = fit_preprocess(d, rows, self.features, True)
        self.assertEqual(before["current"]["features"], after["current"]["features"])
        self.assertLessEqual(len(before["current"]["features"]), 96)
        np.testing.assert_array_equal(before["current"]["mean"], after["current"]["mean"])
        self.assertEqual(before["selection_scores"], after["selection_scores"])

    def test_future_columns_rejected(self):
        with self.assertRaises(ValueError):
            fit_preprocess(self.data, np.arange(900), ["target_5_long"], True)

    def test_preprocess_removes_constant_and_duplicate(self):
        d = self.data.copy()
        d["copy"] = d.momentum_3s
        d["constant"] = 1.
        pre = fit_preprocess(d, np.arange(900), ["momentum_3s", "copy", "constant"])
        self.assertEqual(pre["current"]["features"], ["momentum_3s"])

    def test_early_stop_is_time_ordered_and_purged(self):
        d = self.data.copy()
        rows = np.flatnonzero(d[TARGETS].notna().all(axis=1))
        inner, validation = purge_split(d, rows)
        self.assertLess(int(d.ts_ns.iloc[inner].max()) + int(12e9), int(d.ts_ns.iloc[validation].min()))
        last = d.iloc[inner][[f"target_{h}_exit_ns" for h in HORIZONS]].max().max()
        self.assertLess(last, int(d.ts_ns.iloc[validation].min()))

    def test_late_label_cannot_cross_validation_start(self):
        d = self.data.copy()
        rows = np.arange(1200)
        d.loc[1, "target_10_exit_ns"] = d.ts_ns.iloc[1190]
        inner, _ = purge_split(d, rows)
        self.assertNotIn(1, inner)


class NetworkTests(unittest.TestCase):
    """网络只做构造和前向，不创建优化器、不反传、不训练。"""

    def test_small_networks_forward(self):
        torch.set_num_threads(2)
        for kind in ("mlp", "gru", "tcn"):
            model = SmallNet(kind, 96).eval()
            self.assertLess(sum(p.numel() for p in model.parameters()), 100000)
            with torch.inference_mode():
                output = model(torch.ones(4, 96), torch.ones(4, 16, 34))
            self.assertEqual(tuple(output.shape), (4, 6))
            self.assertTrue(torch.isfinite(output).all())

    def test_tcn_convolution_cannot_read_right_side(self):
        layer = CausalConv(3, 4, 2).eval()
        x = torch.randn(2, 3, 16)
        with torch.inference_mode():
            before = layer(x)
            x[:, :, 8:] += 1000
            after = layer(x)
        torch.testing.assert_close(before[:, :, :8], after[:, :, :8])

    def test_fixed_configuration_budget(self):
        configs = configurations()
        self.assertEqual(len(configs), 14)
        self.assertEqual(len({c['id'] for c in configs}), 14)
        self.assertEqual(len(ensembles()), 4)
        for kind in ("lgb", "cat", "extra"):
            self.assertTrue(hasattr(tree_estimator(kind, 2), 'predict'))

    def test_plan_only_never_fits(self):
        args = argparse.Namespace(plan_only=True, workers=2, threads=4, epochs=12, device="cpu")
        p = {"configs": configurations(), "ensembles": ensembles(), "device": "cpu"}
        with patch.object(runner, "plan", return_value=p), patch.object(runner, "fit", side_effect=AssertionError("禁止训练")), patch("builtins.print"):
            runner.main(args)


class StrategyTests(unittest.TestCase):
    """组合与相对目标不改变交易成本，不把空仓当主动盈利。"""

    def scores(self):
        """人工预测用于测试，所有时间使用整数纳秒。"""
        d = pd.DataFrame({"ts_ns": [0], "trade_date": ["2026-06-15"], "session_id": ["s"], "close_ns": [int(100e9)], "spread": [1.]})
        for h in HORIZONS:
            d[f"pred_{h}_long"], d[f"pred_{h}_short"] = -1., -5.
        return d

    def test_fixed_ensemble_and_disagreement(self):
        a, b = self.scores(), self.scores()
        columns = [t.replace('target_', 'pred_') for t in TARGETS]
        b[columns] += 2
        mean = combine({"members": ["a", "b"], "method": "mean"}, {"a": a, "b": b})
        cautious = combine({"members": ["a", "b"], "method": "cautious"}, {"a": a, "b": b})
        np.testing.assert_allclose(mean[columns], a[columns] + 1)
        np.testing.assert_allclose(cautious[columns], mean[columns] - .5)
        b.ts_ns += 1
        with self.assertRaises(AssertionError):
            combine({"members": ["a", "b"], "method": "mean"}, {"a": a, "b": b})

    def test_loss_can_beat_hold_but_not_cash(self):
        result = relative({"net_cny": -100, "mtm_drawdown": 100, "trades": 3}, {"net_cny": -1000, "mtm_drawdown": 1000})
        self.assertTrue(result['beats_hold'])
        self.assertFalse(result['not_worse_cash'])
        self.assertEqual(result['excess_hold_cny'], 900)
        self.assertFalse(relative({"net_cny": 0, "mtm_drawdown": 0, "trades": 0}, {"net_cny": -1000, "mtm_drawdown": 1000})['active_trades'])

    def test_cash_and_active_thresholds_are_distinct(self):
        grid = [{"threshold": -2., "trades": 2, "utility": -100., "unresolved_positions": 0}]
        self.assertIsNone(choose_threshold(grid))
        self.assertEqual(choose_threshold(grid, active=True), -2.)

    def test_negative_threshold_preserves_real_cost_and_predictions(self):
        q = {"s": pd.DataFrame({"ts_ns": [0, int(.5e9), int(5.5e9)], "bid_price1": 100., "ask_price1": 100.1,
                                "bid_volume1": 5., "ask_volume1": 5.})}
        t, a = simulate(self.scores(), q, Fees(), Execution(), 5, -2.)
        self.assertEqual(len(t), 1)
        self.assertEqual(t.net_cny.iloc[0], -580.)
        self.assertEqual(t.predicted_net_ticks.iloc[0], -1.)
        self.assertTrue(simulate(self.scores(), q, Fees(), Execution(), 5, None)[0].empty)

    def test_scheduled_hold_exit_and_overnight_fee(self):
        first = int(pd.Timestamp('2026-06-23 09:00:00', tz='Asia/Shanghai').value)
        last = int(pd.Timestamp('2026-06-24 14:59:59.5', tz='Asia/Shanghai').value)
        d = pd.DataFrame({'ts_ns': [first], 'trade_date': ['2026-06-23']})
        q = {'2026-06-23_早盘一': pd.DataFrame({'ts_ns': [first, first + int(.5e9)], 'bid_price1': [500., 500.],
                'ask_price1': [500.1, 500.1], 'bid_volume1': [5., 5.], 'ask_volume1': [5., 5.]}),
             '2026-06-24_午盘': pd.DataFrame({'ts_ns': [last, last + int(.8e9)], 'bid_price1': [490., 400.],
                'ask_price1': [490.1, 400.1], 'bid_volume1': [5., 5.], 'ask_volume1': [5., 5.]})}
        result = holding(d, q, Fees(), ['2026-06-23', '2026-06-24'])
        self.assertEqual(result['exit_ns'], last)
        self.assertEqual(result['fee_cny'], 80.)
        self.assertEqual(result['net_cny'], -10380.)
        q['2026-06-24_午盘'] = q['2026-06-24_午盘'].iloc[1:]
        with self.assertRaises(ValueError):
            holding(d, q, Fees(), ['2026-06-23', '2026-06-24'])


class ArtifactTests(unittest.TestCase):
    """固定输出替身贯通所有落盘和审计分支；不调用真实模型训练。"""

    def test_full_artifact_flow_without_model_training(self):
        base, _, base_books, features = sample(1100)
        blocks, books = [], {}
        base_sid = base.session_id.iloc[0]
        for day in DATES:
            delta = int(pd.Timestamp(day).value - pd.Timestamp(DATES[0]).value)
            d = base.copy()
            for c in ["ts_ns", "close_ns"] + [f"target_{h}_exit_ns" for h in HORIZONS]:
                d[c] += delta
            d["trade_date"] = day
            d["session_id"] = d.session_id.str.replace(DATES[0], day, regex=False)
            d["context_id"] = d.context_id.str.replace(DATES[0], day, regex=False)
            q = base_books[base_sid][["ts_ns", "bid_price1", "ask_price1", "bid_volume1", "ask_volume1"]].copy()
            q.ts_ns += delta
            books[d.session_id.iloc[0]] = q
            end = q.iloc[[-1]].copy()
            end["ts_ns"] = int(pd.Timestamp(day + ' 14:59:59.5', tz='Asia/Shanghai').value)
            books[day + '_午盘'] = end
            blocks.append(d)
        data = pd.concat(blocks, ignore_index=True)
        indexes, ages = sequence_index(data)
        prepared = {"features": {"基线190": features[:190], "扩展262": features, "训练内精选96": features},
                    "fees": asdict(Fees()), "execution": asdict(Execution()), "account_fee_confirmed": False}
        baselines = {stage: holding(data, books, Fees(), days) for stage, days in
                     [("前推16", DATES[1:2]), ("前推17", DATES[2:3]), ("检查18", DATES[3:4]), ("后三日", DATES[4:])]}

        def fixed_fit(config, frame, dates, p, ix, age, device, threads, epochs):
            """保存真实预处理和训练均值，完全不实例化模型或优化器。"""
            mask = frame.trade_date.isin(dates) & current_eligible(frame) & frame[TARGETS].notna().all(axis=1)
            rows = np.flatnonzero(mask.to_numpy())
            chosen = frame.iloc[rows]
            return {"config": config, "training_rows": len(rows), "training_dates": dates,
                    "training_last_ns": int(chosen.ts_ns.max()),
                    "training_net_mean": np.average(chosen[TARGETS], axis=0, weights=weights(chosen)),
                    "preprocess": fit_preprocess(frame, rows, p["features"][config["feature_set"]], config["feature_set"] == "训练内精选96")}

        def fixed_predict(bundle, frame, rows, ix, age, device="cpu"):
            """固定均值输出用于校验文件衔接，不代表模型预测结果。"""
            result = frame.iloc[rows][META].reset_index(drop=True)
            for j, target in enumerate(TARGETS):
                result[target.replace('target_', 'pred_')] = bundle['training_net_mean'][j]
            return result

        with tempfile.TemporaryDirectory(prefix='sc_v7_no_training_') as folder:
            out = Path(folder)
            destination = out / 'train'
            for name in ('checkpoints', 'models', 'predictions', 'trades'):
                (destination / name).mkdir(parents=True)
            dump(out / 'prepared.json', prepared)
            dump(out / '持有基准.json', baselines)
            experiment = {'prepared': prepared, 'prepared_sha256': digest(out / 'prepared.json'), 'configs': configurations(),
                          'ensembles': ensembles(), 'device': 'cpu', 'threads': 1, 'max_epochs': 1, 'code': {}}
            dump(destination / 'experiment_plan.json', experiment)
            with patch.object(runner, 'context', return_value=(data, books, indexes, ages)), \
                 patch.object(runner, 'fit', side_effect=fixed_fit), patch.object(runner, 'predict', side_effect=fixed_predict), \
                 patch.object(auditing, 'predict', side_effect=fixed_predict), patch.object(runner, 'OUT', out), \
                 patch.object(auditing, 'OUT', out), patch('builtins.print'):
                search = {c['id']: runner.task(c, experiment, 'search', destination) for c in configurations()}
                predictions, means = runner.load_predictions(destination, DATES[1:3], experiment, search)
                records, frozen = evaluate_search(predictions, data, books, Fees(), Execution(), baselines, means)
                runner.export_search(records, frozen, destination)
                final = {c['id']: runner.task(c, experiment, 'final', destination) for c in configurations()}
                predictions, means = runner.load_predictions(destination, ('检查18', '后三日'), experiment, final)
                runner.final_evaluation(experiment, predictions, means, records, frozen, destination)
                dump(destination / 'summary.json', {'completed': True})
                manifest = {str(p.relative_to(destination)): digest(p) for p in destination.rglob('*') if p.is_file()}
                dump(destination / 'output_manifest.json', manifest)
                auditing.full_check(prepared, data, books, indexes, ages, baselines)
            result = read(destination / '独立审计.json')
            self.assertEqual(result['models_reproduced'], 42)
            self.assertEqual(result['prediction_files'], 72)


if __name__ == "__main__":
    unittest.main()
