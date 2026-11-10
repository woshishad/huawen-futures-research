"""Guard temporal selection and prefix-tree reuse before launching the search."""
from common26 import *
from catboost import CatBoostClassifier
import unittest


class TuningTests(unittest.TestCase):
    def test_tree_prefix_matches_short_fit(self):
        rng = np.random.default_rng(26)
        x = rng.normal(size=(300, 12))
        y = np.digitize(x[:, 0]+.2*x[:, 1], [-.3, .3])
        args = dict(depth=4, learning_rate=.04, l2_leaf_reg=30., rsm=.5,
                    random_seed=20260918, verbose=False, allow_writing_files=False, thread_count=2)
        short = CatBoostClassifier(iterations=25, **args).fit(x, y)
        long = CatBoostClassifier(iterations=75, **args).fit(x, y)
        np.testing.assert_allclose(short.predict_proba(x), long.predict_proba(x, ntree_end=25), atol=1e-12)

    def test_selection_rejects_final_rows(self):
        records = pd.DataFrame([dict(config=c, rounds=n, phase=d, accuracy=.4,
                                    balanced_accuracy=.4, logloss=1.08)
                                for c in CONFIGS for n in ROUNDS for d in EARLY])
        invalid = records.copy()
        invalid.loc[0, 'phase'] = 'final'
        with self.assertRaises(AssertionError):
            ranking(invalid)
        missing = records.iloc[1:]
        with self.assertRaises(AssertionError):
            ranking(missing)

    def test_accuracy_and_probability_selection_are_distinct(self):
        records = pd.DataFrame([dict(config=c, rounds=n, phase=d, accuracy=.4,
                                    balanced_accuracy=.4, logloss=1.08)
                                for c in CONFIGS for n in ROUNDS for d in EARLY])
        records.loc[records.config.eq('lr02') & records.rounds.eq(1000), 'accuracy'] = .45
        records.loc[records.config.eq('lr01') & records.rounds.eq(2000), 'logloss'] = 1.02
        selected = winners(ranking(records))
        self.assertEqual(selected['accuracy']['id'], 'lr02_n1000')
        self.assertEqual(selected['logloss']['id'], 'lr01_n2000')

    def test_future_targets_do_not_change_inputs_or_training_split(self):
        b, lab, ready = load_context()
        train, test, boundary = split_rows(b, lab, ready, EARLY[0])
        future = lab.copy()
        future.loc[b.times >= boundary, 'direction'] = 2
        future.loc[b.times >= boundary, 'resolved'] = False
        future.loc[b.times >= boundary, 'last_label_ns'] = np.iinfo(np.int64).max
        other, other_test, other_boundary = split_rows(b, future, ready, EARLY[0])
        np.testing.assert_array_equal(train, other)
        np.testing.assert_array_equal(test, other_test)
        self.assertEqual(boundary, other_boundary)
        ix = test[::101]
        np.testing.assert_array_equal(feature_matrix(b, lab, ix), feature_matrix(b, future, ix))
        self.assertTrue((lab.last_label_ns.iloc[train] < boundary).all())
        self.assertTrue((b.times[train]+10_000_000_000 < boundary).all())


if __name__ == '__main__':
    unittest.main()
