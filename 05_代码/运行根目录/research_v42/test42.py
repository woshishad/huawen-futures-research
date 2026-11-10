import unittest
from common42 import np, pd, PROBS, TARGETS, OPROB
from labels42 import threshold_labels, BINARY
from metrics42 import decisions


class CostFloorTests(unittest.TestCase):
    def predictions(self):
        # A notional of 1e6 makes 1bp equal to CNY100.
        f = pd.DataFrame(dict(notional_cny=[1e6]*5, spread=[1.]*5))
        f[PROBS] = np.tile([.1, .1, .8], (5, 1))
        f[OPROB] = np.tile([.8, .1, .9], (5, 1))
        f[TARGETS] = np.tile([1.2, 9., 10., 10., 0., 0.], (5, 1))
        f[['raw_'+c for c in TARGETS]] = f[TARGETS].to_numpy()
        return f

    def test_positive_profit_is_not_sufficient_and_boundary_is_inclusive(self):
        f = self.predictions()
        f[TARGETS[0]] = [0., .8, 1.19, 1.2, 1.8]
        f['raw_'+TARGETS[0]] = f[TARGETS[0]]
        selected, side, _ = decisions(f, 'entry_cost1', .5)
        np.testing.assert_array_equal(selected, [False, False, False, True, True])
        np.testing.assert_array_equal(side, [0]*5)

    def test_calibration_cannot_make_subthreshold_raw_forecast_tradable(self):
        f = self.predictions()
        f['raw_'+TARGETS[0]] = .8
        self.assertFalse(decisions(f, 'entry_cost1', .5)[0].any())

    def test_one_positive_side_cannot_authorize_opposite_direction(self):
        f = self.predictions()
        f[TARGETS[0]] = .8
        self.assertFalse(decisions(f, 'entry_cost1', .5)[0].any())

    def test_flat_direction_and_low_side_probability_abstain(self):
        f = self.predictions()
        f.loc[0, PROBS] = [.1, .8, .1]
        f.loc[1, OPROB[0]] = .49
        np.testing.assert_array_equal(decisions(f, 'entry_cost1', .5)[0], [False,False,True,True,True])

    def test_volatility_gate_uses_forecast_and_current_spread(self):
        f = self.predictions()
        f.loc[0, 'range60_bps'] = 1.
        f.loc[1, 'rv60_bps'] = 1.
        np.testing.assert_array_equal(decisions(f, 'entry_cost1', .5, 1.)[0], [False,False,True,True,True])

    def test_net_forecast_is_not_charged_spread_twice(self):
        f = self.predictions(); f['spread'] = 3.
        self.assertTrue(decisions(f, 'entry_cost1', .5)[0].all())

    def test_threshold_label_keeps_unknown_and_drops_old_hit_timestamps(self):
        f = pd.DataFrame(dict(ts_ns=range(5),trade_date=['d']*5,session_id=['s']*5,
                              last_ns=[20]*5,path_complete10=[True]*5))
        for side in ['long','short']:
            f[f'max_net_within10_{side}_cny'] = [80.,120.,180.,np.nan,0.]
            f[f'filled_{side}'] = [True,True,True,True,False]
            f[f'status_{side}'] = ['observed']*3+['incomplete_path','not_filled']
            f[f'entry_{side}_ns'] = pd.array([1]*4+[None],dtype='Int64')
            f[f'max_net_{side}_ns'] = pd.array([3]*3+[None,None],dtype='Int64')
            f[f'first_profit_{side}_ns'] = 2
        y = threshold_labels(f)
        np.testing.assert_equal(y[BINARY[0]].to_numpy(), [0,1,1,np.nan,0])
        self.assertNotIn('first_profit_long_ns', y)
        np.testing.assert_equal(y[BINARY[2]].to_numpy(), [0,1,1,np.nan,0])


if __name__ == '__main__':
    unittest.main(verbosity=2)
