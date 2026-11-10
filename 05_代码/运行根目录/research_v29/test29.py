"""Cash costs, symmetry, exit thresholds and compatibility with integer-cost history."""
import unittest
from types import SimpleNamespace
from common29 import *
from execution29 import resolve
from execution20 import resolve as previous_resolve
from execution28 import resolve as previous_reverse


class CostTests(unittest.TestCase):
    def setUp(self):
        times=(np.arange(0,131,.5)*1e9).astype(np.int64)
        self.arrays=(times,np.full(len(times),1000),np.full(len(times),1001),np.ones(len(times))*10,np.ones(len(times))*10)
        self.row=SimpleNamespace(ts_ns=0,spread=1.,close_ns=200_000_000_000,trade_date='2026-06-22')

    def obs(self,times,up):
        up=np.asarray(up,float)
        return pd.DataFrame(dict(ts_ns=(np.asarray(times)*1e9).astype(np.int64),p_up=up,p_down=.9-up,p_flat=.1))

    def test_half_tick_flat_quote_cost_is_220_for_either_direction(self):
        for side in SIDES:
            q=resolve(self.row,self.arrays,side,POLICIES['fixed8'])
            self.assertEqual(q['net_cny'],-220)
            self.assertEqual(q['fee_cny'],20)
            self.assertEqual(q['slippage_cny'],100)
            self.assertEqual(q['open_slippage_cny'],50)
            self.assertEqual(q['close_fee_cny'],0)
            np.testing.assert_allclose(q['entry_price']/TICK,round(q['entry_price']/TICK))

    def test_changing_costs_at_same_fills_improves_360(self):
        old=Costs(40,240,1)
        for side in SIDES:
            a=resolve(self.row,self.arrays,side,POLICIES['fixed8'],cost=old)
            b=resolve(self.row,self.arrays,side,POLICIES['fixed8'])
            self.assertEqual(b['net_cny']-a['net_cny'],360)
            self.assertEqual(b['exit_ns'],a['exit_ns'])

    def test_fractional_slippage_not_truncated_on_reversal(self):
        for side,up in [('short',.7),('long',.2)]:
            q=resolve(self.row,self.arrays,side,POLICIES['reverse60'],self.obs([1],[up]))
            self.assertEqual(q['net_cny'],-220)
            self.assertEqual(q['exit_ns'],1_500_000_000)
            self.assertEqual(q['reason'],'预测反向')

    def test_new_cost_changes_take_profit_trigger(self):
        arrays=tuple(a.copy() for a in self.arrays);arrays[1][4:]+=5;arrays[2][4:]+=5
        new=resolve(self.row,arrays,'long',POLICIES['fixed8'])
        old=resolve(self.row,arrays,'long',POLICIES['fixed8'],cost=Costs(40,240,1))
        self.assertEqual(new['reason'],'止盈');self.assertEqual(new['net_cny'],280)
        self.assertEqual(old['reason'],'到期');self.assertEqual(old['net_cny'],-80)

    def test_roundtrip_fee_and_slip_charged_once(self):
        for side in SIDES:
            q=resolve(self.row,self.arrays,side,POLICIES['follow120'],self.obs([1,2,3],[.3,.3,.3]))
            self.assertEqual(q['gross_cny']-q['fee_cny']-q['slippage_cny'],q['net_cny'])
            sign=1 if side=='long' else -1
            self.assertAlmostEqual(sign*(q['effective_exit_price']-q['effective_entry_price'])/TICK*TICK_VALUE-q['fee_cny'],q['net_cny'])

    def test_old_cost_reproduces_previous_price_engine(self):
        rng=np.random.default_rng(29);arrays=tuple(a.copy() for a in self.arrays)
        moves=np.cumsum(rng.integers(-1,2,len(arrays[0])));arrays[1][:]+=moves;arrays[2][:]+=moves
        for name in ['fixed8','fixed60','fixed120','trail120']:
            for side in SIDES:
                new=resolve(self.row,arrays,side,POLICIES[name],cost=Costs(40,240,1))
                old=previous_resolve(self.row,arrays,side,POLICIES[name])
                for field in ['entry_ns','exit_ns','trigger_ns','net_cny','path_min','path_max','path_drawdown','reason']:
                    self.assertEqual(new[field],old[field])
                self.assertAlmostEqual(new['effective_entry_price'],old['entry_price'])

    def test_confirmation_and_future_prefix(self):
        obs=self.obs([1,2,3,4,5,6],[.7,.7,.4,.7,.7,.7])
        q=resolve(self.row,self.arrays,'short',POLICIES['confirm120'],obs)
        self.assertEqual(q['trigger_ns'],6_000_000_000)
        future=tuple(a.copy() for a in self.arrays);future[1][15:]+=100;future[2][15:]+=100
        other=resolve(self.row,future,'short',POLICIES['confirm120'],obs)
        self.assertEqual(q['net_cny'],other['net_cny']);self.assertEqual(q['exit_ns'],other['exit_ns'])

    def test_invalid_costs_rejected(self):
        for field in ['open_cny','close_cny','slip_ticks']:
            for value in [-1,np.nan,np.inf]:
                with self.assertRaises(ValueError):Costs(**{field:value})

    def test_no_fill_no_cash_cost(self):
        q=resolve(self.row,tuple(a[:1] for a in self.arrays),'short',POLICIES['fixed60'])
        self.assertFalse(q['filled']);self.assertEqual(q['net_cny'],0)

    def test_exact_two_tick_drawback_triggers_with_point_two_fee(self):
        arrays=tuple(a.copy() for a in self.arrays)
        arrays[1][4:]+=5;arrays[2][4:]+=5
        arrays[1][6:]-=2;arrays[2][6:]-=2
        q=resolve(self.row,arrays,'long',POLICIES['trail120'])
        self.assertEqual(q['trigger_ns'],3_000_000_000)
        self.assertEqual(q['reason'],'移动止盈')
        self.assertEqual(q['net_cny'],80)


if __name__=='__main__':unittest.main()
