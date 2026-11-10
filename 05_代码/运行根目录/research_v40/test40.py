"""Behavioral counterexamples for within-window opportunity labels."""
import unittest

import numpy as np
import pandas as pd

from labels40 import NS, OpportunitySpec, session_labels


def toy():
    # Non-round real-world timestamps also catch accidental float conversion.
    origin = 1781269351468832965
    qt = origin + np.arange(25, dtype=np.int64) * (NS // 2)
    bid = np.full(len(qt), 100.)
    arrays = [qt, bid, bid + 1, np.ones(len(qt)), np.ones(len(qt))]
    meta = pd.DataFrame(dict(ts_ns=[origin], trade_date=['d'], session_id=['s'],
                             close_ns=[origin + 30 * NS], notional_cny=[10050.]))
    return meta, arrays


class OpportunityTests(unittest.TestCase):
    def test_transient_profit_counts_despite_losing_endpoint(self):
        m, a = toy()
        a[1][6], a[2][6] = 103, 104
        r = session_labels(m, a).iloc[0]
        self.assertEqual(r.opportunity10_long, 1)
        self.assertEqual(r.max_net_within10_long_cny, 80)
        self.assertEqual(r.first_profit_long_seconds, 3)
        self.assertEqual(r.first_profit_long_ns, a[0][6])
        self.assertEqual(r.max_net_long_ns, a[0][6])
        self.assertEqual(r.last_ns, a[0][20])
        self.assertLess((a[1][20] - a[2][1]) * 100 - 120, 0)

    def test_move_insufficient_to_cover_roundtrip_cost(self):
        m, a = toy()
        a[1][6], a[2][6] = 102, 103
        r = session_labels(m, a).iloc[0]
        self.assertEqual(r.opportunity10_either, 0)
        self.assertEqual(r.max_net_within10_long_cny, -20)
        self.assertTrue(pd.isna(r.first_profit_long_ns))

    def test_zero_net_is_not_profit(self):
        m, a = toy()
        a[1][6], a[2][6] = 103, 104
        spec = OpportunitySpec(open_fee_cny=100)
        r = session_labels(m, a, spec).iloc[0]
        self.assertEqual(r.max_net_within10_long_cny, 0)
        self.assertEqual(r.opportunity10_long, 0)

    def test_both_sides_can_have_opportunities(self):
        m, a = toy()
        a[1][6], a[2][6] = 103, 104
        a[1][12], a[2][12] = 97, 98
        r = session_labels(m, a).iloc[0]
        self.assertEqual(r.opportunity10_state, 'both')
        self.assertEqual(r.opportunity10_either, 1)
        self.assertEqual(r.max_net_within10_short_cny, 80)
        self.assertEqual(r.first_profit_short_seconds, 6)

    def test_deadline_inclusive_later_quotes_excluded(self):
        m, a = toy()
        a[1][20], a[2][20] = 103, 104
        a[1][21:], a[2][21:] = 110, 111
        r = session_labels(m, a).iloc[0]
        self.assertEqual(r.first_profit_long_seconds, 10)
        self.assertEqual(r.max_net_within10_long_cny, 80)
        a[1][20], a[2][20] = 100, 101
        r = session_labels(m, a).iloc[0]
        self.assertEqual(r.opportunity10_long, 0)

    def test_delayed_entry_uses_new_ask(self):
        m, a = toy()
        a[1][1:], a[2][1:] = 103, 104
        r = session_labels(m, a).iloc[0]
        self.assertEqual(r.opportunity10_long, 0)
        self.assertEqual(r.entry_long_ns, a[0][1])
        self.assertEqual(r.max_net_within10_long_cny, -220)

    def test_insufficient_exit_depth_does_not_create_hit(self):
        m, a = toy()
        a[1][6], a[2][6], a[3][6] = 103, 104, 0
        r = session_labels(m, a).iloc[0]
        self.assertEqual(r.opportunity10_long, 0)

    def test_no_exit_depth_is_unknown(self):
        m, a = toy()
        a[3][1:21] = 0
        r = session_labels(m, a).iloc[0]
        self.assertTrue(pd.isna(r.opportunity10_long))
        self.assertTrue(pd.isna(r.opportunity10_either))
        self.assertEqual(r.status_long, 'no_exit_depth')

    def test_cancelled_entry_is_zero_not_profitable(self):
        m, a = toy()
        a[4][1] = 0
        a[1][6], a[2][6] = 103, 104
        r = session_labels(m, a).iloc[0]
        self.assertEqual(r.opportunity10_long, 0)
        self.assertFalse(r.filled_long)
        self.assertEqual(r.status_long, 'not_filled')
        self.assertTrue(pd.isna(r.entry_long_ns))

    def test_wide_entry_is_cancelled(self):
        m, a = toy()
        a[2][1] = 105
        r = session_labels(m, a).iloc[0]
        self.assertEqual(r.opportunity10_state, 'none')
        self.assertFalse(r.filled_long)
        self.assertFalse(r.filled_short)

    def test_missing_end_or_internal_gap_is_unknown(self):
        for indices in [np.arange(18), np.r_[np.arange(4), np.arange(10, 25)]]:
            m, a = toy()
            r = session_labels(m, [v[indices] for v in a]).iloc[0]
            self.assertTrue(pd.isna(r.opportunity10_either))
            self.assertEqual(r.opportunity10_state, 'unknown')

    def test_crossing_session_close_is_unknown(self):
        m, a = toy()
        m['close_ns'] = m.ts_ns + 10 * NS
        r = session_labels(m, a).iloc[0]
        self.assertTrue(pd.isna(r.opportunity10_either))

    def test_witness_after_deadline_is_quality_only(self):
        m, a = toy()
        keep = np.arange(25) != 20
        a = [v[keep] for v in a]
        a[1][20], a[2][20] = 103, 104  # t+10.5 witness price must not enter max
        r = session_labels(m, a).iloc[0]
        self.assertEqual(r.opportunity10_long, 0)
        self.assertEqual(r.last_ns, a[0][20])

    def test_meta_index_and_row_order_preserved(self):
        m, a = toy()
        m.index = [42]
        r = session_labels(m, a)
        self.assertEqual(r.index.tolist(), [42])
        self.assertEqual(r.entry_long_ns.iloc[0], a[0][1])


if __name__ == '__main__':
    unittest.main(verbosity=2)
