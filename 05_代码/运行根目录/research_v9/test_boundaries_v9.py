"""补充边界测试：冻结训练源码不变，只加强外部因果与成交检查。"""

import unittest
import numpy as np
import pandas as pd
from env_v9 import *
from data_v9 import labels
from policy_v9 import decisions,simulate,calibrate
from net_v9 import purge
from test_v9 import synthetic
from audit_v9 import trade_check,check_labels
from market import executable_labels
from model_v9 import fit,predict
from threadpoolctl import threadpool_limits


class BoundaryTests(unittest.TestCase):
    """覆盖纳秒精度、顺序标签隔离、信号持续性与实际损益。"""

    def test_independent_label_rebuild(self):
        s,books=synthetic(-1,12)
        d=labels(executable_labels(s,books,Fees()),books,Fees())
        counts=check_labels(d,books,Fees(),Execution())
        self.assertEqual(counts["label_values"],10)

    def test_barrier_independent_trade_audit(self):
        for sign in (-1,1):
            s,books=synthetic(sign)
            q=books["s"]
            q.loc[4:,"bid_price1"]-=sign*.5
            q.loc[4:,"ask_price1"]-=sign*.5
            policy={"mode":"confidence","confidence":.55,"take_profit":6.,"stop_loss":10.}
            t,a=simulate(s,books,Fees(),10,policy)
            self.assertEqual(trade_check(t,s,books,Fees(),10,policy,None,Execution()),1)

    def test_entry_timeout_does_not_look_ahead(self):
        s,books=synthetic()
        books["s"]=books["s"].iloc[[0,4,5,10,11]]
        t,a=simulate(s,books,Fees(),5,{"mode":"net","threshold":0.})
        self.assertEqual(a["entry_timeout"],1)
        self.assertEqual(a["unresolved_positions"],0)
        self.assertEqual(len(t),0)

    def test_persistence_only_past(self):
        s,_=synthetic()
        scores=pd.concat([s]*8,ignore_index=True)
        scores.ts_ns=np.arange(8,dtype=np.int64)*int(1e9)
        policy={"mode":"confidence","confidence":.55,"persistence":3.}
        actual=decisions(scores,5,policy)
        np.testing.assert_array_equal(actual.ts_ns,np.arange(3,8,dtype=np.int64)*int(1e9))
        prefix=decisions(scores.iloc[:5],5,policy)
        np.testing.assert_array_equal(prefix.ts_ns,actual.ts_ns.iloc[:2])
        scores.loc[4:,"context_id"]="new"
        np.testing.assert_array_equal(decisions(scores,5,policy).ts_ns,np.array([3,7],dtype=np.int64)*int(1e9))

    def test_purge_actual_late_exit(self):
        n=1000
        d=pd.DataFrame({"ts_ns":np.arange(n,dtype=np.int64)*int(1e9)})
        for h in HS:
            d[f"target_{h}_exit_ns"]=d.ts_ns+int(h*1e9)
        d.loc[0,"target_60_exit_ns"]=int(999e9)
        train,valid=purge(d,np.arange(n))
        self.assertNotIn(0,train)
        self.assertLess(int(d.ts_ns.iloc[train].max())+int(62e9),int(d.ts_ns.iloc[valid].min()))

    def test_future_data_not_used_in_calibration(self):
        s,books=synthetic()
        d=labels(executable_labels(s,books,Fees()),books,Fees())
        full=pd.concat([d,d],ignore_index=True)
        full.loc[1,"ts_ns"]=int(100e9)
        first=calibrate(s,full,5)
        full.loc[1,[f"target_{h}_{side}" for h in HS for side in SIDES]]=1e8
        second=calibrate(s,full,5)
        self.assertEqual(first,second)

    def test_model_fit_ignores_future_features_and_labels(self):
        """完整轻量模型拟合两次，未来数据剧变不能影响过去训练得到的预测。"""
        d=pd.read_parquet(OUT/"dataset.parquet").iloc[:1800].copy()
        d.loc[900:,"trade_date"]=DATES[1]
        features=SEQUENCE.copy()
        plan={"pool_features":features}
        config={"id":"unit_logistic","kind":"logistic","count":32,"recent":False,"window":0,"distribution_only":False}
        with threadpool_limits(limits=1):
            first=fit(config,d,DATES[:1],plan,1)
            changed=d.copy()
            changed.loc[900:,features]+=1e6
            changed.loc[900:,[f"target_{h}_{s}" for h in HS for s in SIDES]]=1e6
            second=fit(config,changed,DATES[:1],plan,1)
            pd.testing.assert_frame_equal(predict(first,d,np.arange(100)),predict(second,d,np.arange(100)))


if __name__=="__main__":
    unittest.main(verbosity=2)
