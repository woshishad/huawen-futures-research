"""第九版公共常量与旧管线只读接口，所有新增产物单独保存。"""

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research_v7"))
from common import DATES, META, Fees, Execution, TICK, TICK_VALUE, book_arrays, digest, read, dump
from preprocess import weights, fitted_scale, transform
from sc_features_v2 import spaced_sample
from sc_backtest_v2 import summarize

OUT = ROOT / "output_v9"
HS = (5, 8, 10, 30, 60)
SIDES = ("long", "short")
SEQUENCE = ["imbalance_l1", "imbalance_cum5", "micro_offset", "spread", "depth_log", "signed_flow_1s",
            "volume_1s", "oi_flow_1s", "momentum_1s", "ofi1_1s", "exec_last_gap", "realized_vol_10s",
            "v7_bid_add_3s", "v7_ask_add_3s", "v7_bid_remove_3s", "v7_ask_remove_3s"]


def eligible(d, h=60, ex=Execution()):
    """每个期限只以当前价差和预先已知的收盘时刻限制下单。"""
    return (d.spread <= ex.max_spread + 1e-6) & (d.close_ns - d.ts_ns > int(max(20,h+5)*1e9))


def targets(d):
    """标签只供拟合或评价，预测函数不调用本函数。"""
    return d[[f"target_{h}_{s}" for h in HS for s in SIDES]].to_numpy(float).reshape(-1,len(HS),2)


def classes(y):
    """七档幅度分类，正负半跳边界均归平盘；多空差的一半只用于标签分析。"""
    movement = (y[:,:,0]-y[:,:,1])/2
    result = np.searchsorted([-6.,-2.,-.5,.5,2.,6.], movement, side="left")
    result[movement == -.5] = 3
    return result.astype(np.int64)


def aggregate(p):
    """七档概率合并为跌、平、涨，保留概率而非把回归均值强制分档。"""
    return np.stack([p[...,:3].sum(-1),p[...,3],p[...,4:].sum(-1)],axis=-1)


def normalize(p):
    """数值防护不改变类顺序，归一化后才允许评价和置信度过滤。"""
    p = np.maximum(np.asarray(p,float),1e-9)
    return p / p.sum(axis=-1,keepdims=True)
