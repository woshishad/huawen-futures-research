"""第七版补充审计：保持原源码与预测不变，分别核对同设备和跨设备推理。"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research_v7"))
import audit_v7
from common import OUT, TARGETS, dump
from learners import predict as original_predict, NEURAL


def run():
    """同设备仍使用原误差上限；跨设备偏差单列，不替换回测保存预测。"""
    destination = ROOT / "output_v8"
    destination.mkdir(exist_ok=True)
    measurements = []
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    columns = [name.replace("target_", "pred_") for name in TARGETS]

    def audited_predict(bundle, data, rows, indexes, ages, device="cpu"):
        """加载冻结权重，同设备复现为硬检查，CPU误差须小于百分之一跳。"""
        cpu = original_predict(bundle, data, rows, indexes, ages, device="cpu")
        if bundle["config"]["kind"] not in NEURAL:
            return cpu
        trained = bundle["device_trained"]
        same = original_predict(bundle, data, rows, indexes, ages, device=trained)
        repeated = original_predict(bundle, data, rows, indexes, ages, device=trained)
        pd.testing.assert_frame_equal(same, repeated, check_exact=True)
        a, b = cpu[columns].to_numpy(), same[columns].to_numpy()
        delta = np.abs(a - b)
        assert np.isfinite(delta).all() and delta.max() < .01, "跨设备误差超过0.01跳，必须人工调查。"
        record = {"model": bundle["config"]["id"], "training_dates": bundle["training_dates"],
                  "validation_dates": sorted(data.iloc[rows].trade_date.unique()), "same_device": trained,
                  "cpu_gpu_max_ticks": float(delta.max()), "cpu_gpu_p99_ticks": float(np.quantile(delta, .99)),
                  "same_device_repeat_max_ticks": float(np.abs(same[columns] - repeated[columns]).max().max())}
        for j, h in enumerate((5, 8, 10)):
            left, right = a[:, 2*j:2*j+2], b[:, 2*j:2*j+2]
            record[f"direction_flips_{h}"] = int((left.argmax(1) != right.argmax(1)).sum())
            for threshold in (-6, -4, -2, 0, .5, 1, 2):
                record[f"threshold_flips_{h}_{threshold}"] = int(((left.max(1) > threshold) != (right.max(1) > threshold)).sum())
        measurements.append(record)
        dump(destination / "第七版跨设备数值审计.json", {"completed": False, "records": measurements})
        # 原审计仍以原atol/rtol比较同设备重算值和训练时保存的原预测。
        return same

    audit_v7.predict = audited_predict
    with threadpool_limits(limits=4):
        audit_v7.full_check(*audit_v7.prepared_check())
    dump(destination / "第七版跨设备数值审计.json", {
        "completed": True, "records": measurements, "same_device_original_tolerance": {"atol": .0002, "rtol": .00002},
        "cpu_gpu_economic_guard_ticks": .01, "saved_predictions_modified": False,
        "explanation": "同设备原容差复现且重复推理完全一致；CPU与CUDA浮点内核差异单列，原预测驱动交易复核。"})


if __name__ == "__main__":
    run()
