"""图形因子消融与事件专家，沿用旧分解模型及训练内预处理。"""

from common13 import *
from model11 import fit, predict, calibrator, apply_calibration


def configurations():
    """有限四组对照，事件基线用于分清收益来自取样还是新增因子。"""
    return [dict(id="cat_added_all",kind="cat",event=False,added=True),
            dict(id="cat_event_base",kind="cat",event=True,added=False),
            dict(id="cat_event_added",kind="cat",event=True,added=True),
            dict(id="lgb_event_added",kind="lgb",event=True,added=True)]


def train(config, data, labels, days, next_ns, new_features):
    """事件训练仅用当时可知门控；未触发事件的预测回退到旧全局模型。"""
    keep = data.v13_event.to_numpy(bool) if config["event"] else np.ones(len(data), bool)
    subset, lab = data[keep].reset_index(drop=True), labels[keep].reset_index(drop=True)
    names = PLAN11["features"]+(new_features if config["added"] else [])
    b = fit(config, subset, lab, days, names, next_ns)
    b["event"] = config["event"]
    b["feature_pool"] = names
    return b


def infer(bundle, data, baseline):
    """输出完整决策流；不按未来标签或实际是否成交删掉困难时点。"""
    np.testing.assert_array_equal(data.ts_ns.to_numpy(), baseline.ts_ns.to_numpy())
    keep = data.v13_event.to_numpy(bool) if bundle["event"] else np.ones(len(data), bool)
    s = baseline.copy().reset_index(drop=True)
    if keep.any():
        current = predict(bundle, data[keep])
        for name in current.columns:
            if name not in META:
                s.loc[keep,name] = current[name].to_numpy()
    s["expert_active"] = keep
    return s


def calibrate(history, labels):
    """只校准历史前推的专家活动区，安静区保持原全局模型校准不变。"""
    active = history[history.expert_active].reset_index(drop=True)
    return calibrator(active, labels) if len(active) else None


def adjust(scores, cal, baseline):
    """只替换事件专家的概率；非事件区严格复用已冻结参考输出。"""
    np.testing.assert_array_equal(scores.ts_ns, baseline.ts_ns)
    result = baseline.copy().reset_index(drop=True)
    active = scores.expert_active.to_numpy(bool)
    if active.any():
        transformed = apply_calibration(scores[active].reset_index(drop=True), cal)
        for name in baseline.columns:
            if name not in META:
                result.loc[active, name] = transformed[name].to_numpy()
    result["expert_active"] = active
    return result
