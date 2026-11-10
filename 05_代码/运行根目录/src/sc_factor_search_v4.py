"""固定模型下的因子组合搜索；验证分数只来自两个时间前推折。"""

import hashlib
import json
import numpy as np
import pandas as pd

from sc_models_v2 import BASIC_FEATURES
from sc_models_v3 import fit_model, predict_balanced
from sc_features_v2 import spaced_sample
from run_research_v3 import sampled_metrics

# 只改变因子集合，固定模型、样本权重、截尾、训练轮数和随机种子。
MODEL_SPEC = {"name": "固定LightGBM组合搜索", "kind": "lgb", "features": "base", "leaves": 7}
CORE = BASIC_FEATURES+[
    "pressure_divergence", "pressure_over_spread", "pressure_over_volatility",
    "mid_age", "zero_move_fraction_10s", "spread_mean_10s", "path_efficiency_10s",
    "log_depth_ratio_l1", "matched_book_flow_3s", "price_distance_imbalance_2",
    "depth_relative_30s", "last_mid_offset",
]
PACK_CATEGORIES = {
    "静态深度": ["盘口", "深度形态"],
    "历史订单流": ["订单流", "流动性变化"],
    "量价路径": ["量价", "波动", "价格路径"],
    "流动性时间": ["活跃度", "报价寿命", "流动性状态", "事件时间", "时段"],
    "压力持仓交互": ["持仓", "交互", "成交冲击", "条件交互", "压力历史"],
    "扫单曲线": ["扫单曲线"],
    "连续衰减": ["连续衰减"],
    "成交量时钟": ["成交量时钟"],
    "成交吸收": ["成交吸收"],
    "压力持续": ["压力持续"],
}


def build_packs(features, info):
    """因子组互斥且覆盖全部非核心因子，定义先于训练和评价冻结。"""
    packs = {name: [f for f in features if f not in CORE and info[f]["类别"] in categories]
             for name, categories in PACK_CATEGORIES.items()}
    covered = [f for group in packs.values() for f in group]+CORE
    if len(covered)!=len(set(covered)) or set(covered)!=set(features):
        raise ValueError("分组必须不重复且完整覆盖因子池。")
    return packs


def gain_redundancy_selection(train, pool, count, reference):
    """训练内树增益排序并剔除高相关冗余，验证标签不得传入此函数。"""
    gain = pd.Series(reference["model"].booster_.feature_importance(importance_type="gain"),
                     index=reference["features"])
    sample = spaced_sample(train[train.y8.notna()])
    variable = sample[pool].nunique()>1
    available = variable[variable].index.tolist()
    corr = sample[available].corr(method="spearman").abs().fillna(0)
    order = sorted(available, key=lambda f: (-float(gain.get(f, 0)), f))
    # 价差、压力、波动是固定锚点，其他因子按训练贡献和冗余增量进入。
    chosen = [f for f in ["spread", "imbalance_l1", "realized_vol_10s", "top_depth_log"] if f in available]
    for name in order:
        if name in chosen:
            continue
        if chosen and corr.loc[name, chosen].max()>=.95:
            continue
        chosen.append(name)
        if len(chosen)>=count:
            break
    # 按原字典顺序输出，避免列顺序成为额外隐含超参数。
    return [f for f in pool if f in chosen]


def candidate_key(features, selection_count=None):
    """稳定编号按配置内容计算，支持重复集合复用缓存。"""
    payload = json.dumps({"features": features, "selection_count": selection_count}, ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


class CombinationSearch:
    """有限预算的前向添加、后向删除、训练内去冗余组合实验。"""

    def __init__(self, data, features, info, output, max_candidates=72):
        """只接收截至17日的数据，结构上隔离18日和后三日标签。"""
        if set(data.trade_date)-{"2026-06-15", "2026-06-16", "2026-06-17"}:
            raise ValueError("组合搜索只允许前三日数据，禁止传入后续日期。")
        self.data, self.features, self.info, self.output = data, features, info, output
        self.max_candidates = max_candidates
        self.results, self.trace = {}, []
        self.references = {}
        self.folds = [(["2026-06-15"], "2026-06-16"), (["2026-06-15", "2026-06-16"], "2026-06-17")]

    def evaluate(self, label, features, stage, selection_count=None):
        """按两个前推折评价组合，缓存相同特征集合，不看任何留出标签。"""
        features = [f for f in self.features if f in features]
        key = candidate_key(features, selection_count)
        if key in self.results:
            self.trace.append({"stage": stage, "label": label, "candidate_id": key, "reused": True})
            return self.results[key]
        if len(self.results)>=self.max_candidates:
            raise RuntimeError("达到预先冻结的组合尝试上限，禁止自动扩大搜索。")
        folds, bundles = [], []
        for train_dates, validation_date in self.folds:
            train = self.data[self.data.trade_date.isin(train_dates)]
            validation = self.data[self.data.trade_date==validation_date]
            used = features
            if selection_count is not None:
                reference = self.references[validation_date]
                used = gain_redundancy_selection(train, features, selection_count, reference)
            bundle = fit_model(MODEL_SPEC, train, used, used, self.info)
            p = predict_balanced(bundle, validation)
            row = {"validation_date": validation_date, "training_dates": train_dates,
                   "features": used, "feature_count": len(used), "train_rows": bundle["train_rows"],
                   **sampled_metrics(validation, p, bundle["priors"])}
            folds.append(row)
            bundles.append(bundle)
            if features==self.features and selection_count is None:
                self.references[validation_date] = bundle
        scores = np.array([row["balanced_accuracy"] for row in folds])
        result = {"candidate_id": key, "label": label, "stage": stage, "pool": features,
                  "selection_count": selection_count, "folds": folds, "mean": float(scores.mean()),
                  "std": float(scores.std(ddof=0)), "score": float(scores.mean()-.25*scores.std(ddof=0)),
                  "mean_feature_count": float(np.mean([r["feature_count"] for r in folds]))}
        self.results[key] = result
        self.trace.append({"stage": stage, "label": label, "candidate_id": key, "reused": False})
        self.save()
        print(f"组合{len(self.results):02d} | {label} | {result['mean_feature_count']:.0f}因子 | 两折{scores[0]:.2%}/{scores[1]:.2%} | 分数{result['score']:.5f}", flush=True)
        return result

    def save(self):
        """每完成一个配置就写入完整轨迹，保存所有尝试而非仅赢家。"""
        (self.output/"search_candidates.json").write_text(json.dumps(list(self.results.values()), ensure_ascii=False, indent=2), encoding="utf-8")
        pd.DataFrame(self.trace).to_csv(self.output/"搜索路径.csv", index=False, encoding="utf-8-sig")
        rows = [{k: v for k, v in result.items() if k not in ("pool", "folds")} for result in self.results.values()]
        pd.DataFrame(rows).sort_values("score", ascending=False).to_csv(self.output/"组合验证排行榜.csv", index=False, encoding="utf-8-sig")

    @staticmethod
    def best(candidates):
        """先比较稳定性调整分数，完全同分时优先更少因子。"""
        return max(candidates, key=lambda r: (r["score"], -r["mean_feature_count"], r["candidate_id"]))

    def run(self, old61, old176, packs):
        """最多四轮前向、两轮后向，再比较固定五档去冗余规模。"""
        self.evaluate("全因子池", self.features, "固定基线")
        self.evaluate("第三版176因子", old176, "固定基线")
        self.evaluate("第二版61因子", old61, "固定基线")
        current = self.evaluate("核心28因子", CORE, "固定基线")
        chosen = []
        for iteration in range(4):
            available = [name for name in packs if name not in chosen]
            candidates = []
            for name in available:
                group_names = chosen+[name]
                pool = CORE+[f for g in group_names for f in packs[g]]
                result = self.evaluate("核心+"+"+".join(group_names), pool, f"前向{iteration+1}")
                candidates.append((name, result))
            winner = self.best([r for _, r in candidates])
            if winner["score"]<current["score"]+.0003:
                break
            chosen.append(next(name for name, r in candidates if r["candidate_id"]==winner["candidate_id"]))
            current = winner
        remaining = list(packs)
        current = self.evaluate("全因子池", self.features, "后向起点")
        for iteration in range(2):
            candidates = []
            for removed in remaining:
                groups = [g for g in remaining if g!=removed]
                pool = CORE+[f for g in groups for f in packs[g]]
                candidates.append((removed, self.evaluate("全池保留:"+"+".join(groups), pool, f"后向{iteration+1}")))
            winner = self.best([r for _, r in candidates])
            if winner["score"]<current["score"]-.0003:
                break
            remaining.remove(next(name for name, r in candidates if r["candidate_id"]==winner["candidate_id"]))
            current = winner
        for count in (32, 48, 64, 96, 128):
            self.evaluate(f"训练增益去冗余{count}", self.features, "训练内筛选", count)
        best = self.best(list(self.results.values()))
        near = [r for r in self.results.values() if r["score"]>=best["score"]-.001]
        compact = min(near, key=lambda r: (r["mean_feature_count"], -r["score"], r["candidate_id"]))
        self.save()
        return best, compact
