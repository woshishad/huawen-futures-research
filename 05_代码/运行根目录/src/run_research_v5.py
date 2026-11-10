"""第五版：用户手动启动的模型、参数和预测/训练时间窗口比较。"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import argparse
import hashlib
import json
import time
from importlib.metadata import version
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, f1_score, log_loss
from threadpoolctl import threadpool_limits

from sc_data_research import ROOT, read_raw, prepare_stream, md_table, chinese_plot_style
from sc_features_v2 import spaced_sample, quote_lookup
from sc_models_v3 import CLASSES, natural_probabilities
from sc_inputs_v5 import INPUT_NAMES, input_catalog, temporal_inputs
from sc_models_v5 import (HORIZONS, SPECS, specs_for, make_config, restrict_training,
                          fit_candidate, predict_candidate)
from sc_backtest_v2 import summarize
from sc_backtest_v5 import simulate_horizon, select_threshold

DATES = ["2026-06-15", "2026-06-16", "2026-06-17", "2026-06-18", "2026-06-22", "2026-06-23", "2026-06-24"]
THRESHOLDS = [.1, .2, .3, .4, .5, .6]
META = ["ts_ns", "trade_date", "session_id", "session_name", "close_ns", "spread", "evaluation_anchor"]


def read_json(path):
    """读取UTF-8计划及冻结清单。"""
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path, value):
    """完整写入临时文件后替换，断电不将半份JSON当作完成检查点。"""
    temp = path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def csv(path, frame):
    """中文CSV使用带BOM编码。"""
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def load_feature_sets():
    """144项仅是四版验证赢家；176项是固定对照，不再用新结果筛选因子。"""
    chosen = read_json(ROOT/"output_v4/最佳因子组合.json")["features"]
    baseline = pd.read_csv(ROOT/"output_v3/因子字典.csv")["因子"].tolist()
    if len(chosen)!=144 or len(baseline)!=176:
        raise ValueError("历史因子清单发生变化，请显式更新实验设计。")
    return {"候选144": chosen, "基线176": baseline}


def make_plan(profile):
    """只读取结构及计算哈希，不加载训练数据或构造/拟合任何模型。"""
    features = load_feature_sets()
    data_path = ROOT/"output_v4/research_dataset.parquet"
    schema = pq.ParquetFile(data_path)
    needed = set(sum(features.values(), []))|set(META[:-1])|{"y5", "y8", "y10"}
    if not needed<=set(schema.schema_arrow.names):
        raise ValueError("缓存数据缺少需要的因子或多周期标签。")
    paths = [data_path, ROOT/"output_v4/最佳因子组合.json", ROOT/"output_v3/因子字典.csv",
             *sorted((ROOT/"sc(1)").glob("*.parquet"))]
    dictionary = pd.read_csv(ROOT/"output_v4/因子字典.csv").set_index("因子").to_dict("index")
    paths.append(ROOT/"output_v4/因子字典.csv")
    catalog = input_catalog(features, dictionary)
    specs = specs_for(profile)
    # 先以每类一个默认配置比较输入结构，再在各周期/输入模式内定向展开参数。
    initial_specs = specs_for("quick")
    configs = [make_config(s, f, h, input_mode=mode) for h in HORIZONS
               for mode, sets in catalog.items() for f in sets for s in initial_specs]
    parameter_budget = 48 if profile=="full" else 0
    return {"profile": profile, "features": features, "input_catalog": catalog,
            "specs": specs, "initial_configs": configs,
            "initial_config_count": len(configs), "max_config_count": len(configs)+parameter_budget+6,
            "horizons": list(HORIZONS), "search_dates": DATES[:3], "check_date": DATES[3], "later_dates": DATES[4:],
            "training_window_probe": "每个预测周期取前推排名前2配置，增加最近1交易日训练对照；最多6配置",
            "parameter_probe": "full档按每个周期及输入模式的前2配置展开同模型家族其余参数，最多48配置；quick档不展开",
            "temporal_lags": [1, 3, 10], "lag_tolerance_seconds": 2.,
            "selection_rule": "每个预测周期分别按两折平衡准确率均值-0.25*总体标准差排序，不能跨周期称同任务提升",
            "evaluation_seconds": 13, "evaluation_common_labels": ["y5", "y8", "y10"],
            "thresholds": THRESHOLDS, "latency": .1, "fee_per_side": 20,
            "boundary": "7日已见；144因子先前使用16/17日选型，因此模型比较不是嵌套独立验证",
            "rows": schema.metadata.num_rows,
            "versions": {p: version(p) for p in ["numpy", "pandas", "scikit-learn", "lightgbm", "catboost", "xgboost", "joblib"]},
            "input_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            "code_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT/"src").glob("*.py"))}}


def mark_evaluation(data):
    """指标用各周期共同可标记且相隔13秒的锚点；完整决策流一行不删。"""
    d = data.copy()
    sampled = spaced_sample(d[d[["y5", "y8", "y10"]].notna().all(axis=1)], seconds=13)
    d["evaluation_anchor"] = d.index.isin(sampled.index)
    return d


def make_scores(data, p, horizon):
    """仅将预测与标签并列保存；交易信号完全由预测分数产生。"""
    s = data[META].copy()
    s["target"] = data[f"y{horizon}"]
    s["horizon"] = horizon
    s["prediction"] = CLASSES[p.argmax(1)]
    for i, name in enumerate(("p_down", "p_flat", "p_up")):
        s[name] = p[:, i]
    s["long_score"], s["short_score"] = p[:, 2]-p[:, 0], p[:, 0]-p[:, 2]
    return s


def prediction_metrics(scores, priors):
    """仅同周期比较成绩；类别平衡分数经训练先验还原后报告对数损失。"""
    s = scores[scores.evaluation_anchor]
    y, prediction = s.target.to_numpy(int), s.prediction.to_numpy(int)
    matrix = confusion_matrix(y, prediction, labels=CLASSES)
    recall = np.diag(matrix)/np.maximum(matrix.sum(1), 1)
    p = s[["p_down", "p_flat", "p_up"]].to_numpy()
    return {"samples": len(s), "balanced_accuracy": float(recall.mean()),
            "macro_f1": float(f1_score(y, prediction, average="macro", labels=CLASSES, zero_division=0)),
            "accuracy": float((y==prediction).mean()), "down_recall": float(recall[0]),
            "flat_recall": float(recall[1]), "up_recall": float(recall[2]),
            "natural_logloss": float(log_loss(y, natural_probabilities(p, priors), labels=CLASSES))}


def rank_results(results, horizon):
    """周期内部排序；完全同分时按配置ID稳定排序，不访问后续日期。"""
    return sorted([r for r in results if r["config"]["horizon"]==horizon], key=lambda r: (-r["score"], r["config"]["id"]))


def search_one(config, data, catalog, out, resume):
    """每个配置完整跑完两折才提交检查点；续跑不会重新拟合已完成配置。"""
    checkpoint = out/"search"/f"{config['id']}.json"
    if resume and checkpoint.exists():
        saved = read_json(checkpoint)
        if saved["config"]!=config:
            raise ValueError("配置检查点内容不匹配。")
        if all((out/p).exists() for p in saved["prediction_files"]):
            for p, expected in saved["prediction_sha256"].items():
                if hashlib.sha256((out/p).read_bytes()).hexdigest()!=expected:
                    raise ValueError("检查点预测文件已改变，禁止静默续跑。")
            print(f"复用检查点 {config['id']}", flush=True)
            return saved
    if set(data.trade_date)-set(DATES[:3]):
        raise ValueError("搜索只能接收截至17日的数据。")
    folds, paths, hashes = [], [], {}
    for training_dates, day in [(DATES[:1], DATES[1]), (DATES[:2], DATES[2])]:
        train = restrict_training(data, training_dates, config["history"], day)
        target = data[data.trade_date==day]
        bundle = fit_candidate(config, train, catalog[config["input_mode"]][config["feature_set"]])
        scores = make_scores(target, predict_candidate(bundle, target), config["horizon"])
        filename = f"search/{config['id']}_{day}.parquet"
        # 搜索阶段只落盘共同评价锚点；最终候选另存全部决策，撮合不使用此稀疏表。
        scores[scores.evaluation_anchor].to_parquet(out/filename, index=False)
        paths.append(filename)
        hashes[filename] = hashlib.sha256((out/filename).read_bytes()).hexdigest()
        folds.append({"training_dates": bundle["training_dates"], "validation_date": day,
                      "train_rows": bundle["train_rows"], "priors": bundle["priors"].tolist(),
                      **prediction_metrics(scores, bundle["priors"])})
    ba = np.array([f["balanced_accuracy"] for f in folds])
    result = {"config": config, "folds": folds, "mean": float(ba.mean()), "std": float(ba.std()),
              "score": float(ba.mean()-.25*ba.std()), "prediction_files": paths, "prediction_sha256": hashes}
    dump(checkpoint, result)
    print(f"{config['id']} | {config['feature_set']} | {config['input_mode']} | {config['horizon']}秒 | {config['spec']['name']} | {config['history']} | {ba[0]:.2%}/{ba[1]:.2%}", flush=True)
    return result


def save_search_table(results, out):
    """所有搜索配置均保留，禁止只报告最好模型。"""
    rows = []
    for r in results:
        c = r["config"]
        rows.append({"id": c["id"], "horizon": c["horizon"], "feature_set": c["feature_set"],
                     "input_mode": c["input_mode"],
                     "model": c["spec"]["name"], "history": c["history"],
                     "fold16": r["folds"][0]["balanced_accuracy"], "fold17": r["folds"][1]["balanced_accuracy"],
                     "mean": r["mean"], "std": r["std"], "score": r["score"]})
    csv(out/"全部模型参数搜索.csv", pd.DataFrame(rows).sort_values(["horizon", "score"], ascending=[True, False]))


def make_report(out, profile, frozen, comparisons, trading, summary, distribution):
    """报告三个不同预测任务，不把任务难度变化误写为同任务模型提升。"""
    selected_rows = []
    for h, item in frozen["winners"].items():
        c = item["config"]
        selected_rows.append({"周期秒": int(h), "因子组": c["feature_set"], "模型": c["spec"]["name"],
                              "输入模式": INPUT_NAMES[c["input_mode"]],
                              "训练窗口": c["history"], "前推均分": item["mean"], "稳定性分数": item["score"]})
    view = comparisons[comparisons.stage.isin(["检查18", "后三日回溯"])][["horizon", "role", "model", "input_mode", "input_columns", "history", "stage", "samples", "balanced_accuracy", "macro_f1"]].copy()
    view.columns = ["周期秒", "角色", "模型", "输入模式", "输入列数", "训练窗口", "阶段", "样本数", "平衡准确率", "宏F1"]
    tv = trading[trading.role.str.contains("周期内赢家")][["horizon", "stage", "trades", "net_cny", "avg_ticks", "mtm_drawdown"]].copy()
    tv.columns = ["周期秒", "阶段", "笔数", "净收益元", "单笔净跳", "盯市回撤元"]
    text = f"""# 模型、超参数与时间窗口研究（第五版，{profile}）

## 研究边界

144因子是第四版搜索赢家，但此前后续回溯弱于176因子基线，不能称为稳定最优。
本轮固定这两组因子，比较不同模型、超参数、输入时间结构及5/8/10秒预测任务，不再继续筛选因子。
使用全部训练日的扩展训练窗，与最近1个完整交易日的训练窗分别比较。

四种输入结构：

| 输入模式 | 每次预测输入 | 含义 |
| --- | --- | --- |
| snapshot | 当前34项静态盘口及最新成交偏离 | 真正不使用历史滚动信息的截面对照，144/176共有，因此只跑一份 |
| summary | 当前一行144或176项因子 | 包含历史滚动统计，和前几版一致，不是纯静态截面 |
| sequence_3s | 当前、t-1秒、t-3秒的完整因子向量 | 多个时间截面联合输入，共3帧，另带历史年龄和缺失标记 |
| sequence_10s | 当前、t-1秒、t-3秒、t-10秒完整因子向量 | 多个时间截面联合输入，共4帧，另带历史年龄和缺失标记 |

多时间输入拼成树/线性模型可处理的宽向量，不是深度学习，也不称为循环神经网络。
每帧仍可包含滚动统计，因此10秒截面跨度不等于信息历史最多10秒，某些帧内统计可追溯60秒。
历史帧取t-lag之前最近已观察决策，额外匹配误差最多2秒，不能取之后更近的记录。
遇到异常/超过5秒断流，帧匹配不得跨片段；缺帧填0并附missing标记，不删除当前决策。

共完成{summary['candidate_count']}个配置、每配置2折前推。先用8类模型各一个默认参数跑完输入结构对照，
完整档再对每个周期、每种输入结构的前2名展开同模型家族其他参数，最多48个额外配置；
最后对每个周期前2名增加最近1日训练对照，最多额外6个配置。
每个周期分别冻结赢家，没有跨周期挑一个最高准确率作为“整体最优”。

7日均已研究过，且144因子曾使用16/17日选型。因此本轮不具备嵌套独立验证，
扩大模型和参数搜索可能继续拟合这些日期。真实未见日验证仍然缺失。

## 冻结选择

{md_table(pd.DataFrame(selected_rows))}

三类阈值均为中间价变动至少1跳，匹配首条t+预测秒数后的报价，容差2秒。
中间价仅定义标签，不参与实际成交。不同预测周期的类别难度不同，分布如下：

{md_table(distribution)}

## 同口径预测结果

{md_table(view)}

![周期与模型](output_v5/{profile}/周期模型对比.png)

每周期都保留144/176因子的LightGBM历史统计基线，以及静态、176因子3帧/4帧基线，
判断同任务下输入结构的增量。大维度不自动意味着更强，必须检查冻结后结果。
评价使用5/8/10秒均可标记、真实间隔至少13秒的共同锚点，避免10秒加2秒标签容差的重叠。
因此第五版指标不能直接与第三、四版的10秒间隔指标相减；请比较本版重新计算的基线。
标签缺失和锚点筛选仅用于训练/指标，回测使用完整决策流，不据未来可用性删开仓点。
模型分数来自平衡类别训练，对数损失使用训练先验还原概率，未宣称完成独立概率校准。

## 回测与门控

预测5/8/10秒时，退出指令分别在信号后5/8/10秒产生，再加100毫秒延迟。
买入卖一、卖出买一，最小跳动0.1，乘数1000，每边20元手续费；入场超过2秒取消，
异常延迟退出不删交易，未平仓必须标记。回撤包含持仓逐快照盯市。
17日采用16日校准阈值，18日校准最终阈值，两日均至少30笔、净盈利且无未平仓才放行。
注意17日已经参与模型选择，其交易检查不是独立测试，门控只是离线研究筛查。

{md_table(tv)}

实际门控：{json.dumps(summary['decisions'], ensure_ascii=False)}。
候选交易和实际门控交易分别保存，不把诊断收益当作已执行策略收益。
不按照后三日收益更换模型或预测周期，所有周期收益单独呈现。

## 可复现产物

`experiment_plan.json`保存参数与哈希，`search/`保存所有配置两折结果，
`frozen_history_probes.json`保存最近1日对照范围，`frozen_selection.json`保存各周期赢家，
`models/`、`predictions/`、`trades/`保存模型、全部决策预测及逐笔成交。
中断后用相同命令加`--resume`恢复搜索；输入或代码改变会拒绝复用检查点。
最终少量模型训练和报告生成阶段会重做，旧版产物不覆盖。

审计命令：`/home/pc/miniconda3/envs/quant-research-wsl/bin/python src/audit_v5.py --profile {profile}`。
审计只做加载推理与核对，不拟合模型。
"""
    (ROOT/f"模型参数与时间窗口报告_{profile}.md").write_text(text, encoding="utf-8")


def run(profile, resume=False, plan_only=False):
    """只有用户启动且未指定plan-only时才允许进入训练。"""
    plan = make_plan(profile)
    if plan_only:
        print(json.dumps({"profile": profile, "feature_counts": {k: len(v) for k, v in plan["features"].items()},
                          "input_dimensions": {m: {k: len(v) for k, v in sets.items()} for m, sets in plan["input_catalog"].items()},
                          "model_types": len({s["kind"] for s in plan["specs"]}), "parameter_configs": len(plan["specs"]),
                          "horizons": plan["horizons"], "initial_configs": plan["initial_config_count"],
                          "max_configs": plan["max_config_count"], "rows": plan["rows"],
                          "training_started": False, "boundary": plan["boundary"]}, ensure_ascii=False, indent=2))
        return
    start = time.time()
    out = ROOT/"output_v5"/profile
    plan_path = out/"experiment_plan.json"
    if plan_path.exists():
        if not resume:
            raise FileExistsError("已存在本档实验；请使用--resume续跑，或自行归档旧产物后重新开始。")
        if read_json(plan_path)!=plan:
            raise ValueError("代码、依赖或输入已改变，不能复用旧检查点。")
    out.mkdir(parents=True, exist_ok=True)
    for name in ["search", "models", "predictions", "trades"]:
        (out/name).mkdir(exist_ok=True)
    dump(plan_path, plan)
    raw_stream = prepare_stream(read_raw())
    data = temporal_inputs(pd.read_parquet(ROOT/"output_v4/research_dataset.parquet"), raw_stream, plan["features"])
    data = mark_evaluation(data)
    if sorted(data.trade_date.unique())!=DATES:
        raise ValueError("交易日期已变更。")
    catalog = plan["input_catalog"]
    search_data = data[data.trade_date.isin(DATES[:3])]
    print(f"计划已冻结：{profile}，初始{plan['initial_config_count']}配置，最多{plan['max_config_count']}配置；未启动其他版本训练。", flush=True)
    results = []
    for config in plan["initial_configs"]:
        results.append(search_one(config, search_data, catalog, out, resume))
        save_search_table(results, out)
    parameter_probes = {}
    if profile=="full":
        for horizon in HORIZONS:
            for mode in catalog:
                seeds = [r for r in rank_results(results, horizon) if r["config"]["input_mode"]==mode][:2]
                for seed in seeds:
                    c = seed["config"]
                    for spec in plan["specs"]:
                        if spec["kind"]==c["spec"]["kind"] and spec!=c["spec"]:
                            probe = make_config(spec, c["feature_set"], horizon, input_mode=mode)
                            parameter_probes[probe["id"]] = probe
    done_ids = {r["config"]["id"] for r in results}
    parameter_probes = [p for i, p in parameter_probes.items() if i not in done_ids]
    if len(parameter_probes)>48:
        raise ValueError("参数展开超出冻结预算。")
    dump(out/"frozen_parameter_probes.json", parameter_probes)
    for config in parameter_probes:
        results.append(search_one(config, search_data, catalog, out, resume))
        save_search_table(results, out)
    probes = []
    for horizon in HORIZONS:
        for result in rank_results(results, horizon)[:2]:
            c = result["config"]
            probes.append(make_config(c["spec"], c["feature_set"], horizon, history="last1", input_mode=c["input_mode"]))
    dump(out/"frozen_history_probes.json", probes)
    for config in probes:
        results.append(search_one(config, search_data, catalog, out, resume))
        save_search_table(results, out)
    winners = {str(h): rank_results(results, h)[0] for h in HORIZONS}
    frozen = {"winners": winners, "selected_using": DATES[1:3], "not_used_in_this_search": DATES[3:],
              "candidate_count": len(results), "feature_selection_boundary": plan["boundary"]}
    dump(out/"frozen_selection.json", frozen)
    print("三个周期的赢家均已冻结，开始18日检查及交易阈值校准。", flush=True)
    chosen = {}
    for h in HORIZONS:
        c = winners[str(h)]["config"]
        chosen[c["id"]] = {"config": c, "roles": ["周期内赢家"]}
        # 每周期保留176因子的两种多时间长度、历史统计单行和纯截面对照。
        baselines = [(mode, next(iter(sets)) if mode=="snapshot" else "基线176") for mode, sets in catalog.items()]
        baselines.append(("summary", "候选144"))
        for mode, feature_set in baselines:
            baseline = make_config(SPECS[0], feature_set, h, input_mode=mode)
            item = chosen.setdefault(baseline["id"], {"config": baseline, "roles": []})
            item["roles"].append(f"{feature_set}/{INPUT_NAMES[mode]}基线")
    books = quote_lookup(raw_stream)
    by_id = {r["config"]["id"]: r for r in results}
    comparison, trades, grids, gates, thresholds, bundles = [], [], [], {}, {}, {}
    for identifier, item in chosen.items():
        config, role = item["config"], "、".join(item["roles"])
        h = config["horizon"]
        meta = {"id": identifier, "horizon": h, "role": role, "feature_set": config["feature_set"],
                "input_mode": config["input_mode"], "input_columns": len(catalog[config["input_mode"]][config["feature_set"]]),
                "model": config["spec"]["name"], "history": config["history"]}
        early = []
        for dates, day in [(DATES[:1], DATES[1]), (DATES[:2], DATES[2])]:
            train = restrict_training(data, dates, config["history"], day)
            target = data[data.trade_date==day]
            bundle = fit_candidate(config, train, catalog[config["input_mode"]][config["feature_set"]])
            scores = make_scores(target, predict_candidate(bundle, target), h)
            scores.to_parquet(out/"predictions"/f"前推{day[-2:]}_{identifier}.parquet", index=False)
            early.append(scores)
            actual = prediction_metrics(scores, bundle["priors"])
            expected = next(f for f in by_id[identifier]["folds"] if f["validation_date"]==day)
            if abs(actual["balanced_accuracy"]-expected["balanced_accuracy"])>1e-9:
                raise ValueError("固定模型重算与搜索结果不同，请检查算法确定性或输入漂移。")
        first_threshold, _, grid16 = select_threshold(early[0], books, THRESHOLDS, h)
        grids.append(grid16.assign(id=identifier, stage="校准16", horizon=h))
        tr17, au17 = simulate_horizon(early[1], books, first_threshold, h)
        r17 = summarize(tr17, au17)
        train = restrict_training(data, DATES[:3], config["history"], DATES[3])
        val = data[data.trade_date==DATES[3]]
        bundle = fit_candidate(config, train, catalog[config["input_mode"]][config["feature_set"]])
        bundles[identifier] = bundle
        joblib.dump(bundle, out/"models"/f"{identifier}.joblib")
        scores = make_scores(val, predict_candidate(bundle, val), h)
        scores.to_parquet(out/"predictions"/f"检查18_{identifier}.parquet", index=False)
        comparison.append({**meta, "stage": "检查18", **prediction_metrics(scores, bundle["priors"])})
        threshold, passed, grid = select_threshold(scores, books, THRESHOLDS, h)
        thresholds[identifier] = threshold
        gates[identifier] = bool(passed and r17["trades"]>=30 and r17["net_cny"]>0 and r17["unresolved_positions"]==0)
        grids.append(grid.assign(id=identifier, stage="校准18", horizon=h))
        tr18, au18 = simulate_horizon(scores, books, threshold, h)
        for stage, tr, au, th in [("前推17", tr17, au17, first_threshold), ("检查18", tr18, au18, threshold)]:
            csv(out/"trades"/f"{stage}_{identifier}.csv", tr)
            trades.append({**meta, "stage": stage, "threshold": th, **summarize(tr, au)})
    dump(out/"frozen_trading.json", {"chosen": chosen, "thresholds": thresholds, "gates": gates})
    csv(out/"全部交易阈值.csv", pd.concat(grids, ignore_index=True))
    retro = data[data.trade_date.isin(DATES[4:])]
    decisions, gated_results = {}, {}
    for identifier, bundle in bundles.items():
        config = bundle["config"]
        h = config["horizon"]
        meta = {"id": identifier, "horizon": h, "role": "、".join(chosen[identifier]["roles"]),
                "input_mode": config["input_mode"], "input_columns": len(bundle["features"]),
                "feature_set": config["feature_set"], "model": config["spec"]["name"], "history": config["history"]}
        scores = make_scores(retro, predict_candidate(bundle, retro), h)
        scores.to_parquet(out/"predictions"/f"后三日回溯_{identifier}.parquet", index=False)
        comparison.append({**meta, "stage": "后三日回溯", **prediction_metrics(scores, bundle["priors"])})
        for day, group in scores.groupby("trade_date"):
            comparison.append({**meta, "stage": day, **prediction_metrics(group, bundle["priors"])})
        tr, au = simulate_horizon(scores, books, thresholds[identifier], h)
        csv(out/"trades"/f"后三日回溯_{identifier}.csv", tr)
        trades.append({**meta, "stage": "后三日回溯", "threshold": thresholds[identifier], **summarize(tr, au)})
        if identifier==winners[str(h)]["config"]["id"]:
            gated, ga = simulate_horizon(scores, books, thresholds[identifier], h, enabled=gates[identifier])
            csv(out/"trades"/f"实际门控{h}秒.csv", gated)
            gated_results[str(h)] = summarize(gated, ga)
            decisions[str(h)] = "研究门控通过，仍需未见数据验证" if gates[identifier] else "不交易"
    compare, trade_table = pd.DataFrame(comparison), pd.DataFrame(trades)
    csv(out/"冻结模型预测比较.csv", compare)
    csv(out/"冻结模型交易比较.csv", trade_table)
    distribution = []
    for stage, target in [("训练15至17", search_data), ("检查18", data[data.trade_date==DATES[3]]), ("后三日回溯", retro)]:
        d = target[target.evaluation_anchor]
        for h in HORIZONS:
            distribution.append({"区间": stage, "周期秒": h, "共同样本数": len(d),
                                 **{name: float((d[f'y{h}']==c).mean()) for name, c in [("下跌比例", -1), ("中性比例", 0), ("上涨比例", 1)]}})
    distribution = pd.DataFrame(distribution)
    csv(out/"周期标签分布.csv", distribution)
    summary = {"profile": profile, "candidate_count": len(results), "winners": {h: w["config"] for h, w in winners.items()},
               "decisions": decisions, "gated_trading": gated_results, "boundary": plan["boundary"],
               "elapsed_seconds_this_invocation": time.time()-start}
    dump(out/"summary.json", summary)
    chinese_plot_style()
    fig, ax = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    for axis, h in zip(ax, HORIZONS):
        v = compare[(compare.horizon==h)&(compare.stage=="后三日回溯")]
        axis.bar(np.arange(len(v)), v.balanced_accuracy*100, color="#287c8e")
        labels = ["赢家" if "周期内赢家" in row.role else f"{row.feature_set}\n{row.input_mode}" for row in v.itertuples()]
        axis.set_xticks(np.arange(len(v)), labels, rotation=35, ha="right", fontsize=8)
        axis.set(title=f"{h}秒预测任务", ylabel="平衡准确率（%）")
    fig.tight_layout()
    fig.savefig(out/"周期模型对比.png", dpi=150)
    plt.close(fig)
    make_report(out, profile, frozen, compare, trade_table, summary, distribution)
    print(compare[compare.stage.isin(["检查18", "后三日回溯"])][["horizon", "role", "model", "stage", "balanced_accuracy", "macro_f1"]].to_string(index=False), flush=True)
    print(f"完成：模型参数与时间窗口报告_{profile}.md，耗时{time.time()-start:.1f}秒。", flush=True)


def main():
    """显式区分仅检查计划与实际训练，默认不自动恢复或覆盖已有实验。"""
    parser = argparse.ArgumentParser(description="固定因子集的模型/参数/时间窗口比较")
    parser.add_argument("--profile", choices=["quick", "full"], default="full")
    parser.add_argument("--plan-only", action="store_true", help="只核对环境和计划，不训练、不生成实验输出")
    parser.add_argument("--resume", action="store_true", help="校验哈希后复用已完成搜索检查点")
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        run(args.profile, resume=args.resume, plan_only=args.plan_only)


if __name__ == "__main__":
    main()
