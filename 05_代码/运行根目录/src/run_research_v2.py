"""第二版完整研究：先审计数据，再固定实验方案、挖掘因子和比较模型。"""

import hashlib
import json
import os
import platform
import time
from importlib.metadata import version
from pathlib import Path

# 限制数学库并发，避免多模型比较占满整台机器。
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import balanced_accuracy_score, f1_score
from threadpoolctl import threadpool_limits

from sc_data_research import ROOT, OUT, read_raw, prepare_stream, run_eda, md_table, chinese_plot_style
from sc_features_v2 import FEATURE_INFO, make_decisions, quote_lookup, add_labels, spaced_sample
from sc_models_v2 import MODELS, fit_candidate, predict_candidate, thresholds_for, factor_diagnostics
from sc_backtest_v2 import simulate, summarize, select_threshold


def dump_json(path, value):
    """以中文可读、无非标准无穷值的方式保存结构化结果。"""
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str, allow_nan=False), encoding="utf-8")


def classification_report(scores):
    """真实相隔至少10秒抽样，回归模型的类别仅作粗略诊断。"""
    d = spaced_sample(scores[scores.y8.notna()])
    return {"classification_n": len(d), "balanced_accuracy": balanced_accuracy_score(d.y8, d.class_prediction),
            "macro_f1": f1_score(d.y8, d.class_prediction, average="macro")}


def economic_diagnostics(data):
    """描述方向标签与可成交收益的差别，机会比例只作事后标签统计。"""
    rows = []
    for date, group in data.groupby("trade_date", sort=True):
        g = group.dropna(subset=["move8", "net_long", "net_short"])
        rows.append({"交易日": date, "可标记样本": len(g),
                     "8秒绝对变动中位跳": g.move8.abs().median(),
                     "8秒绝对变动90分位跳": g.move8.abs().quantile(.9),
                     "中位价差跳": g.spread.median(),
                     "做多平均净跳": g.net_long.mean(), "做空平均净跳": g.net_short.mean(),
                     "事后做多盈利比例": (g.net_long>0).mean(),
                     "事后做空盈利比例": (g.net_short>0).mean()})
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "标签经济性.csv", index=False, encoding="utf-8-sig")
    return frame


def save_trades(trades, name):
    """同时保存整数纳秒和可读时间，便于逐笔复核。"""
    out = trades.copy()
    for c in ["decision_ns", "entry_ns", "exit_ns"]:
        out[c.replace("_ns", "_time")] = pd.to_datetime(out[c], unit="ns", utc=True).dt.tz_convert("Asia/Shanghai")
    out.to_csv(OUT / "trades" / f"{name}.csv", index=False, encoding="utf-8-sig")


def paired_block_bootstrap(scores, selected_trades, base_trades):
    """按相同时段内5分钟块重采样净收益差，保留有决策但未交易的零收益块。

    该区间仅描述已观察三日内部的块波动，不代表跨交易日泛化置信区间。
    """
    blocks = scores[["session_id", "ts_ns"]].copy()
    blocks["block"] = blocks.ts_ns//int(300e9)
    blocks = blocks[["session_id", "block"]].drop_duplicates().set_index(["session_id", "block"])
    for name, trades in [("candidate", selected_trades), ("base", base_trades)]:
        t = trades.copy()
        t["block"] = t.decision_ns//int(300e9)
        blocks[name] = t.groupby(["session_id", "block"]).net_cny.sum().reindex(blocks.index, fill_value=0)
    diff = blocks.candidate.to_numpy()-blocks.base.to_numpy()
    rng = np.random.default_rng(42)
    draws = rng.choice(diff, size=(2000, len(diff)), replace=True).sum(1)
    return {"block_count": len(diff), "candidate_minus_base_cny": float(diff.sum()),
            "conditional_block_interval_95": [float(v) for v in np.quantile(draws, [.025, .975])],
            "limitation": "三日内部、固定策略下5分钟块的条件区间；不代表新交易日或模型选择后的统计显著性"}


def plot_results(comparison, trades, factors):
    """用中文图展示验证与后续表现、累计收益和训练因子关联。"""
    chinese_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    val = comparison[comparison.split == "验证18"].set_index("model")
    later = comparison[comparison.split == "回溯留出三日"].set_index("model")
    x = np.arange(len(MODELS))
    axes[0].bar(x-.18, val.loc[MODELS, "net_cny"], .36, label="验证日")
    axes[0].bar(x+.18, later.loc[MODELS, "net_cny"], .36, label="后续三日回溯")
    axes[0].set_xticks(x, MODELS, rotation=70, ha="right")
    axes[0].set(title="固定阈值下候选交易净收益", ylabel="元，每次1手")
    axes[0].legend()
    for name, t in trades.items():
        axes[1].step(np.arange(len(t)+1), np.r_[0, t.net_cny.cumsum()], where="post", label=name)
    axes[1].set(title="后续三日诊断累计收益", xlabel="已平仓笔数", ylabel="元")
    axes[1].legend(fontsize=8)
    view = factors.head(10).iloc[::-1]
    axes[2].barh(view.feature, view["mean"])
    axes[2].set(title="训练日因子平均秩相关（10秒取样）", xlabel="与8秒价格变动的秩相关")
    for ax in axes[:2]:
        ax.axhline(0, color="black", lw=.6)
    fig.tight_layout()
    fig.savefig(OUT / "模型与因子对比.png", dpi=150)
    plt.close(fig)


def generate_report(summary, counts, ic, comparison, cost, inner, label_stats, economics):
    """生成包含审计问题、修复、实验边界和所有模型结果的中文报告。"""
    view = comparison[comparison.split.isin(["验证18", "回溯留出三日"])].copy()
    view = view[["model", "split", "threshold", "trades", "net_cny", "avg_ticks", "win_rate", "mtm_drawdown", "late_exits"]]
    view.columns = ["模型", "区间", "阈值", "笔数", "净收益元", "单笔净跳", "胜率", "盯市回撤元", "延迟退出"]
    factor_view = ic.head(12)[["feature", "mean", "std", "same_sign_days"]].copy()
    factor_view.columns = ["训练因子", "平均秩相关", "跨日标准差", "同号天数"]
    count_view = counts.rename(columns={"trade_date": "交易日"})
    inner_view = inner[["model", "threshold", "trades", "net_cny", "avg_ticks", "mtm_drawdown"]].copy()
    inner_view.columns = ["模型", "阈值", "笔数", "净收益元", "单笔净跳", "盯市回撤元"]
    class_view = comparison[(comparison.split == "回溯留出三日") & ~comparison.model.str.contains("净收益")]
    class_view = class_view[["model", "classification_n", "balanced_accuracy", "macro_f1"]].copy()
    class_view.columns = ["模型", "相隔至少10秒的样本数", "平衡准确率", "宏平均F1"]
    selected = summary["selected_model"]
    retrospective = summary["selected_retrospective"]
    text = f"""# 数据审查、因子扩展与多模型比较（二版）

## 研究结论

在验证期至少30笔的模型中，选出的诊断候选为 **{selected}**，扩展因子数 **{summary['feature_count']}**；实际门控为 **{summary['decision']}**。
候选在后续三日的诊断净收益为 **{retrospective['net_cny']:,.0f} 元**，共 {retrospective['trades']} 笔，
单笔 {retrospective['avg_ticks']:.3f} 跳，逐快照盯市最大回撤 {retrospective['mtm_drawdown']:,.0f} 元。
实际执行门控后的三日交易数 {summary['gated_retrospective']['trades']}，净收益 {summary['gated_retrospective']['net_cny']:,.0f} 元。
零交易回归模型不作为“最佳可交易模型”参加排名；减少交易降低总亏损也不等于单笔优势改善。

7 天结果在上一版已经被查看，本轮属于**已见数据上的回溯改进实验**。程序按日隔离参数学习，
但不能把后续三日重新叫作全新、独立的最终测试，也不能用当前较好模型反复改参数直至回测盈利。

## 先研究数据形态

详见 [数据研究报告](数据研究报告.md) 与 `output_v2/字段结构.csv`、`逐时段数据形态.csv`。
原始数据 282,422 行、65 列，常量列 25 个；委托笔数等大量字段全零。
`seq` 跨时段复用，不等于重复快照。接收时钟存在相对行情时钟的负偏移，不能当精确网络延迟。
4条行情时间缺失均位于午夜：时段判断回退到本条接收时间并记录标志，保留有效夜盘快照。
所有研究先按接收时间排序，按行情携带的交易时间识别时段；不同自然日期的夜盘仍归同一交易日。
06-22 只有日盘，市场状态与包含夜盘的训练日不同。交易时段内超过5秒的间隔共1,609个。

![数据形态](output_v2/数据形态.png)

## 审计发现与修复

| 原实现问题 | 影响 | 二版处理 |
| --- | --- | --- |
| 特征和标签完整性合并过滤，回测只拿未来可匹配的行 | 开仓样本隐含依赖未来报价是否存在 | 特征与决策先独立生成；标签缺失不删决策；撮合读取完整报价流 |
| 用同一快照立即成交 | 无计算、传输和撮合等待，结果偏乐观 | 默认100毫秒延迟后下一可用对手价；开仓2秒超时；退出延迟照实计入 |
| NO-GO只写入输出标记 | 诊断交易与实际停交易分支不一致 | simulate(enabled=False) 真正不下单，并单独保存门控结果 |
| 仅靠时段分组，未处理时段内断流/异常报价 | 历史窗口可能跨行情缺口或异常期间 | 异常五档或超过5秒间隔后重建片段并预热30秒 |
| 盘前、盘后按接收时间识别 | 时钟抖动可能误归时段 | 交易时段按行情时钟，信息可用时序按接收时间 |
| 行情时间缺失集中于午夜 | 单纯按空行情时间过滤会误删夜盘报价 | 仅以本条接收时钟回退识别时段，并记录原始时间缺失 |
| 深档量、有限值、价格网格只部分检查 | 异常深度进入特征 | 所有五档价格/数量有限且为正、价阶严格、价格在tick网格及涨跌停范围 |
| 未来纳秒时间放入float数组 | 纳秒精度损失 | 交易时间全程int64；标签表不承载浮点未来时间 |
| 只算已平仓净值回撤 | 漏掉持仓期间浮亏 | 平仓侧报价逐快照盯市，并保留已实现回撤供对照 |
| 每秒最后一条样本难以在到达瞬间确定 | 不适于在线等价决策 | 每秒第一条可用记录到达即决策 |
| 只用方向类别选择交易 | 方向正确不保证覆盖价差 | 加入双向扣费后收益回归，和分类在相同撮合器下比较 |
| 单日阈值搜索、没有实际不交易基准 | 多重尝试和小样本误选 | 加入前推检查、30笔门槛及独立不交易动作 |

旧脚本和 `output/` 保留历史证据，不再作为改进版运行入口。旧报告曾将按有符号值排序的
系数称为“绝对系数最大”，这个表述不准确；新版独立输出完整因子表与训练日秩相关。

## 特征与标签

共有 {summary['feature_count']} 个因果因子：多档及累积不平衡、加权深度、集中度、价阶空隙、
挂单距离、最新成交价偏离、累计成交均价偏离、多尺度动量/波动/成交强度、增减仓比例、
成交方向代理、多档订单流以及交互项。每项中文定义见 `output_v2/因子字典.csv`。
没有使用盘后结算价、未来持仓、未来量价或全样本标准化。

方向主标签：同一时段首条 t+8秒 后报价，匹配误差不超过2秒，涨/跌至少0.1元记为 ±1，其他为0。
5秒和10秒标签只做分布诊断，没有根据后续交易表现选择预测周期。
回归标签：100毫秒延迟入场、信号8秒后发退出指令并计相同延迟，分别计算多/空对手价往返收益，
再扣每边20元手续费。未来标签缺失只能排除训练/指标样本，不能排除回测决策点。

{md_table(count_view)}

{md_table(label_stats)}

方向类别与交易机会的差别（以下是事后标签统计，不能当作交易规则）：

{md_table(economics)}

因子研究仅使用前三日，并每10秒保留一个样本以减轻标签重叠；相关性用于解释而非按测试日挑选。
交易日只有3个，“同号3天”仍不足以证明稳定。

{md_table(factor_view)}

## 模型和时间验证路径

1. 06-15训练，06-16选择各模型第一组阈值；这是校准，不能当独立测试。
2. 06-15至16重新训练，06-17沿用第1步阈值前推检查。
3. 06-15至17训练，06-18选择最终阈值与诊断候选；06-22/23/24只在参数冻结后回溯评估。
4. 只有06-17前推与06-18验证都至少30笔、净收益为正且没有未平仓记录，才允许通过研究门控。

比较8组：规则、16因子逻辑回归、全因子逻辑回归、直方图梯度提升分类、LightGBM分类、
岭回归双向净收益、LightGBM双向净收益、极端随机树双向净收益。
16因子是同口径精简对照组，并非逐字复制旧特征。截尾和标准化仅拟合训练日。
树深度与叶子数受限，直方图提升关闭随机内部早停；不随机切分高频样本。
候选方案和阈值网格在训练前写入 `experiment_plan.json`；阈值搜索全表保留。

前推检查（阈值来自更早的06-16）：

{md_table(inner_view)}

各模型诊断结果：

{md_table(view)}

同一组相隔至少10秒的后续三日样本上，方向分类表现如下。分类提升和交易收益分开判断：

{md_table(class_view)}

三组净收益回归在06-18验证日的最强预测也都为负，即使期望净收益门槛降至0，仍没有正期望信号。
这与“阈值设得过高所以没有交易”不同。完整强度分布保存在 `验证信号强度.csv`。

![模型与因子](output_v2/模型与因子对比.png)

## 回测口径、成本和不确定性

每次1手、不重叠持仓，买入卖一价、卖出买一价，乘数1000，最小跳动0.1（每跳100元）。
信号时和订单到达时价差都不超过3跳；已知时段收盘前20秒停止新开仓。
开仓订单等待超过2秒取消；退出必须等待真实后续报价，即使超出标签2秒容差也保留损益并标记。
延迟0秒情景也要求下一条报价，作为理想计算延迟下界，不使用信号快照立即成交。
若有已开但无退出报价的仓位，标记未平仓并否决研究门控，不能把已平仓收益解释成完整收益。
额外滑点按整数跳调整实际成交价，禁止半跳成交。基础手续费20元/边仍是待账户确认的假设。

候选后续三日压力测试：

{md_table(cost)}

相对16因子逻辑回归，候选累计净收益差为 {summary['bootstrap']['candidate_minus_base_cny']:,.0f} 元。
配对5分钟块重采样区间为 {summary['bootstrap']['conditional_block_interval_95']} 元。
这只是固定策略在已观察三日内的条件波动区间，未包含跨日分布变迁或模型选择不确定性，
不能当作新数据上的显著获利证据。

## 仍未解决的边界与下一步

- 五档快照无法还原真实排队、撤单和市价单可成交量；下一快照的一档成交仍是简化假设。
- 5秒历史间隔重置及30秒预热会减少稀疏时段覆盖，数据缺口原因需向提供方核实。
- 当前“部署门控”只是离线研究放行判断，未开发实盘接口、保证金和涨跌停订单状态处理。
- 标签和样本仍有时间相关，分类指标和因子秩相关不提供独立样本显著性。
- 下一步应索取未看过的更多交易日，冻结本次方案后按月前推，加入真实账户费率与成交回报校准。
- 报告中的收益为每次1手的累计金额，不是投入本金收益率，不计算7日数据的年化夏普。

## 复现与文件

运行：`/home/pc/miniconda3/envs/quant-research-wsl/bin/python src/run_research_v2.py`。
数据/特征/撮合/模型模块均含中文注释，测试在 `tests/test_research_v2.py`。
逐笔独立核对命令：`/home/pc/miniconda3/envs/quant-research-wsl/bin/python src/audit_v2.py`。
输出目录为 `output_v2/`，包含实验方案、数据表、因子字典、逐日因子关联、全部模型比较、
阈值搜索、成本敏感性、候选与门控交易、模型文件、汇总和图片。
"""
    (ROOT / "策略改进与审计报告.md").write_text(text, encoding="utf-8")


def main():
    """完整流程先固化实验范围，再分阶段训练与评估，最后只写事实结果。"""
    start = time.time()
    OUT.mkdir(exist_ok=True)
    (OUT / "models").mkdir(exist_ok=True)
    (OUT / "trades").mkdir(exist_ok=True)
    (OUT / "predictions").mkdir(exist_ok=True)
    raw = read_raw()
    stream = prepare_stream(raw)
    eda = run_eda(raw, stream)
    print("数据形态与质量研究已完成，开始因果特征构造。", flush=True)
    decisions, features = make_decisions(stream)
    books = quote_lookup(stream)
    data = add_labels(decisions, books)
    pd.DataFrame(FEATURE_INFO.values()).to_csv(OUT / "因子字典.csv", index=False, encoding="utf-8-sig")
    data.to_parquet(OUT / "research_dataset.parquet", index=False)
    stream.to_parquet(OUT / "quote_stream.parquet", index=False)
    dates = sorted(data.trade_date.unique())
    if len(dates) != 7:
        raise ValueError("本版冻结实验按当前7日设计；数据日期变更后需显式重新制定切分。")
    plan = {"python": platform.python_version(), "package_versions": {p: version(p) for p in ["numpy", "pandas", "scikit-learn", "lightgbm", "joblib"]},
            "models": MODELS, "features": features,
            "train_dates": dates[:3], "validation_date": dates[3], "retrospective_dates": dates[4:],
            "threshold_grids": {m: thresholds_for(m) for m in MODELS},
            "latency_seconds": .1, "fee_per_side": 20, "entry_timeout_seconds": 2,
            "minimum_validation_trades": 30, "history_gap_reset_seconds": 5, "warmup_seconds": 30,
            "model_selection": "06-18至少30笔且无未平仓的验证净收益最高者；额外要求06-17前推检查也通过，否则不交易",
            "data_boundary": "7日均已看过结果，仅为回溯研究，不是新独立测试",
            "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT/'sc(1)').glob('*.parquet'))},
            "code_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                            [ROOT/'src/sc_data_research.py', *(ROOT/'src').glob('*v2.py')]}}
    dump_json(OUT / "experiment_plan.json", plan)
    print(f"冻结实验方案：{len(features)}因子，{len(MODELS)}组规则/模型，决策点{len(data):,}。", flush=True)
    train = data[data.trade_date.isin(dates[:3])]
    val = data[data.trade_date == dates[3]]
    retro = data[data.trade_date.isin(dates[4:])]
    ic_day, ic = factor_diagnostics(train, features)
    economics = economic_diagnostics(data)
    ic_day.to_csv(OUT / "因子逐日秩相关.csv", index=False, encoding="utf-8-sig")
    ic.to_csv(OUT / "因子训练期稳定性.csv", index=False, encoding="utf-8-sig")
    inner_rows, grids, selection, bundles = [], [], {}, {}
    val_rows, score_diagnostics = [], []
    # 先完成所有模型的校准与前推；这一阶段不计算后续三日收益。
    for name in MODELS:
        print(f"校准与前推：{name}", flush=True)
        first = fit_candidate(name, data[data.trade_date == dates[0]], features)
        s16 = predict_candidate(first, data[data.trade_date == dates[1]])
        inner_threshold, _, grid = select_threshold(s16, books, thresholds_for(name))
        grids.append(grid.assign(model=name, stage="校准16"))
        second = fit_candidate(name, data[data.trade_date.isin(dates[:2])], features)
        s17 = predict_candidate(second, data[data.trade_date == dates[2]])
        tr17, audit17 = simulate(s17, books, inner_threshold)
        info17 = {"model": name, "threshold": inner_threshold, **summarize(tr17, audit17)}
        inner_rows.append(info17)
        save_trades(tr17, f"{name}_前推17")
        final = fit_candidate(name, train, features)
        bundles[name] = final
        joblib.dump(final, OUT / "models" / f"{name}.joblib")
        sv = predict_candidate(final, val)
        threshold, val_pass, grid = select_threshold(sv, books, thresholds_for(name))
        grids.append(grid.assign(model=name, stage="验证18"))
        tr, audit = simulate(sv, books, threshold)
        result = summarize(tr, audit)
        strength = np.maximum(sv.long_score.to_numpy(), sv.short_score.to_numpy())
        score_diagnostics.append({"model": name, "split": "验证18", "score_min": float(strength.min()),
                                  "score_median": float(np.median(strength)), "score_p99": float(np.quantile(strength, .99)),
                                  "score_max": float(strength.max()), "positive_scores": int((strength>0).sum())})
        prior_pass = info17["trades"] >= 30 and info17["net_cny"] > 0 and info17["unresolved_positions"] == 0
        selection[name] = {"threshold": threshold, "validation_pass": val_pass,
                           "forward17_pass": prior_pass, "gate": bool(val_pass and prior_pass),
                           "validation_trades": result["trades"],
                           "unresolved_positions": result["unresolved_positions"],
                           "validation_net_cny": result["net_cny"]}
        val_rows.append({"model": name, "split": "验证18", "threshold": threshold, **result,
                         **classification_report(sv)})
        save_trades(tr, f"{name}_验证18")
    eligible = [n for n in MODELS if selection[n]["gate"]]
    diagnostic_eligible = [n for n in MODELS if selection[n]["validation_trades"] >= 30 and selection[n]["unresolved_positions"] == 0]
    selected = max(eligible or diagnostic_eligible or MODELS, key=lambda n: selection[n]["validation_net_cny"])
    gate = selection[selected]["gate"]
    # 参数及模型已冻结，再访问后三日收益；保存中间决策供审查选择顺序。
    dump_json(OUT / "frozen_selection.json", {"selected": selected, "gate": gate, "models": selection})
    print(f"验证选择已冻结：{selected}，门控{'通过' if gate else '不交易'}。开始后三日回溯评估。", flush=True)
    comparison_rows, score_sets, trade_sets, audits = val_rows.copy(), {}, {}, {}
    for name in MODELS:
        scored = predict_candidate(bundles[name], retro)
        score_sets[name] = scored
        t, a = simulate(scored, books, selection[name]["threshold"])
        trade_sets[name], audits[name] = t, a
        save_trades(t, f"{name}_回溯三日")
        scored[["ts_ns", "session_id", "trade_date", "long_score", "short_score", "class_prediction", "y8"]].to_parquet(OUT / "predictions" / f"{name}.parquet", index=False)
        comparison_rows.append({"model": name, "split": "回溯留出三日", "threshold": selection[name]["threshold"],
                                **summarize(t, a), **classification_report(scored)})
        for date, day in scored.groupby("trade_date"):
            dt, da = simulate(day, books, selection[name]["threshold"])
            comparison_rows.append({"model": name, "split": date, "threshold": selection[name]["threshold"],
                                    **summarize(dt, da), **classification_report(day)})
    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(OUT / "模型比较.csv", index=False, encoding="utf-8-sig")
    inner = pd.DataFrame(inner_rows)
    inner.to_csv(OUT / "前推验证17.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([r for g in grids for r in g.to_dict("records")]).to_csv(OUT / "全部阈值搜索.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(score_diagnostics).to_csv(OUT / "验证信号强度.csv", index=False, encoding="utf-8-sig")
    gated, gated_audit = simulate(score_sets[selected], books, selection[selected]["threshold"], enabled=gate)
    save_trades(gated, "实际门控_回溯三日")
    cost_rows = []
    for latency, slip, fee in [(0, 0, 20), (.1, 0, 0), (.1, 0, 20), (.1, 0, 40), (.3, 0, 20), (.5, 0, 20), (.1, 1, 20), (.1, 2, 20)]:
        t, a = simulate(score_sets[selected], books, selection[selected]["threshold"], latency=latency, slip_ticks=slip, fee=fee)
        r = summarize(t, a)
        cost_rows.append({"延迟秒": latency, "每边滑点跳": slip, "每边手续费元": fee, "笔数": r["trades"],
                          "净收益元": r["net_cny"], "盯市回撤元": r["mtm_drawdown"], "延迟退出": a["late_exits"]})
    cost = pd.DataFrame(cost_rows)
    cost.to_csv(OUT / "成本延迟敏感性.csv", index=False, encoding="utf-8-sig")
    bootstrap = paired_block_bootstrap(retro, trade_sets[selected], trade_sets["逻辑回归16因子"])
    counts = data.groupby("trade_date").agg(决策点=("ts_ns", "size"), 标签8秒=("y8", "count"), 回归标签=("net_long", "count")).reset_index()
    counts.to_csv(OUT / "样本覆盖.csv", index=False, encoding="utf-8-sig")
    label_rows = []
    for sec in (5, 8, 10):
        ct = train[f"y{sec}"].value_counts().reindex([-1, 0, 1], fill_value=0)
        label_rows.append({"标签秒数": sec, "训练下跌": int(ct[-1]), "训练中性": int(ct[0]), "训练上涨": int(ct[1])})
    labels = pd.DataFrame(label_rows)
    labels.to_csv(OUT / "标签多周期诊断.csv", index=False, encoding="utf-8-sig")
    summary = {"feature_count": len(features), "model_count": len(MODELS), "selected_model": selected,
               "selection": selection, "decision": "候选研究门控通过，仍需新数据验证" if gate else "不交易",
               "selected_retrospective": summarize(trade_sets[selected], audits[selected]),
               "gated_retrospective": summarize(gated, gated_audit), "bootstrap": bootstrap,
               "eda": eda, "elapsed_seconds": time.time()-start,
               "validation_boundary": "回溯研究：所有7日结果之前已被查看，不是全新独立样本外测试"}
    dump_json(OUT / "summary.json", summary)
    plot_results(comparison, {"16因子逻辑回归": trade_sets["逻辑回归16因子"], selected: trade_sets[selected]}, ic)
    generate_report(summary, counts, ic, comparison, cost, inner, labels, economics)
    print(comparison[comparison.split.isin(["验证18", "回溯留出三日"])][["model", "split", "trades", "net_cny", "avg_ticks"]].to_string(index=False), flush=True)
    print(f"完成：{ROOT/'策略改进与审计报告.md'}，耗时{time.time()-start:.1f}秒。", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
