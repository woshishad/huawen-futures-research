"""读取第五版冻结预测并完成策略回测、成本归因和报告，全程不训练。"""

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sc_data_research import read_raw, prepare_stream, md_table
from sc_features_v2 import quote_lookup
from sc_inputs_v5 import context_for_decisions
from sc_backtest_v2 import summarize
from strategy import Rules, signals, simulate, gate

SOURCE = ROOT / "output_v5/full"
OUT = ROOT / "output_strategy_v1"
PAIRS = {"176因子基线": ("002eaa221636c0e2", "273bf94cb2e99c2f"),
         "原冻结赢家": ("cd5ee5e395c45f58", "144bb07c26300867")}
STAGES = ("前推16", "前推17", "检查18", "后三日回溯")


def read(path):
    """读取冻结配置，不调用任何模型入口。"""
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path, data):
    """使用原子写入避免留下不完整的冻结计划。"""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def csv(path, data):
    """表格以带BOM的UTF-8保存，便于中文Excel查看。"""
    data.to_csv(path, index=False, encoding="utf-8-sig")


def source_manifest():
    """固定输入与新策略源码哈希；不改第五版任何文件。"""
    paths = [SOURCE / name for name in ("experiment_plan.json", "frozen_selection.json", "frozen_trading.json",
                                       "summary.json", "冻结模型预测比较.csv", "冻结模型交易比较.csv")]
    paths += [SOURCE / "predictions" / f"{stage}_{identifier}.parquet"
              for pair in PAIRS.values() for identifier in pair for stage in STAGES]
    paths += list((ROOT / "strategy_v1").glob("*.py"))
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def audit_trades(trades, decisions, books, rules):
    """独立核对真实bid/ask、首条成交、方向、单手约束与成本恒等式。"""
    if trades.empty:
        return
    by_time = decisions.set_index("ts_ns")
    chosen = by_time.loc[trades.decision_ns]
    assert chosen.eligible.all()
    np.testing.assert_array_equal(chosen.direction, trades.direction)
    assert (trades.entry_ns > trades.decision_ns).all()
    assert (trades.exit_ns > trades.entry_ns).all()
    assert (trades.decision_ns.to_numpy()[1:] > trades.exit_ns.to_numpy()[:-1] + int(rules.cooldown_seconds * 1e9)).all()
    assert (trades.groupby("trade_date").size() <= rules.max_trades_per_day).all()
    for day, group in trades.groupby("trade_date"):
        previous = np.r_[0., group.net_cny.cumsum().to_numpy()[:-1]]
        assert (previous > -rules.daily_loss_cny).all(), day
    for sid, group in trades.groupby("session_id"):
        q = books[sid].set_index("ts_ns")
        e, x = q.loc[group.entry_ns], q.loc[group.exit_ns]
        qt = q.index.to_numpy()
        side = "right" if rules.latency_seconds == 0 else "left"
        entry_ix = np.searchsorted(qt, group.decision_ns.to_numpy() + int(rules.latency_seconds * 1e9), side=side)
        exit_ix = np.searchsorted(qt, group.exit_trigger_ns.to_numpy() + int(rules.latency_seconds * 1e9), side=side)
        np.testing.assert_array_equal(qt[entry_ix], group.entry_ns)
        np.testing.assert_array_equal(qt[exit_ix], group.exit_ns)
        long = group.direction.to_numpy() == 1
        entry = np.where(long, e.ask_price1 + rules.slip_ticks * .1, e.bid_price1 - rules.slip_ticks * .1)
        exit_price = np.where(long, x.bid_price1 - rules.slip_ticks * .1, x.ask_price1 + rules.slip_ticks * .1)
        np.testing.assert_allclose(group.entry_price, entry, atol=1e-7, rtol=0)
        np.testing.assert_allclose(group.exit_price, exit_price, atol=1e-7, rtol=0)
        assert ((e.ask_price1 - e.bid_price1) <= rules.max_spread_ticks * .1 + 1e-7).all()
        np.testing.assert_allclose(group.net_cny, group.direction * (exit_price - entry) * 1000 - 2 * rules.fee_per_side, atol=1e-6, rtol=0)
    for name in ("entry_price", "exit_price"):
        np.testing.assert_allclose(trades[name] / .1, np.rint(trades[name] / .1), atol=1e-6, rtol=0)
    np.testing.assert_allclose(trades.net_cny / 100,
                               trades.directional_mid_move_ticks - trades.spread_cost_ticks
                               - trades.slippage_cost_ticks - trades.fee_cny / 100, atol=1e-6, rtol=0)


def original_diagnostics(stream):
    """分解原策略亏损；中间价只在事后归因中出现，不作为成交价。"""
    q = stream.set_index("ts_ns")
    rows = []
    for family, (identifier, _) in PAIRS.items():
        for stage in ("前推17", "检查18", "后三日回溯"):
            t = pd.read_csv(SOURCE / "trades" / f"{stage}_{identifier}.csv")
            p = pd.read_parquet(SOURCE / "predictions" / f"{stage}_{identifier}.parquet").set_index("ts_ns")
            e, x, decision_quotes = q.loc[t.entry_ns], q.loc[t.exit_ns], q.loc[t.decision_ns]
            movement = t.direction.to_numpy() * (x.mid.to_numpy() - e.mid.to_numpy()) / .1
            before_entry = t.direction.to_numpy() * (e.mid.to_numpy() - decision_quotes.mid.to_numpy()) / .1
            spread_cost = (e.spread_ticks.to_numpy() + x.spread_ticks.to_numpy()) / 2
            np.testing.assert_allclose(t.net_cny / 100, movement - spread_cost - t.fee_cny.to_numpy() / 100, atol=1e-6, rtol=0)
            label = p.loc[t.decision_ns].target.to_numpy()
            valid = np.isfinite(label)
            rows.append({"模型": family, "阶段": stage, "笔数": len(t),
                         "有标签笔数": int(valid.sum()),
                         "信号方向命中率": float((label[valid] == t.direction.to_numpy()[valid]).mean()) if valid.any() else 0.,
                         "盈利交易比例": float((t.net_cny > 0).mean()) if len(t) else 0.,
                         "信号至入场有利变化跳": float(before_entry.mean()) if len(t) else 0.,
                         "入场后有利中间价变化跳": float(movement.mean()) if len(t) else 0.,
                         "往返价差成本跳": float(spread_cost.mean()) if len(t) else 0.,
                         "手续费跳": .4, "单笔净跳": float(t.net_cny.mean() / 100) if len(t) else 0.,
                         "净收益元": float(t.net_cny.sum())})
    return pd.DataFrame(rows)


def write_report(comparison, daily, diagnostics, signal_counts, gates, summary):
    """如实展示固定规则的全部消融和压力场景，不隐藏亏损候选。"""
    p = pd.read_csv(SOURCE / "冻结模型预测比较.csv")
    rows = []
    for horizon in (5, 8, 10):
        g = p[(p.stage == "后三日回溯") & (p.horizon == horizon)]
        best = g.sort_values("balanced_accuracy", ascending=False).iloc[0]
        winner = g[g.role.str.contains("周期内赢家")].iloc[0]
        rows.append({"预测秒": horizon, "原冻结赢家": winner.model,
                     "原赢家BA百分比": winner.balanced_accuracy * 100,
                     "事后最高模型": best.model, "事后最高输入": best.feature_set + "/" + best.input_mode,
                     "最高BA百分比": best.balanced_accuracy * 100,
                     "差值百分点": (best.balanced_accuracy - winner.balanced_accuracy) * 100})
    table = comparison[["模型", "规则", "场景", "阶段", "trades", "net_cny", "win_rate", "mtm_drawdown", "unresolved_positions"]].copy()
    table = table.rename(columns={"trades": "笔数", "net_cny": "净收益元", "win_rate": "盈利笔数占比",
                                  "mtm_drawdown": "盯市回撤元", "unresolved_positions": "未平仓数"})
    primary = table[(table.模型 == "176因子基线") & (table.规则 == "full") & (table.场景 == "标准")]
    retrospective = table[table.阶段 == "后三日回溯"]
    filtered = diagnostics[diagnostics.阶段 == "后三日回溯"]
    daily_primary = daily[(daily.模型 == "176因子基线") & (daily.规则 == "full") & (daily.场景 == "标准")
                          & (daily.阶段 == "后三日回溯")][["交易日", "trades", "net_cny", "mtm_drawdown"]]
    daily_primary = daily_primary.rename(columns={"trades": "笔数", "net_cny": "净收益元", "mtm_drawdown": "盯市回撤元"})
    funnel = signal_counts[signal_counts.阶段 == "后三日回溯"]
    text = f"""# 第五版结果复核与短周期策略

## 结论与证据边界

第五版完成200个配置，每配置两折，耗时6303.9秒。兼容审计已通过400份搜索预测、
36份最终预测复现和57份交易文件核对，涉及13109笔交易。原审计失败原因是XGBoost的float32
概率和精度阈值过严；新审计使用4倍存储类型机器精度，仍检查有限性、非负性和概率上界。
原输入、第五版源码与全部旧产物保持不变。本次没有训练或重新选择超参数。

所有7个交易日均已被反复研究。本策略是在看过第五版结果后设计，以下只能称为回溯研发，
不能称为全新样本外验证，也不把少交易、少亏损写成盈利能力提升。

## 哪个预测更好

{md_table(pd.DataFrame(rows))}

上述每个周期都在相同4482个共同锚点比较，锚点真实间隔至少13秒。
BA为跌、平、涨三类召回率的平均，不是交易胜率。5/8/10秒任务难度与类别分布不同，不能直接按数字跨任务选优。
176项单行包含历史滚动因子，不是纯静态截面。多帧或更复杂模型没有表现出稳定增益；
5秒最高模型仅比原冻结赢家高约0.09个百分点，现有3个回溯日不能支持显著优越的结论。
因此以更简单的176因子LightGBM作为新策略研究基线，并固定保留原冻结赢家作对照；
这项选择已经看过后三日，只能用于下一轮待验证方案，不是事前选择的实盘业绩。

## 原方向信号为何亏损

{md_table(filtered)}

每跳价值100元，往返手续费40元，即0.4跳。一跳价差且退出价差也为一跳时，
仅覆盖主动买卖价差和费用就需要超过1.4跳的有利中间价变化；标签上涨/下跌只要求达到1跳。
实际成交仍必须用bid/ask；中间价只用于上表的事后成本分解。
价格方向命中不等于价格幅度足够，更不等于已经扣除抢单延迟、价差与费用。
表中还单列了信号至实际入场期间的有利变化，这部分发生在实际成交前，不能记为策略收益。
“信号方向命中率”按成交样本的方向和原标签计算，不同于所有共同锚点上的三类平衡准确率。

## 固定策略规则

策略名：5秒主信号与8秒确认的窄价差盘口策略。
主版本读取176因子5秒和8秒LightGBM已有预测；对照读取此前冻结的5秒两阶段模型和8秒XGBoost。
方向分差为平衡训练分数的p_up-p_down，不当作独立校准的胜率或期望收益。

1. 做多时5秒分差至少0.4，8秒分差至少0.2；做空符号相反。主方向分数还必须高于中性分数。
2. 当前价差最多1跳；五档按1/档位加权的买卖量不平衡必须同向且绝对值至少0.1；过去5秒新增成交量必须大于零。
3. 当前与上一条决策都满足条件且同方向，间隔最多2秒；不跨异常/断流重建的历史片段。
4. 每次单向开一手，100毫秒后第一条可用报价成交。买入卖一、卖出买一；入场报价仍必须最多1跳价差且对手一档至少1手。等待超过2秒取消。
5. 信号后5秒发出到期退出指令；也可由可成交平仓侧价格触发3跳毛亏损止损或4跳毛盈利止盈。触发后再加100毫秒，不能按触发价假设成交。
6. 每次平仓后冷却10秒，不重叠持仓；每交易日最多30笔，已实现加当前可平仓损益触及-2000元后退出并停止当天开仓。
7. 临近固定时段结束20秒内不开仓。迟到退出如实计费与标记，缺退出单独保存未平仓且停止后续开仓。

这些阈值是未经优化的工程起点。日内止损不是损失上限，跳空、断流、延迟与滑点可以使损失超过2000元。
没有假设被动挂单必然成交，没有用mid成交，没有随机切分，没有按未来标签完整性过滤决策。

## 门控与回测结果

17日和18日的标准场景及每边额外1跳压力场景都必须至少20笔、净收益为正且无未平仓，
才允许后三日开仓。门控在读取后三日预测之前写入文件，但由于此前已经看过这些日期，仍不是独立验证。
结果：{json.dumps(gates, ensure_ascii=False)}。

主版本标准场景：

{md_table(primary)}

主版本后三日逐日结果：

{md_table(daily_primary)}

信号筛选数量（未按标签或未来收益删行）：

{md_table(funnel)}

后三日所有固定消融、压力场景和实际门控：

{md_table(retrospective)}

spread_only仅加入主分差和一跳价差；consensus再加入8秒确认；full再加入盘口、成交及连续确认。
各方案均使用相同风控，消融只用于诊断，没有按后三日结果更换主版本。
本轮8秒确认在176基线1553个窄价差主信号中只剔除1个，两个模型信号高度重合；
不能把形式上的“双周期确认”当作已验证的额外优势。完整过滤后132个合格信号实际成交33笔，
差异还包含时段边界、等待、入场价差、冷却和日内风控。
额外滑点在每次进出各扣1跳；延迟场景把进出延迟改为500毫秒；费用场景每边30元。
滑点和延迟也影响止损触发与后续风控，因此压力结果不是简单从原净值减一个常数。
实际门控与未门控诊断收益分开保存。未平仓收益不当作完整账户收益，任何未平仓都否决门控。

## 风险与改进方向

- 只有7个已见交易日，因子、模型与规则多轮尝试的选择偏差较大，需新增未见交易日冻结验证。
- 分类标签忽略交易成本与涨跌幅度；下一轮优先设计基于延迟bid/ask的净收益回归或“净收益超过成本缓冲”的机会标签。
- 高分差不是已校准概率。任何概率校准或新模型拟合都需单独前推，并由用户手动启动训练。
- 五档快照无法还原逐笔队列、撤单或真实撮合；一手可见深度和额外滑点只是简化假设。
- 手续费20元/边为研究假设，必须核对真实合约、开平及平今规则；不报告短样本年化夏普或虚构收益率。
- 更高CPU占用不保证更好的预测。后续训练可做配置级并行，但本次没有启动任何模型训练。

## 实现路径与复现

| 步骤 | 代码或产物 | 结果 |
| --- | --- | --- |
| 兼容审计 | strategy_v1/audit_predictions.py；output_strategy_v1/第五版兼容审计.json | 通过；无训练 |
| 预测比较 | output_v5/full/冻结模型预测比较.csv | 同周期描述最高与事前赢家分开 |
| 信号与撮合 | strategy_v1/strategy.py | 因果信号、bid/ask、延迟、费用、止盈止损、日内风控 |
| 冻结规则 | output_strategy_v1/策略计划.json；交易门控.json | 阈值预先固定；后三日不参与门控计算 |
| 回测 | output_strategy_v1/策略比较.csv；逐日结果.csv；trades/ | 全部方案与实际门控均保存 |
| 成本归因 | output_strategy_v1/原策略成本分解.csv | 中间价变动仅用于事后归因 |
| 完整性验证 | output_strategy_v1/策略审计.json | {summary['status']}；未训练 |

测试命令：`/home/pc/miniconda3/envs/quant-research-wsl/bin/python -m unittest discover -s strategy_v1 -p 'test_*.py'`。
独立审计：`/home/pc/miniconda3/envs/quant-research-wsl/bin/python strategy_v1/audit_predictions.py`。
回测命令：`/home/pc/miniconda3/envs/quant-research-wsl/bin/python strategy_v1/run_strategy.py`。
回测仅读取已有预测；已有策略结果时拒绝覆盖，需要用户先归档策略输出，不必重跑训练。
"""
    (ROOT / "预测结果与策略报告.md").write_text(text, encoding="utf-8")


def main():
    """先冻结规则，再运行前期检查和门控，最后读取后三日预测。"""
    if (OUT / "策略审计.json").exists():
        raise FileExistsError("策略结果已存在，请先归档output_strategy_v1，禁止静默覆盖。")
    audit = read(OUT / "第五版兼容审计.json")
    assert audit["status"] == "通过" and audit["model_training_performed"] is False
    plan = read(SOURCE / "experiment_plan.json")
    for group, base in [("input_sha256", ROOT), ("code_sha256", ROOT / "src")]:
        for name, expected in plan[group].items():
            assert hashlib.sha256((base / name).read_bytes()).hexdigest() == expected, name
    rules = Rules()
    manifest = source_manifest()
    OUT.mkdir(exist_ok=True)
    for folder in ("signals", "trades"):
        (OUT / folder).mkdir(exist_ok=True)
    dump(OUT / "策略计划.json", {"rules": asdict(rules), "models": PAIRS, "manifest": manifest,
                                "model_training_performed": False,
                                "boundary": "全部7日已见；新策略属于回溯研发，不是独立样本外；不搜索规则参数",
                                "gate_dates": ["2026-06-17", "2026-06-18"], "gate_minimum_trades": 20})
    print("规则已固定，仅读取冻结预测进行回测；没有模型训练。", flush=True)
    stream = prepare_stream(read_raw())
    factors = pd.read_parquet(ROOT / "output_v4/research_dataset.parquet",
                              columns=["ts_ns", "weighted_imbalance", "volume_5s"])
    factors["feature_context_id"] = context_for_decisions(factors, stream)
    books = quote_lookup(stream)
    scenarios = {"标准": rules, "每边额外1跳": replace(rules, slip_ticks=1),
                 "延迟500毫秒": replace(rules, latency_seconds=.5), "每边费用30元": replace(rules, fee_per_side=30)}
    rows, days, signal_rows, gates, stats = [], [], [], {}, {}
    checked_files, checked_records = 0, 0
    for stage in STAGES:
        if stage == "后三日回溯":
            for family in PAIRS:
                gates[family] = gate(stats[(family, "前推17", "标准")], stats[(family, "检查18", "标准")],
                                     stats[(family, "前推17", "每边额外1跳")], stats[(family, "检查18", "每边额外1跳")])
            dump(OUT / "交易门控.json", {"gates": gates, "dates_used": ["2026-06-17", "2026-06-18"],
                                       "retrospective_results_used": False, "independent_validation": False})
            print(f"门控已冻结：{gates}；开始后三日诊断。", flush=True)
        for family, (primary_id, confirmation_id) in PAIRS.items():
            primary = pd.read_parquet(SOURCE / "predictions" / f"{stage}_{primary_id}.parquet")
            confirmation = pd.read_parquet(SOURCE / "predictions" / f"{stage}_{confirmation_id}.parquet")
            for mode in ("spread_only", "consensus", "full"):
                s = signals(primary, confirmation, factors, rules, mode)
                assert len(s) == len(primary)
                signal_rows.append({"模型": family, "阶段": stage, "规则": mode,
                                    "决策数": len(s), "合格信号数": int(s.eligible.sum())})
                if mode == "full":
                    s.to_parquet(OUT / "signals" / f"{family}_{stage}.parquet", index=False)
                selected_scenarios = scenarios if mode == "full" else {"标准": rules}
                for scenario, config in selected_scenarios.items():
                    t, checks = simulate(s, books, config)
                    audit_trades(t, s, books, config)
                    checked_files += 1
                    checked_records += len(t)
                    name = f"{family}_{mode}_{scenario}_{stage}.csv"
                    csv(OUT / "trades" / name, t)
                    dump(OUT / "trades" / name.replace(".csv", "_执行审计.json"), checks)
                    result = summarize(t, {k: v for k, v in checks.items() if k != "open_positions"})
                    meta = {"模型": family, "规则": mode, "场景": scenario, "阶段": stage}
                    rows.append({**meta, **result})
                    if mode == "full":
                        stats[(family, stage, scenario)] = result
                    for day in sorted(s.trade_date.unique()):
                        group = t[t.trade_date == day]
                        days.append({**meta, "交易日": day, **summarize(group)})
                if mode == "full" and stage == "后三日回溯":
                    actual, checks = simulate(s, books, rules, enabled=gates[family])
                    audit_trades(actual, s, books, rules)
                    assert gates[family] or actual.empty
                    csv(OUT / "trades" / f"{family}_实际门控.csv", actual)
                    rows.append({"模型": family, "规则": "实际门控", "场景": "标准", "阶段": stage,
                                 **summarize(actual, {k: v for k, v in checks.items() if k != "open_positions"})})
                    checked_files += 1
                    checked_records += len(actual)
            print(f"完成 {family} / {stage}", flush=True)
    comparisons, daily, counts = pd.DataFrame(rows), pd.DataFrame(days), pd.DataFrame(signal_rows)
    diagnostics = original_diagnostics(stream)
    csv(OUT / "策略比较.csv", comparisons)
    csv(OUT / "逐日结果.csv", daily)
    csv(OUT / "信号漏斗.csv", counts)
    csv(OUT / "原策略成本分解.csv", diagnostics)
    assert manifest == source_manifest(), "运行期间输入或策略源码发生变化。"
    result = {"status": "通过", "model_training_performed": False, "rule_search_performed": False,
              "trade_files_checked": checked_files, "trade_records_checked": checked_records,
              "input_hashes_unchanged": True, "gate": gates,
              "unresolved_positions_across_scenarios": int(comparisons.unresolved_positions.sum()),
              "decision_rows_preserved": True, "bid_ask_tick_fee_latency_checked": True,
              "cost_decomposition_checked": True, "boundary": "回溯研发；不能作为独立样本外或可实盘盈利证据"}
    dump(OUT / "策略审计.json", result)
    write_report(comparisons, daily, diagnostics, counts, gates, result)
    print(comparisons[(comparisons.规则 == "full") & (comparisons.场景 == "标准")].to_string(index=False), flush=True)
    print("完成：预测结果与策略报告.md；未启动任何训练。", flush=True)


if __name__ == "__main__":
    main()
