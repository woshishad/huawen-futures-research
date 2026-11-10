"""仅核查手续费、构造执行特征与标签、重算旧策略；不调用模型拟合。"""

import argparse
import hashlib
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sc_data_research import read_raw, prepare_stream, md_table
from sc_features_v2 import quote_lookup
from sc_backtest_v2 import summarize
from fees import Fees
from market import Execution, DATES, execution_features, executable_labels

OUT = ROOT / "output_v6"
META = ["ts_ns", "trade_date", "session_id", "close_ns", "spread"]


def digest(path):
    """按块校验大文件，不额外一次性复制整个数据集。"""
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    """以临时文件原子提交计划和审计结果。"""
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def legacy_reprice(fees):
    """固定旧交易逐笔重计费用，明确这不是重新触发风控后的新策略业绩。"""
    rows = []
    for family in ("176因子基线", "原冻结赢家"):
        t = pd.read_csv(ROOT / "output_strategy_v1/trades" / f"{family}_full_标准_后三日回溯.csv")
        new_fee = [sum(fees.round_trip(day, day)) for day in t.trade_date]
        corrected = t.copy()
        corrected["historical_fee_cny"] = new_fee
        corrected["repriced_net_cny"] = corrected.gross_cny - new_fee
        corrected.to_csv(OUT / f"{family}_旧交易费用重计.csv", index=False, encoding="utf-8-sig")
        rows.append({"版本": family, "固定旧交易数": len(t), "毛收益元": float(t.gross_cny.sum()),
                     "旧假设手续费元": float(t.fee_cny.sum()), "历史交易所及已填加收元": float(sum(new_fee)),
                     "固定交易重计净收益元": float(corrected.repriced_net_cny.sum())})
    # 保留旧策略全部信号，用更正后的总费用重新触发原有止损与日内风控。
    return pd.DataFrame(rows)


def legacy_rerun(books, fees):
    """旧撮合器采用对称接口，仅内部均分总费用；逐笔输出恢复真实开/平今金额。"""
    sys.path.insert(0, str(ROOT / "strategy_v1"))
    from strategy import Rules, simulate
    summaries = []
    for family in ("176因子基线", "原冻结赢家"):
        s = pd.read_parquet(ROOT / "output_strategy_v1/signals" / f"{family}_后三日回溯.parquet")
        parts, audits = [], []
        for day, g in s.groupby("trade_date", sort=True):
            opening, closing = fees.round_trip(day, day)
            # 旧策略始终日内平仓，风控预扣往返总费用；该适配不宣称每边费用相等。
            rules = replace(Rules(), fee_per_side=(opening + closing) / 2)
            t, a = simulate(g, books, rules)
            if a["unresolved_positions"]:
                raise ValueError("旧策略重算存在未平仓，不得跨日重置继续交易。")
            t["open_fee_cny"], t["close_today_fee_cny"] = opening, closing
            np.testing.assert_allclose(t.fee_cny, t.open_fee_cny + t.close_today_fee_cny)
            parts.append(t)
            audits.append(a)
        t = pd.concat(parts, ignore_index=True)
        totals = {k: sum(a[k] for a in audits) for k in ("unresolved_positions", "late_exits")}
        t.to_csv(OUT / f"{family}_历史费率重撮合.csv", index=False, encoding="utf-8-sig")
        summaries.append({"版本": family, **summarize(t, totals)})
    return pd.DataFrame(summaries)


def prepare(fees):
    """所有准备工作可由助手执行；不存在隐式训练或组合参数搜索。"""
    if (OUT / "prepared.json").exists():
        raise FileExistsError("第六版数据已准备，拒绝覆盖；更改费用须归档该版本或另开目录。")
    OUT.mkdir(exist_ok=True)
    v5 = json.loads((ROOT / "output_v5/full/experiment_plan.json").read_text())
    for key, base in [("input_sha256", ROOT), ("code_sha256", ROOT / "src")]:
        for name, expected in v5[key].items():
            assert digest(base / name) == expected, name
    print("输入和旧源码一致，开始核对历史费用与可成交净收益标签；不训练。", flush=True)
    raw = read_raw()
    assert set(raw.instrument_id.str.lower()) == {"sc2608"}
    assert sorted(raw.trade_date.unique()) == DATES
    stream = prepare_stream(raw)
    books = {sid: q[["ts_ns", "bid_price1", "ask_price1", "bid_volume1", "ask_volume1"]].copy()
             for sid, q in quote_lookup(stream).items()}
    base = pd.read_csv(ROOT / "output_v3/因子字典.csv")["因子"].tolist()
    assert len(base) == 176
    source = pd.read_parquet(ROOT / "output_v4/research_dataset.parquet", columns=list(dict.fromkeys(META + base)))
    enriched, new_features = execution_features(source, stream)
    if source.ts_ns.duplicated().any() or not source.ts_ns.is_monotonic_increasing:
        raise ValueError("决策时间必须唯一且递增。")
    if not np.isfinite(enriched[base + new_features].to_numpy()).all():
        raise ValueError("因子存在无穷或缺失，禁止静默删除决策。")
    active = stream[stream.session_name != "非连续竞价"]
    quality = {"raw_rows": len(raw), "decisions": len(source), "raw_fields": len(raw.columns) - 1,
               "raw_duplicate_rows": int(raw.drop(columns="source_file").duplicated().sum()),
               "duplicate_receive": int(stream.duplicate_receive.sum()), "invalid_top": int((~stream.top_valid).sum()),
               "invalid_features": int((~stream.feature_valid).sum()), "missing_market_clock": int(stream.market_clock_missing.sum()),
               "gaps_over_5s": int((active.groupby("session_id").ts_ns.diff() > 5e9).sum()),
               "counter_backsteps": int(((active.groupby("session_id").trade_volume.diff() < 0) |
                                           (active.groupby("session_id").trade_balance.diff() < 0)).sum()),
               "missing_by_field": {c: int(v) for c, v in raw.isna().sum().items() if v},
               "finite_model_features": True, "dates": DATES}
    dump(OUT / "数据质量复查.json", quality)
    # 固定解释每个新增因子，避免只有列数增长却没有明确经济含义。
    definitions = {"exec_bid_depth_log": "当前买一量log1p", "exec_ask_depth_log": "当前卖一量log1p",
                   "exec_min_depth_log": "当前买卖一档薄侧量log1p", "exec_thin_depth_min_3s": "过去3秒薄侧量log1p的最小值",
                   "exec_last_gap": "当前与上一有效片段内快照的间隔秒数", "exec_market_clock_missing": "当条行情时钟是否缺失"}
    for sec in (3, 10):
        for suffix, description in [("gap_mean", "报价间隔均值秒数"), ("gap_max", "报价间隔最大秒数"),
                                    ("spread_max", "最大一档价差跳数"), ("spread_std", "一档价差跳数标准差")]:
            definitions[f"exec_{suffix}_{sec}s"] = f"过去{sec}秒{description}"
    dictionary = pd.read_csv(ROOT / "output_v3/因子字典.csv")
    pd.concat([dictionary, pd.DataFrame([{"因子": f, "类别": "执行条件", "定义": definitions[f]} for f in new_features])]).to_csv(
        OUT / "因子字典.csv", index=False, encoding="utf-8-sig")
    config = Execution()
    labeled = executable_labels(enriched, books, fees, config)
    assert len(labeled) == len(source) == 147165
    descriptions = []
    for day, g in labeled.groupby("trade_date", sort=True):
        opening, closing = fees.round_trip(day, day)
        for h in (5, 8, 10):
            state = g[f"target_{h}_entry_state"]
            rows = g[state == "filled"]
            pair = rows[[f"target_{h}_long", f"target_{h}_short"]]
            descriptions.append({"交易日": day, "预测秒": h, "决策数": len(g), "开仓费": opening, "平今费": closing,
                                 "可撮合样本": len(rows), "取消样本": int((state == "cancelled").sum()),
                                 "未平仓样本": int((state == "unresolved").sum()),
                                 "事后任一方向盈利比例": float((pair.max(axis=1) > 0).mean()),
                                 "多头净跳均值": float(pair.iloc[:, 0].mean()), "空头净跳均值": float(pair.iloc[:, 1].mean())})
    distribution = pd.DataFrame(descriptions)
    distribution.to_csv(OUT / "可成交标签分布.csv", index=False, encoding="utf-8-sig")
    labeled.to_parquet(OUT / "dataset.parquet", index=False)
    joblib.dump(books, OUT / "books.joblib")
    fixed = legacy_reprice(fees)
    rerun = legacy_rerun(books, fees)
    fixed.to_csv(OUT / "旧交易手续费修正.csv", index=False, encoding="utf-8-sig")
    rerun.to_csv(OUT / "旧策略历史费率重撮合.csv", index=False, encoding="utf-8-sig")
    fee_rows = [{"交易日": day, **fees.rates(day), "账户加收已提供": fees.account_confirmed} for day in DATES]
    pd.DataFrame(fee_rows).to_csv(OUT / "逐日手续费.csv", index=False, encoding="utf-8-sig")
    files = [p for p in OUT.iterdir() if p.is_file()]
    files += [ROOT / "research_v6/fees.py", ROOT / "research_v6/market.py", ROOT / "research_v6/prepare.py",
              ROOT / "research_v6/手续费核查.md", ROOT / "output_v3/因子字典.csv",
              ROOT / "output_v4/research_dataset.parquet", ROOT / "output_v5/full/experiment_plan.json"]
    manifest = {str(p.relative_to(ROOT)): digest(p) for p in files}
    manifest.update(v5["input_sha256"])
    manifest.update({f"src/{name}": value for name, value in v5["code_sha256"].items()})
    prepared = {"rows": len(labeled), "features": {"基线176": base, "执行增强190": base + new_features},
                "fees": asdict(fees), "account_fee_confirmed": fees.account_confirmed,
                "fee_basis": "用户提供账户加收" if fees.account_confirmed else "交易所一般交易成本下界，账户加收未知",
                "execution": asdict(config), "horizons": [5, 8, 10], "dates": DATES,
                "model_training_performed": False, "source_v5_unchanged": True, "manifest": manifest,
                "boundary": "7日已见；第六版为回溯研发，不能称独立样本外"}
    dump(OUT / "prepared.json", prepared)
    report = f"""# 历史费率修正与第六版准备结果

历史交易所一般交易标准：SC2608在本批交易日开仓40元、平今240元，日内往返280元。
账户口径：{prepared['fee_basis']}。依据见[手续费核查](research_v6/手续费核查.md)。
此前往返40元低估了成本，差额240元/笔。6月25日的降费不能倒用到此前交易日。

## 数据质量复查

原始{quality['raw_rows']}行、{quality['raw_fields']}字段，保留{quality['decisions']}个因果决策。
接收时间重复{quality['duplicate_receive']}条，一档异常{quality['invalid_top']}条，五档/计数器等特征异常{quality['invalid_features']}条。
行情时钟缺失{quality['missing_market_clock']}条，时段内超过5秒间隔{quality['gaps_over_5s']}处，累计计数回退{quality['counter_backsteps']}处。
异常片段重置历史预热；有效一档仍可用于退出。190项入模因子全部有限，未用未来信息填补。
字段缺失、逐日标签分布与因子定义保存在output_v6对应JSON/CSV中。

## 旧结果的费用修正

{md_table(fixed)}

上表固定旧交易不变，仅用于归因，不作为重跑策略收益。重新执行旧策略全部信号和风控后：

{md_table(rerun[['版本', 'trades', 'gross_cny', 'fee_cny', 'net_cny', 'mtm_drawdown']])}

重撮合仍为单手bid/ask、100毫秒延迟、旧策略额外滑点0跳；费用升高会提前触发日内停手。
这不能解释为策略变好。两套旧策略即使不扣手续费也亏损。

## 新模型准备

- 保留147165个完整决策，176因子基线与190因子执行增强对照；新增14项当前一档深度、快照间隔和历史价差因子。
- 预测5/8/10秒延迟成交后的多头、空头净跳数；买入卖一、卖出买一，默认每边额外1跳滑点。
- 取消订单收益标签为0；实际入场后缺退出标记未知，拟合时排除，回测仍保留全部决策并明确未平仓；迟到退出不删除。
- 不按未来价格幅度筛选特征样本；不平衡盈利与亏损类别权重，不裁掉亏损尾部，以真实条件期望为目标。
- 新交易逻辑只在预测净收益超过预设缓冲时开仓，单手、不重叠、每日最多30笔；日内亏损触线后停止新增开仓，当前单按5/8/10秒期限退出。
- 费用按交易日和开平性质计算，默认280元往返加账户已填加收；研究门控和账户确认分别记录。

数据、标签和旧策略费用重算已完成；**尚未训练第六版，尚无新模型收益结果，也没有宣称策略盈利**。
训练命令和选择边界见[第六版运行说明](第六版运行说明.md)。
"""
    (ROOT / "历史费率修正与第六版准备报告.md").write_text(report, encoding="utf-8")
    print(fixed.to_string(index=False), flush=True)
    print(rerun[["版本", "trades", "net_cny"]].to_string(index=False), flush=True)
    print(f"准备完成：{len(labeled)}决策，{len(base)} / {len(base) + len(new_features)}因子；未训练。", flush=True)


def parser():
    """账户加收必须由用户明确提供，省略时不能冒充真实账户费用。"""
    p = argparse.ArgumentParser(description="第六版数据和历史手续费准备，不训练")
    p.add_argument("--broker-open", type=float)
    p.add_argument("--broker-close-today", type=float)
    p.add_argument("--broker-close-yesterday", type=float)
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    prepare(Fees(args.broker_open, args.broker_close_today, args.broker_close_yesterday))
