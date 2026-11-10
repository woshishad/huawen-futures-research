"""只读诊断八秒盈利机会、预测覆盖与漏判，不训练或修改任何交易模型。"""

import os
# 限制数值库线程，诊断无需与训练争抢资源。
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

from pathlib import Path
import sys
import json
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research_v10"))
from common_v10 import DATES, META, SIDES, Fees, Execution, TICK, TICK_VALUE, book_arrays, read, digest
from policy_v10 import calibrated
from sc_data_research import read_raw, prepare_stream, chinese_plot_style
import matplotlib.pyplot as plt

OUT = ROOT / "output_v10_opportunities"
KINDS = {"fixed": "原策略固定8秒", "hold8": "入场后严格8秒内", "decision8": "决策后严格8秒内"}


def save_csv(frame, name):
    """使用带编码标记的中文表格，纳秒整数还会同时保存在Parquet中。"""
    frame.to_csv(OUT / name, index=False, encoding="utf-8-sig")


def local_time(values):
    """保留纳秒精度并显式写出北京时间，夜盘同时保留另列的交易日。"""
    return pd.to_datetime(values, unit="ns", utc=True).dt.tz_convert("Asia/Shanghai").astype(str)


def time_column(qt, indexes):
    """未知时间使用整数可空列，不能将纳秒经浮点中转。"""
    values = pd.array(qt[np.maximum(indexes, 0)], dtype="Int64")
    values[indexes < 0] = pd.NA
    return values


def best_windows(qt, bid, ask, entry, deadlines, fee_ticks, ex):
    """只用于事后诊断：遍历合法退出报价，禁止把最优退出用于模型输入。

    最早退出报价不早于入场后一个下单延迟。首次净浮盈触发之后再延迟一次，
    因此额外记录的首次浮盈退出并不假设看见报价后仍能在旧价成交。
    """
    n = len(entry)
    best = np.full((n, 2), np.nan)
    exit_index = np.full((n, 2), -1, dtype=np.int64)
    first_index = np.full((n, 2), -1, dtype=np.int64)
    trigger_index = np.full((n, 2), -1, dtype=np.int64)
    first_net = np.full((n, 2), np.nan)
    delay = int(ex.latency * 1e9)
    for i, e in enumerate(entry):
        if e < 0:
            continue
        lo = int(np.searchsorted(qt, qt[e] + delay, side="right" if delay == 0 else "left"))
        hi = int(np.searchsorted(qt, deadlines[i], side="right"))
        lo = max(lo, e + 1)
        if lo >= hi:
            continue
        for side, path in enumerate((bid[lo:hi] - ask[e], bid[e] - ask[lo:hi])):
            net = path - 2 * ex.slip_ticks - fee_ticks
            k = int(net.argmax())
            best[i, side], exit_index[i, side] = net[k], lo + k
            profitable = np.flatnonzero(net > 0)
            if len(profitable):
                trigger = lo + int(profitable[0])
                trigger_index[i, side] = trigger
                x = int(np.searchsorted(qt, qt[trigger] + delay, side="right" if delay == 0 else "left"))
                if x < hi:
                    first_index[i, side] = x
                    move = bid[x] - ask[e] if side == 0 else bid[e] - ask[x]
                    first_net[i, side] = move - 2 * ex.slip_ticks - fee_ticks
    return best, exit_index, trigger_index, first_index, first_net


def scan_session(g, fees, ex):
    """全量有效一档快照均作为假设决策点，分开记录市场机会和当前规则许可。"""
    qt, bid, ask, bv, av = book_arrays(g)
    assert (bv >= 1).all() and (av >= 1).all(), "本诊断要求退出盘口至少一手"
    t = qt.copy()
    delay = int(ex.latency * 1e9)
    e = np.searchsorted(qt, t + delay, side="right" if delay == 0 else "left")
    es = np.minimum(e, len(qt) - 1)
    timely = (e < len(qt)) & (qt[es] <= t + delay + int(ex.entry_timeout * 1e9))
    # 不把被当前价差、收盘规则拦住的时点悄悄从市场全集删除。
    known = (ask - bid <= ex.max_spread) & (g.close_ns.to_numpy() - t > int(20e9))
    entry_spread = ask[es] - bid[es]
    allowed = timely & known & (entry_spread <= ex.max_spread) & (bv[es] >= 1) & (av[es] >= 1)
    e = np.where(timely, e, -1)
    x = np.searchsorted(qt, t + int(8e9) + delay, side="right" if delay == 0 else "left")
    resolved = timely & (x < len(qt)) & (x > e)
    x = np.where(resolved, x, -1)
    xs = np.maximum(x, 0)
    day = str(g.trade_date.iloc[0])
    open_fee, close_fee = fees.round_trip(day, day)
    fee_ticks = (open_fee + close_fee) / TICK_VALUE
    fixed = np.column_stack((bid[xs] - ask[es], bid[es] - ask[xs])).astype(float)
    fixed -= 2 * ex.slip_ticks + fee_ticks
    fixed[~resolved] = np.nan
    base_columns = ["ts_ns", "trade_date", "session_id", "close_ns", "coverage", "is_decision", "prediction_available"]
    result = g[base_columns].reset_index(drop=True).copy()
    result["spread"] = ask - bid
    result["known_eligible"] = known
    result["timely_entry"] = timely
    result["entry_allowed"] = allowed
    result["entry_spread"] = np.where(timely, entry_spread, np.nan)
    result["entry_ns"] = time_column(qt, e)
    result["bid_entry"] = np.where(timely, bid[es] * TICK, np.nan)
    result["ask_entry"] = np.where(timely, ask[es] * TICK, np.nan)
    result["fee_cny"] = open_fee + close_fee
    result["slip_ticks_per_side"] = ex.slip_ticks
    result["account_fee_confirmed"] = fees.account_confirmed
    result["fixed_exit_ns"] = time_column(qt, x)
    result["fixed_holding_seconds"] = np.where(resolved, (qt[xs] - qt[es]) / 1e9, np.nan)
    result["fixed_total_seconds"] = np.where(resolved, (qt[xs] - t) / 1e9, np.nan)
    for side, name in enumerate(SIDES):
        result[f"fixed_{name}"] = fixed[:, side]
        result[f"label_{name}"] = np.where(allowed, fixed[:, side], 0.)
        result[f"fixed_exit_price_{name}"] = np.where(resolved, (bid[xs] - ex.slip_ticks if side == 0 else ask[xs] + ex.slip_ticks) * TICK, np.nan)
        result[f"entry_price_{name}"] = np.where(timely, (ask[es] + ex.slip_ticks if side == 0 else bid[es] - ex.slip_ticks) * TICK, np.nan)
    for kind, deadlines in (("hold8", qt[es] + int(8e9)), ("decision8", t + int(8e9))):
        net, exits, triggers, firsts, first_net = best_windows(qt, bid, ask, e, deadlines, fee_ticks, ex)
        for side, name in enumerate(SIDES):
            result[f"{kind}_{name}"] = net[:, side]
            result[f"{kind}_exit_ns_{name}"] = time_column(qt, exits[:, side])
            safe = np.maximum(exits[:, side], 0)
            prices = (bid[safe] - ex.slip_ticks if side == 0 else ask[safe] + ex.slip_ticks) * TICK
            result[f"{kind}_exit_price_{name}"] = np.where(exits[:, side] >= 0, prices, np.nan)
            if kind == "hold8":
                result[f"first_profit_trigger_ns_{name}"] = time_column(qt, triggers[:, side])
                result[f"first_profit_exit_ns_{name}"] = time_column(qt, firsts[:, side])
                result[f"first_profit_net_{name}"] = first_net[:, side]
    return result


def coverage_stream(stream, data):
    """重建历史预热与每秒首条决策选择，并逐点对照冻结决策时间戳。"""
    active = stream[stream.session_name != "非连续竞价"].copy()
    reason = pd.Series("特征无效", index=active.index, dtype=object)
    candidates = []
    for _, g in active.groupby("session_id", sort=False):
        reset = ~g.feature_valid | ~g.feature_valid.shift(fill_value=False)
        reset |= (g.ts_ns.diff() > 5e9) | (g.trade_volume.diff() < 0) | (g.trade_balance.diff() < 0)
        segment = reset.cumsum()
        for _, block in g[g.feature_valid].groupby(segment[g.feature_valid], sort=False):
            warm = block.ts_ns - int(block.ts_ns.iloc[0]) >= int(30e9)
            reason.loc[block.index] = "历史不足30秒"
            ready = block.index[warm]
            reason.loc[ready] = "同秒额外快照"
            candidates.extend(ready)
    candidate = active.loc[sorted(candidates)].copy()
    first = ~pd.DataFrame({"session": candidate.session_id, "second": candidate.ts_ns // int(1e9)}).duplicated()
    actual = candidate.loc[first, "ts_ns"].sort_values().to_numpy(np.int64)
    np.testing.assert_array_equal(actual, data.ts_ns.to_numpy(np.int64))
    reason.loc[candidate.index[first]] = "已有决策"
    active["coverage"] = reason
    active["is_decision"] = active.ts_ns.isin(data.ts_ns)
    active["prediction_available"] = active.is_decision & (active.trade_date != DATES[0])
    return active[active.top_valid].copy()


def opportunity_rows(audit):
    """每种退出定义、每个盈利方向单独一行，不将重叠时间点累加成收益。"""
    parts = []
    for kind, title in KINDS.items():
        for side, name in enumerate(SIDES):
            rows = audit[audit[f"{kind}_{name}"] > 0].copy()
            cols = ["ts_ns", "trade_date", "session_id", "coverage", "is_decision", "prediction_available", "known_eligible", "entry_allowed", "entry_ns", "spread", "entry_spread", "fee_cny", "account_fee_confirmed"]
            piece = rows[cols].copy()
            piece["定义"], piece["方向"] = title, "多" if side == 0 else "空"
            piece["exit_ns"] = rows["fixed_exit_ns"] if kind == "fixed" else rows[f"{kind}_exit_ns_{name}"]
            piece["入场价"] = rows[f"entry_price_{name}"]
            piece["退出价"] = rows[f"{kind}_exit_price_{name}"]
            piece["净收益_跳"] = rows[f"{kind}_{name}"]
            piece["净收益_元每手"] = piece["净收益_跳"] * TICK_VALUE
            piece["持仓秒"] = (piece.exit_ns - piece.entry_ns).astype(float) / 1e9
            piece["决策到退出秒"] = (piece.exit_ns - piece.ts_ns).astype(float) / 1e9
            if kind == "hold8":
                piece["首次浮盈触发后延迟退出净跳"] = rows[f"first_profit_net_{name}"]
                piece["first_profit_exit_ns"] = rows[f"first_profit_exit_ns_{name}"]
            # 片段只是将相邻时间点压缩展示，不能解释为独立可成交笔数。
            starts = (piece.session_id != piece.session_id.shift()) | (piece.ts_ns.diff() > int(8e9))
            piece["机会片段"] = kind + "_" + name + "_" + starts.cumsum().astype(str)
            parts.append(piece)
    result = pd.concat(parts, ignore_index=True)
    for key in ("ts_ns", "entry_ns", "exit_ns", "first_profit_exit_ns"):
        if key in result:
            result[key] = result[key].astype("Int64")
            result[key + "_北京时间"] = local_time(result[key])
    return result.sort_values(["ts_ns", "定义", "方向"]).reset_index(drop=True)


def summarize_market(audit, points):
    """输出逐日、时段和覆盖来源统计，分母为独特时点而不是方向行数。"""
    records = []
    for key in ("trade_date", "session_id", "coverage"):
        for value, g in audit.groupby(key, sort=True):
            record = {"分组": key, "取值": value, "有效快照": len(g), "决策点": int(g.is_decision.sum()), "有预测点": int(g.prediction_available.sum())}
            for kind in KINDS:
                profit = (g[[f"{kind}_{s}" for s in SIDES]] > 0).any(axis=1)
                allowed = profit & g.entry_allowed
                record.update({f"{kind}_市场机会": int(profit.sum()), f"{kind}_规则内机会": int(allowed.sum()),
                               f"{kind}_决策机会": int((allowed & g.is_decision).sum()),
                               f"{kind}_有预测机会": int((allowed & g.prediction_available).sum())})
            records.append(record)
    save_csv(pd.DataFrame(records), "行情机会与覆盖分布.csv")
    episodes = points.groupby(["定义", "方向", "机会片段"], sort=False).agg(
        交易日=("trade_date", "first"), 时段=("session_id", "first"), 开始=("ts_ns_北京时间", "first"),
        结束=("ts_ns_北京时间", "last"), 快照点数=("ts_ns", "size"), 有预测点数=("prediction_available", "sum"),
        规则允许点数=("entry_allowed", "sum"), 最大事后净跳=("净收益_跳", "max")).reset_index()
    save_csv(episodes, "重叠机会片段.csv")
    return pd.DataFrame(records)


def model_diagnostics(audit, plan):
    """对齐已有的前推预测；校准只能读取预测日之前的残差。"""
    base = audit[audit.prediction_available].set_index("ts_ns")
    summary, bins, matches, model_full = [], [], [], {}
    for config in plan["configs"]:
        model = config["id"]
        cals = read(ROOT / "output_v10/calibration" / f"{model}.json")
        parts = []
        for suffix, calkey in ((DATES[1], None), (DATES[2], "before17"), (DATES[3], "before18"), ("final", "final")):
            s = pd.read_parquet(ROOT / "output_v10/predictions" / f"{model}_{suffix}.parquet")
            raw = s[["mean_long", "mean_short"]].to_numpy(float)
            mean, q = calibrated(s, cals[calkey] if calkey else None)
            b = base.loc[s.ts_ns].reset_index()
            pd.testing.assert_frame_equal(s[META].reset_index(drop=True), b[META].reset_index(drop=True), check_dtype=False, atol=1e-6)
            d = b[["ts_ns", "trade_date", "session_id", "spread", "known_eligible", "entry_allowed"]].copy()
            d["model"], d["phase"] = model, suffix
            d["tie"] = mean[:, 0] == mean[:, 1]
            chosen = mean.argmax(axis=1)
            d["preferred_side"] = np.where(d.tie, "平局", np.where(chosen == 0, "多", "空"))
            d["best_mean"] = mean.max(axis=1)
            d["raw_best"] = raw.max(axis=1)
            d["positive_signal"] = (mean.max(axis=1) > 0) & b.known_eligible.to_numpy()
            d["tail_threshold"] = cals[calkey]["tail_threshold"] if calkey else np.nan
            d["historical_tail"] = d.best_mean > d.tail_threshold
            # 分位排名只作事后分布图；交易信号绝不使用当前阶段的整体分位排名。
            d["diagnostic_percentile"] = d.best_mean.rank(pct=True, method="average")
            for side, name in enumerate(SIDES):
                d[f"raw_{name}"] = raw[:, side]
                d[f"pred_{name}"] = mean[:, side]
                d[f"q10_{name}"] = q[:, side, 0]
                d[f"q90_{name}"] = q[:, side, 2]
                for kind in KINDS:
                    d[f"{kind}_{name}"] = b[f"{kind}_{name}"].to_numpy()
            for kind in KINDS:
                y = d[[f"{kind}_{name}" for name in SIDES]].to_numpy()
                profitable = (y > 0) & b.entry_allowed.to_numpy()[:, None]
                d[f"{kind}_opportunity"] = profitable.any(axis=1)
                d[f"{kind}_chosen_profit"] = profitable[np.arange(len(d)), chosen]
                d[f"{kind}_chosen_net"] = y[np.arange(len(d)), chosen]
            parts.append(d)
        full = pd.concat(parts, ignore_index=True)
        assert len(full) == len(base) and full.ts_ns.is_unique
        np.testing.assert_array_equal(np.sort(full.ts_ns), np.sort(base.index))
        full.to_parquet(OUT / f"预测逐点_{model}.parquet", index=False)
        model_full[model] = full
        for stage, g in [("全部前推日", full), ("后三日", full[full.phase == "final"])] + list(full.groupby("trade_date", sort=True)):
            for kind in KINDS:
                opp = g[f"{kind}_opportunity"]
                correct = opp & g[f"{kind}_chosen_profit"] & ~g.tie
                wrong = opp & ~g[f"{kind}_chosen_profit"] & ~g.tie
                tail = g.historical_tail & g.known_eligible
                net = g[f"{kind}_chosen_net"].where(g.entry_allowed, 0.)
                positives = g.positive_signal
                summary.append(dict(模型=model, 阶段=stage, 定义=KINDS[kind], 预测点=len(g),
                                    真实机会点=int(opp.sum()), 方向正确=int(correct.sum()), 方向相反=int(wrong.sum()),
                                    方向平局=int((opp & g.tie).sum()), 方向正确率=float(correct.sum()/opp.sum()) if opp.any() else None,
                                    原始均值过零点=int((g.raw_best > 0).sum()), 校准均值过零点=int((g.best_mean > 0).sum()),
                                    预测正信号=int(positives.sum()), 真阳性=int((positives & g[f"{kind}_chosen_profit"]).sum()),
                                    假阳性=int((positives & ~g[f"{kind}_chosen_profit"]).sum()),
                                    最高预测净跳=float(g.best_mean.max()), 历史高分点=int(tail.sum()),
                                    历史高分捕获机会=int((tail & g[f"{kind}_chosen_profit"]).sum()),
                                    历史高分选中亏损点=int((tail & (net < 0)).sum()),
                                    历史高分平均净跳=float(net[tail].mean()) if tail.any() else None,
                                    盈利方向均值预测平均值=float(g.loc[opp, [f"pred_{s}" for s in SIDES]].to_numpy()[g.loc[opp, [f"{kind}_{s}" for s in SIDES]].to_numpy() > 0].mean()) if opp.any() else None))
        for phase, g in full.groupby("phase", sort=False):
            categories = pd.cut(g.diagnostic_percentile, [0, .5, .9, .95, .99, 1], labels=["后50%", "50%-90%", "90%-95%", "95%-99%", "前1%"], include_lowest=True)
            for bucket, z in g.groupby(categories, observed=True):
                for kind in KINDS:
                    bins.append(dict(模型=model, 阶段=phase, 定义=KINDS[kind], 分数区间=str(bucket), 点数=len(z),
                                     真实机会=int(z[f"{kind}_opportunity"].sum()), 选中盈利方向=int(z[f"{kind}_chosen_profit"].sum()),
                                     选中方向平均净跳=float(z[f"{kind}_chosen_net"].where(z.entry_allowed, 0.).mean()),
                                     最低预测净跳=float(z.best_mean.min()), 最高预测净跳=float(z.best_mean.max())))
        for kind, title in KINDS.items():
            for side, name in enumerate(SIDES):
                hit = full[(full[f"{kind}_{name}"] > 0) & full.entry_allowed].copy()
                preferred = "多" if side == 0 else "空"
                hit["定义"], hit["实际盈利方向"] = title, preferred
                hit["盈利方向预测净跳"] = hit[f"pred_{name}"]
                hit["盈利方向实际净跳"] = hit[f"{kind}_{name}"]
                hit["诊断"] = np.select([hit.tie, hit.preferred_side != preferred, hit[f"pred_{name}"] <= 0],
                                         ["方向平局", "偏好方向相反", "方向一致但净均值未过零"], default="通过零收益门槛")
                matches.append(hit)
        print(f"已对齐 {model}：{len(full):,} 个前推预测点", flush=True)
    summary = pd.DataFrame(summary)
    save_csv(summary, "模型机会覆盖与误判.csv")
    save_csv(pd.DataFrame(bins), "预测分数与机会分布.csv")
    matched = pd.concat(matches, ignore_index=True)
    matched["决策北京时间"] = local_time(matched.ts_ns)
    # 纳秒精确连接，不使用nearest/asof，不给未预测快照借用未来预测。
    points = opportunity_rows(audit)
    details = points[["ts_ns", "定义", "方向", "entry_ns", "exit_ns", "入场价", "退出价", "净收益_元每手", "机会片段"]]
    matched = matched.merge(details, left_on=["ts_ns", "定义", "实际盈利方向"], right_on=["ts_ns", "定义", "方向"], validate="many_to_one")
    save_csv(matched, "盈利点与模型预测对照.csv")
    return summary, pd.DataFrame(bins), matched, model_full


def independent_checks(audit, books, data, fees, ex):
    """全量核对旧标签，并以独立逐条循环核对真实窗口及成交价格。"""
    d = audit.set_index("ts_ns").loc[data.ts_ns]
    count = 0
    for name in SIDES:
        np.testing.assert_allclose(d[f"label_{name}"], data[f"target_8_{name}"], atol=1e-10, rtol=0, equal_nan=True)
        count += len(data)
    expected_exit = d.fixed_exit_ns.where(d.entry_allowed)
    pd.testing.assert_series_equal(expected_exit.reset_index(drop=True), data.target_8_exit_ns.reset_index(drop=True), check_names=False)
    checked = 0
    # 覆盖各时段、盈利点与普通点的确定性抽样；这里没有训练集随机切分。
    for sid, g in audit.groupby("session_id", sort=False):
        qt, bid, ask, _, _ = book_arrays(books[sid])
        profitable = (g[[f"hold8_{s}" for s in SIDES]] > 0).any(axis=1)
        samples = pd.concat([g.iloc[::max(1, len(g)//16)], g[profitable].iloc[:12], g.tail(3)]).drop_duplicates("ts_ns")
        for row in samples.itertuples(index=False):
            if pd.isna(row.entry_ns):
                continue
            e = int(np.searchsorted(qt, row.entry_ns))
            fee = sum(fees.round_trip(row.trade_date, row.trade_date)) / TICK_VALUE
            for kind in ("hold8", "decision8"):
                deadline = (row.entry_ns if kind == "hold8" else row.ts_ns) + int(8e9)
                candidates = [i for i in range(e+1, len(qt)) if qt[i] >= row.entry_ns + int(ex.latency*1e9) and qt[i] <= deadline]
                for side, name in enumerate(SIDES):
                    values = [(bid[i]-ask[e] if side == 0 else bid[e]-ask[i])-2*ex.slip_ticks-fee for i in candidates]
                    expected = max(values) if values else np.nan
                    np.testing.assert_allclose(getattr(row, f"{kind}_{name}"), expected, atol=1e-10, rtol=0, equal_nan=True)
                    if values:
                        k = candidates[int(np.argmax(values))]
                        assert getattr(row, f"{kind}_exit_ns_{name}") == qt[k]
                    checked += 1
    for kind in ("hold8", "decision8"):
        for name in SIDES:
            exit_ns = audit[f"{kind}_exit_ns_{name}"]
            origin = audit.entry_ns if kind == "hold8" else audit.ts_ns
            assert ((exit_ns-origin).dropna() <= int(8e9)).all()
            assert ((exit_ns-audit.entry_ns).dropna() >= int(ex.latency*1e9)).all()
    return {"旧标签全量核对值": count, "旧退出时间核对": len(data), "独立窗口抽查侧数": checked}


def plot_results(audit, summary, bins, matched, models):
    """输出静态中文图，避免把事后最佳退出误绘成实际策略资金曲线。"""
    chinese_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, kind in zip(axes, ("fixed", "hold8")):
        profitable = (audit[[f"{kind}_{s}" for s in SIDES]] > 0).any(axis=1) & audit.entry_allowed
        display = audit[profitable].copy()
        display.loc[display.is_decision & ~display.prediction_available, "coverage"] = "首日训练无前推预测"
        display.loc[display.prediction_available, "coverage"] = "有前推预测"
        table = display.groupby(["trade_date", "coverage"]).size().unstack(fill_value=0).reindex(DATES, fill_value=0)
        table.index = table.index.str[5:]
        table.plot.bar(stacked=True, ax=ax)
        ax.set_title(KINDS[kind] + "：规则内机会点")
        ax.set_xlabel("交易日"); ax.set_ylabel("快照时点数（有重叠）")
        ax.legend(title="覆盖状态", fontsize=8)
        ax.tick_params(axis="x", rotation=0)
    fig.tight_layout(); fig.savefig(OUT / "01_逐日机会与预测覆盖.png", dpi=160); plt.close(fig)
    selected = summary[(summary.阶段 == "后三日") & (summary.定义 == KINDS["fixed"])].set_index("模型")
    fig, ax = plt.subplots(figsize=(11, 5))
    selected[["方向正确", "方向相反", "方向平局"]].plot.bar(stacked=True, ax=ax)
    count = int(selected["真实机会点"].iloc[0])
    ax.set_ylabel("真实盈利决策点数"); ax.set_title(f"后三日{count}个固定8秒盈利点：相对方向判断；净均值过零另计")
    ax.set_xlabel(""); ax.tick_params(axis="x", rotation=30)
    fig.tight_layout(); fig.savefig(OUT / "02_模型方向漏判分布.png", dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, model in zip(axes, ("lgb_pool", "cat_deeper", "tcn8")):
        g = models[model]
        g = g[g.phase == "final"]
        edges = np.linspace(-7.5, 0, 51)
        for positive, title in ((False, "非盈利机会点"), (True, "真实盈利机会点")):
            ax.hist(g.loc[g.fixed_opportunity == positive, "best_mean"], bins=edges, density=True, alpha=.5, label=title)
        ax.axvline(0, color="red", linestyle="--", label="开仓最低门槛")
        ax.set_title(model); ax.set_xlabel("较高侧预测净收益（跳）")
        ax.set_ylabel("分布密度"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "03_机会与预测分数分布.png", dpi=160); plt.close(fig)
    # 例子去除同一机会片段的重复，按每类实际收益降序列举，不声称代表全体。
    focus = matched[(matched.model == "lgb_pool") & (matched.phase == "final") & (matched.定义 == KINDS["fixed"])].copy()
    examples = pd.concat([g.sort_values("盈利方向实际净跳", ascending=False).drop_duplicates("机会片段").head(3)
                          for _, g in focus.groupby("诊断", sort=False)])
    save_csv(examples, "主模型具体漏判示例.csv")


def verify_frozen():
    """检查冻结输入、源码和既有产物，确认诊断没有改动研究结果。"""
    counts = {}
    for version in (9, 10):
        base = ROOT / f"output_v{version}"
        manifest = read(base / "output_manifest.json")
        for name, expected in manifest.items():
            assert digest(base / name) == expected, f"既有产物变化：{base/name}"
        counts[f"v{version}_冻结产物"] = len(manifest)
    plan = read(ROOT / "output_v10/experiment_plan.json")
    for section in ("inputs", "code", "upstream_code"):
        for name, expected in plan[section].items():
            assert digest(ROOT / name) == expected, f"冻结输入变化：{name}"
    return counts


def main():
    """逐步执行市场扫描、预测对齐和独立核查，全程没有fit调用。"""
    OUT.mkdir(exist_ok=True)
    plan = read(ROOT / "output_v10/experiment_plan.json")
    data = pd.read_parquet(ROOT / plan["dataset_path"], columns=META + ["target_8_long", "target_8_short", "target_8_exit_ns"])
    books = joblib.load(ROOT / plan["books_path"])
    fees, ex = Fees(**plan["fees"]), Execution(**plan["execution"])
    raw = read_raw()
    stream = prepare_stream(raw)
    active = coverage_stream(stream, data)
    assert active.ts_ns.is_unique
    np.testing.assert_array_equal(np.sort(active.ts_ns), np.sort(np.concatenate([q.ts_ns.to_numpy() for q in books.values()])))
    quality = dict(原始行数=len(raw), 非连续竞价=int((stream.session_name == "非连续竞价").sum()),
                   连续竞价一档无效=int(((stream.session_name != "非连续竞价") & ~stream.top_valid).sum()),
                   有效一档快照=len(active), 决策点=len(data), 前推预测点=int(active.prediction_available.sum()))
    parts = []
    for i, (_, g) in enumerate(active.groupby("session_id", sort=False), 1):
        parts.append(scan_session(g, fees, ex))
        print(f"快照扫描 {i}/{len(books)}：{g.session_id.iloc[0]}，{len(g):,}条", flush=True)
    audit = pd.concat(parts, ignore_index=True).sort_values("ts_ns").reset_index(drop=True)
    audit.to_parquet(OUT / "全部有效快照审计.parquet", index=False)
    points = opportunity_rows(audit)
    points.to_parquet(OUT / "全部盈利时间点.parquet", index=False)
    save_csv(points, "全部盈利时间点.csv")
    market = summarize_market(audit, points)
    summary, bins, matched, models = model_diagnostics(audit, plan)
    print("正在独立核对全部旧标签、严格8秒窗口和冻结哈希", flush=True)
    checks = independent_checks(audit, books, data, fees, ex)
    checks.update(verify_frozen())
    plot_results(audit, summary, bins, matched, models)
    result = {"状态": "完成", "质量与覆盖": quality, "核对": checks, "训练新模型": False,
              "修改策略": False, "independent_unseen": False, "account_fee_confirmed": fees.account_confirmed,
              "definitions": KINDS, "机会方向行数": len(points), "机会预测对照行数": len(matched)}
    (OUT / "诊断摘要.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
