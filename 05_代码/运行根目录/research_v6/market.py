"""构造可成交净收益标签及因果执行特征，保持标签与决策覆盖独立。"""

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sc_data_research import TICK, MULTIPLIER
from sc_inputs_v5 import context_for_decisions

TICK_VALUE = TICK * MULTIPLIER
DATES = ["2026-06-15", "2026-06-16", "2026-06-17", "2026-06-18", "2026-06-22", "2026-06-23", "2026-06-24"]


@dataclass(frozen=True)
class Execution:
    """默认每边额外一跳；所有场景都有真实买卖价差与延迟。"""

    latency: float = .1
    slip_ticks: int = 1
    entry_timeout: float = 2.
    max_spread: int = 3
    cooldown: float = 2.
    daily_loss: float = 2000.
    daily_limit: int = 30

    def __post_init__(self):
        """拒绝不合法执行参数，保证标签期限长于入场等待。"""
        values = [self.latency, self.entry_timeout, self.cooldown, self.daily_loss, self.daily_limit, self.max_spread, self.slip_ticks]
        if not np.isfinite(values).all() or self.latency < 0 or not 0 < self.entry_timeout < 5 or self.cooldown < 0 or self.daily_loss <= 0:
            raise ValueError("无效执行参数。")
        for value, minimum in [(self.slip_ticks, 0), (self.max_spread, 1), (self.daily_limit, 1)]:
            if int(value) != value or value < minimum:
                raise ValueError("滑点、价差和每日笔数必须为非负或正整数。")


def execution_features(data, stream):
    """新增14项当前深度、快照间隔和历史价差特征，不读取未来结果。"""
    columns = ["ts_ns", "bid_volume1", "ask_volume1", "feature_valid", "spread_ticks", "market_clock_missing"]
    quote = stream.set_index("ts_ns")
    if not quote.index.is_unique:
        raise ValueError("报价时间戳不唯一。")
    context = context_for_decisions(stream[["ts_ns"]][stream.session_name != "非连续竞价"], stream)
    active = stream[stream.session_name != "非连续竞价"][columns].copy()
    active["context"] = context.to_numpy()
    blocks, names = [], []
    for _, g in active.groupby("context", sort=False):
        g = g.copy()
        gap = g.ts_ns.diff().fillna(0).to_numpy() / 1e9
        # 薄侧深度历史最小值反映近期流动性脆弱程度，避免重复已有的一档不平衡因子。
        thin = np.log1p(np.maximum(np.minimum(g.bid_volume1, g.ask_volume1), 0))
        thin_min = pd.Series(thin.to_numpy(), index=pd.to_datetime(g.ts_ns.to_numpy())).rolling("3s", min_periods=1).min()
        f = pd.DataFrame({"ts_ns": g.ts_ns.to_numpy(),
                          "exec_bid_depth_log": np.log1p(np.maximum(g.bid_volume1, 0)),
                          "exec_ask_depth_log": np.log1p(np.maximum(g.ask_volume1, 0)),
                          "exec_min_depth_log": np.log1p(np.maximum(np.minimum(g.bid_volume1, g.ask_volume1), 0)),
                          "exec_thin_depth_min_3s": thin_min.to_numpy(),
                          "exec_last_gap": gap,
                          "exec_market_clock_missing": g.market_clock_missing.astype(float)}, index=g.index)
        for sec in (3, 10):
            idx = pd.to_datetime(g.ts_ns.to_numpy())
            times = pd.Series(gap, index=idx).rolling(f"{sec}s", min_periods=1)
            spread = pd.Series(g.spread_ticks.to_numpy(), index=idx).rolling(f"{sec}s", min_periods=1)
            f[f"exec_gap_mean_{sec}s"] = times.mean().to_numpy()
            f[f"exec_gap_max_{sec}s"] = times.max().to_numpy()
            f[f"exec_spread_max_{sec}s"] = spread.max().to_numpy()
            f[f"exec_spread_std_{sec}s"] = spread.std(ddof=0).fillna(0).to_numpy()
        names = [c for c in f if c != "ts_ns"]
        blocks.append(f)
    new = pd.concat(blocks).set_index("ts_ns")
    result = data.copy()
    for name in names:
        result[name] = result.ts_ns.map(new[name])
    if not np.isfinite(result[names].to_numpy()).all():
        raise ValueError("执行特征缺失，不能用未来填充或删除当前决策。")
    return result, names


def book_arrays(q):
    """盘口取整到跳，检查一档有效性；深度用于确认一手可成交。"""
    qt = q.ts_ns.to_numpy(np.int64)
    values = q[["bid_price1", "ask_price1", "bid_volume1", "ask_volume1"]].to_numpy(float)
    if len(qt) == 0 or (np.diff(qt) <= 0).any() or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("报价必须按时间严格递增且一档价格和数量有效。")
    if not np.allclose(values[:, :2] / TICK, np.rint(values[:, :2] / TICK), atol=1e-6, rtol=0):
        raise ValueError("成交报价不在最小跳动网格上。")
    bid, ask = np.rint(values[:, 0] / TICK).astype(int), np.rint(values[:, 1] / TICK).astype(int)
    if (ask <= bid).any():
        raise ValueError("盘口交叉。")
    return qt, bid, ask, values[:, 2], values[:, 3]


def executable_labels(data, books, fees, config=Execution(), horizons=(5, 8, 10)):
    """学习下单后的双向净跳数，取消订单记零，缺失退出标记未知而不是盈利。

    标签和固定期限回测共享100毫秒后首条报价、2秒取消、最多3跳价差、一手等规则。
    不过滤迟到退出；标签缺失仅影响拟合，不影响回测决策流。
    """
    result = data.copy()
    for h in horizons:
        if h not in (5, 8, 10):
            raise ValueError("预测周期必须为5/8/10秒。")
        for suffix in ("long", "short", "late"):
            result[f"target_{h}_{suffix}"] = np.nan
        result[f"target_{h}_exit_ns"] = pd.Series(pd.NA, index=result.index, dtype="Int64")
        result[f"target_{h}_entry_state"] = "unknown"
    delay = int(config.latency * 1e9)
    for sid, g in data.groupby("session_id", sort=False):
        qt, bid, ask, bv, av = book_arrays(books[sid])
        t = g.ts_ns.to_numpy(np.int64)
        entry = np.searchsorted(qt, t + delay, side="right" if delay == 0 else "left")
        safe = np.minimum(entry, len(qt) - 1)
        timely = (entry < len(qt)) & (qt[safe] <= t + delay + int(config.entry_timeout * 1e9))
        known_ok = (g.spread.to_numpy() <= config.max_spread + 1e-6) & (g.close_ns.to_numpy() - t > int(20e9))
        can_fill = timely & ((ask[safe] - bid[safe]) <= config.max_spread) & (bv[safe] >= 1) & (av[safe] >= 1) & known_ok
        fee = np.array([sum(fees.round_trip(day, day)) for day in g.trade_date]) / TICK_VALUE
        for h in horizons:
            exit_index = np.searchsorted(qt, t + int(h * 1e9) + delay, side="right" if delay == 0 else "left")
            xs = np.minimum(exit_index, len(qt) - 1)
            resolved = can_fill & (exit_index < len(qt)) & (exit_index > entry)
            cancelled = ~can_fill
            ylong, yshort = np.full(len(g), np.nan), np.full(len(g), np.nan)
            ylong[cancelled], yshort[cancelled] = 0., 0.
            ylong[resolved] = bid[xs[resolved]] - ask[safe[resolved]] - 2 * config.slip_ticks - fee[resolved]
            yshort[resolved] = bid[safe[resolved]] - ask[xs[resolved]] - 2 * config.slip_ticks - fee[resolved]
            result.loc[g.index, f"target_{h}_long"] = ylong
            result.loc[g.index, f"target_{h}_short"] = yshort
            result.loc[g.index, f"target_{h}_entry_state"] = np.where(cancelled, "cancelled", np.where(resolved, "filled", "unresolved"))
            result.loc[g.index[resolved], f"target_{h}_exit_ns"] = qt[xs[resolved]]
            result.loc[g.index[resolved], f"target_{h}_late"] = (qt[xs[resolved]] - t[resolved] - int(h * 1e9) - delay > int(2e9)).astype(float)
    return result


def backtest(scores, books, fees, horizon, threshold, config=Execution(), enabled=True):
    """只依据预测净收益开仓，到期平仓；逐快照监控日内损失并禁止后续开仓。

    为保持收益标签与策略对应，不另加未经训练的单笔止盈止损；日内触线只停止新增开仓，
    当前持仓仍按固定期限退出。缺失退出保留未平仓记录并阻止后续时段开仓。
    """
    audit = {"signals": 0, "entry_timeout": 0, "entry_spread_cancel": 0, "late_exits": 0,
             "unresolved_positions": 0, "open_positions": [], "daily_blocks": 0}
    columns = ["trade_date", "session_id", "decision_ns", "entry_ns", "exit_ns", "direction", "entry_price", "exit_price",
               "gross_cny", "open_fee_cny", "close_fee_cny", "fee_cny", "net_cny", "holding_seconds", "path_min", "path_max",
               "path_drawdown", "late_exit", "horizon", "predicted_net_ticks", "account_fee_confirmed"]
    if not enabled:
        return pd.DataFrame(columns=columns), audit
    if horizon not in (5, 8, 10) or not np.isfinite(threshold) or threshold < 0:
        raise ValueError("预测期限或入场收益门槛无效。")
    d = scores.sort_values("ts_ns")
    if d.ts_ns.duplicated().any() or not np.isfinite(d[["pred_long", "pred_short"]].to_numpy()).all():
        raise ValueError("预测重复或不是有限值。")
    probability_columns = [c for c in d if c.startswith("profit_probability_")]
    if probability_columns:
        if set(probability_columns) != {"profit_probability_long", "profit_probability_short"}:
            raise ValueError("盈利概率必须同时包含多空两侧。")
        values = d[probability_columns].to_numpy(float)
        if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
            raise ValueError("盈利概率必须为有限的0至1数值。")
    cache, rows, pnl, counts, stopped, occupied = {}, [], {}, {}, set(), -1
    delay = int(config.latency * 1e9)
    for r in d.itertuples():
        t, day = int(r.ts_ns), r.trade_date
        best = max(r.pred_long, r.pred_short)
        if best <= threshold or t <= occupied or r.close_ns - t <= int(20e9) or r.spread > config.max_spread + 1e-6:
            continue
        sign = 1 if r.pred_long >= r.pred_short else -1
        if hasattr(r, "profit_probability_long"):
            probability = r.profit_probability_long if sign == 1 else r.profit_probability_short
            if probability < .55:
                continue
        if day in stopped or pnl.get(day, 0) <= -config.daily_loss or counts.get(day, 0) >= config.daily_limit:
            audit["daily_blocks"] += 1
            continue
        if r.session_id not in cache:
            cache[r.session_id] = book_arrays(books[r.session_id])
        qt, bid, ask, bv, av = cache[r.session_id]
        audit["signals"] += 1
        e = int(np.searchsorted(qt, t + delay, side="right" if delay == 0 else "left"))
        expires = t + delay + int(config.entry_timeout * 1e9)
        if e >= len(qt) or qt[e] > expires:
            audit["entry_timeout"] += 1
            occupied = expires
            continue
        if ask[e] - bid[e] > config.max_spread or min(bv[e], av[e]) < 1:
            audit["entry_spread_cancel"] += 1
            occupied = int(qt[e])
            continue
        entry = ask[e] + config.slip_ticks if sign == 1 else bid[e] - config.slip_ticks
        x = int(np.searchsorted(qt, t + int(horizon * 1e9) + delay, side="right" if delay == 0 else "left"))
        if x >= len(qt):
            audit["unresolved_positions"] += 1
            audit["open_positions"].append({"entry_ns": int(qt[e]), "entry_price": entry * TICK, "direction": sign, "trade_date": day})
            break
        exit_price = bid[x] - config.slip_ticks if sign == 1 else ask[x] + config.slip_ticks
        open_fee, close_fee = fees.round_trip(day, day)
        gross = sign * (exit_price - entry) * TICK_VALUE
        total_fee = open_fee + close_fee
        mark = bid[e:x+1] - config.slip_ticks if sign == 1 else ask[e:x+1] + config.slip_ticks
        path = np.r_[0., sign * (mark - entry) * TICK_VALUE - total_fee]
        if (pnl.get(day, 0) + path[1:] <= -config.daily_loss).any():
            stopped.add(day)
        late = qt[x] - t - int(horizon * 1e9) - delay > int(2e9)
        audit["late_exits"] += int(late)
        rows.append({"trade_date": day, "session_id": r.session_id, "decision_ns": t, "entry_ns": int(qt[e]), "exit_ns": int(qt[x]),
                     "direction": sign, "entry_price": entry * TICK, "exit_price": exit_price * TICK,
                     "gross_cny": gross, "open_fee_cny": open_fee, "close_fee_cny": close_fee, "fee_cny": total_fee,
                     "net_cny": gross - total_fee, "holding_seconds": (qt[x] - qt[e]) / 1e9,
                     "path_min": float(path.min()), "path_max": float(path.max()),
                     "path_drawdown": float((np.maximum.accumulate(path) - path).max()), "late_exit": bool(late),
                     "horizon": horizon, "predicted_net_ticks": best, "account_fee_confirmed": fees.account_confirmed})
        pnl[day] = pnl.get(day, 0) + gross - total_fee
        counts[day] = counts.get(day, 0) + 1
        occupied = int(qt[x]) + int(config.cooldown * 1e9)
    return pd.DataFrame(rows, columns=columns), audit
