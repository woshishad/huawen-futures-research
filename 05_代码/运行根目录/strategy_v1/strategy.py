"""冻结预测驱动的短周期共振策略；不拟合模型、不用未来标签决定交易。"""

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sc_data_research import TICK, MULTIPLIER, FEE
from sc_backtest_v5 import COLUMNS


@dataclass(frozen=True)
class Rules:
    """预先固定规则，不按后三日收益寻找最优参数。"""

    primary_score: float = .4
    confirmation_score: float = .2
    max_spread_ticks: int = 1
    book_support: float = .1
    confirmation_gap_seconds: float = 2.
    horizon_seconds: int = 5
    latency_seconds: float = .1
    entry_timeout_seconds: float = 2.
    cooldown_seconds: float = 10.
    stop_loss_ticks: int = 3
    take_profit_ticks: int = 4
    daily_loss_cny: float = 2000.
    max_trades_per_day: int = 30
    fee_per_side: float = FEE
    slip_ticks: int = 0

    def __post_init__(self):
        """提前拒绝负成本、无效时间和非整数跳数。"""
        positive = [self.primary_score, self.confirmation_score, self.confirmation_gap_seconds,
                    self.horizon_seconds, self.entry_timeout_seconds, self.daily_loss_cny]
        nonnegative = [self.latency_seconds, self.cooldown_seconds, self.fee_per_side, self.book_support]
        if not np.isfinite(positive + nonnegative).all() or min(positive) <= 0 or min(nonnegative) < 0:
            raise ValueError("规则时间、成本和阈值不合法。")
        if self.horizon_seconds not in (5, 8, 10) or self.entry_timeout_seconds >= self.horizon_seconds:
            raise ValueError("预测周期必须为5/8/10秒，入场等待必须短于预测周期。")
        for value, minimum in [(self.max_spread_ticks, 1), (self.stop_loss_ticks, 1),
                               (self.take_profit_ticks, 1), (self.max_trades_per_day, 1), (self.slip_ticks, 0)]:
            if not np.isfinite(value) or int(value) != value or value < minimum:
                raise ValueError("跳数和每日笔数必须为合法整数。")


def signals(primary, confirmation, factors, rules=Rules(), mode="full"):
    """只消费明确的当前/历史字段；标签缺失、评价锚点不改变信号覆盖。"""
    if mode not in ("spread_only", "consensus", "full"):
        raise ValueError("不支持的规则消融。")
    meta = ["ts_ns", "trade_date", "session_id", "session_name", "close_ns", "spread"]
    p = primary[meta + ["p_down", "p_flat", "p_up"]].copy()
    p = p.sort_values("ts_ns").reset_index(drop=True)
    if p.ts_ns.duplicated().any():
        raise ValueError("主预测时间戳重复。")
    c = confirmation[["ts_ns", "trade_date", "session_id", "p_down", "p_up"]].copy()
    c = c.rename(columns={"trade_date": "confirm_date", "session_id": "confirm_session",
                          "p_down": "confirm_down", "p_up": "confirm_up"})
    p = p.merge(c, on="ts_ns", how="left", validate="one_to_one", sort=False)
    if p.confirm_date.isna().any() or not (p.trade_date == p.confirm_date).all() or not (p.session_id == p.confirm_session).all():
        raise ValueError("5秒与8秒预测必须来自相同决策时点和时段。")
    fields = ["ts_ns", "weighted_imbalance", "volume_5s", "feature_context_id"]
    p = p.merge(factors[fields], on="ts_ns", how="left", validate="one_to_one", sort=False)
    if p[fields].isna().any().any():
        raise ValueError("缺少因果盘口或成交特征，不能静默删行。")
    scores = p[["p_down", "p_flat", "p_up", "confirm_down", "confirm_up"]].to_numpy()
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError("预测分数无效。")
    p["primary_edge"] = p.p_up - p.p_down
    p["confirmation_edge"] = p.confirm_up - p.confirm_down
    p["direction"] = np.where(p.primary_edge >= 0, 1, -1)
    directional = np.where(p.direction == 1, p.p_up, p.p_down)
    qualified = ((p.primary_edge.abs() >= rules.primary_score)
                 & (directional > p.p_flat)
                 & (p.spread <= rules.max_spread_ticks + 1e-6))
    if mode in ("consensus", "full"):
        qualified &= p.direction * p.confirmation_edge >= rules.confirmation_score
    if mode == "full":
        qualified &= (p.direction * p.weighted_imbalance >= rules.book_support) & (p.volume_5s > 0)
        # 连续确认取已到达的上一条，异常片段或大于2秒的间隔不能继承。
        same = (p.feature_context_id == p.feature_context_id.shift()) & (p.session_id == p.session_id.shift())
        recent = p.ts_ns.diff().between(1, int(rules.confirmation_gap_seconds * 1e9))
        qualified &= qualified.shift(fill_value=False) & same & recent & (p.direction == p.direction.shift())
    p["eligible"] = qualified
    # 禁止带入target、evaluation_anchor等未来可用性字段。
    return p[meta + ["weighted_imbalance", "volume_5s", "feature_context_id", "primary_edge",
                     "confirmation_edge", "direction", "eligible"]]


TRADE_COLUMNS = COLUMNS + ["exit_reason", "exit_trigger_ns", "entry_spread_ticks", "exit_spread_ticks",
                           "directional_mid_move_ticks", "spread_cost_ticks", "slippage_cost_ticks"]


def simulate(decisions, books, rules=Rules(), enabled=True):
    """单手主动成交，退出只由已观察报价触发；中间价只用于事后成本归因。"""
    audit = {"signals": 0, "entry_timeout": 0, "entry_spread_cancel": 0,
             "depth_cancel": 0, "late_exits": 0, "unresolved_positions": 0,
             "daily_loss_blocks": 0, "daily_limit_blocks": 0, "open_positions": []}
    records = []
    if not enabled:
        return pd.DataFrame(columns=TRADE_COLUMNS), audit
    d = decisions.sort_values("ts_ns")
    if d.ts_ns.duplicated().any():
        raise ValueError("决策时间戳重复。")
    delay = int(rules.latency_seconds * 1e9)
    tick_value = TICK * MULTIPLIER
    occupied_until = -1
    daily_pnl, daily_count, stopped_days, cache = {}, {}, set(), {}
    for row in d[d.eligible].itertuples():
        t, day = int(row.ts_ns), row.trade_date
        if t <= occupied_until or row.close_ns - t <= int(20e9):
            continue
        if day in stopped_days or daily_pnl.get(day, 0.) <= -rules.daily_loss_cny:
            audit["daily_loss_blocks"] += 1
            continue
        if daily_count.get(day, 0) >= rules.max_trades_per_day:
            audit["daily_limit_blocks"] += 1
            continue
        audit["signals"] += 1
        if row.session_id not in cache:
            q = books[row.session_id]
            if not q.ts_ns.is_monotonic_increasing or q.ts_ns.duplicated().any():
                raise ValueError("报价时间必须严格递增。")
            raw_prices = q[["bid_price1", "ask_price1"]].to_numpy()
            if not np.isfinite(raw_prices).all() or (raw_prices <= 0).any():
                raise ValueError("成交报价无效。")
            if not np.allclose(raw_prices / TICK, np.rint(raw_prices / TICK), atol=1e-6, rtol=0):
                raise ValueError("成交报价不在最小跳动网格。")
            if not (q.ask_price1 > q.bid_price1).all():
                raise ValueError("买卖报价交叉。")
            cache[row.session_id] = (q.ts_ns.to_numpy(np.int64), np.rint(q.bid_price1 / TICK).to_numpy(int),
                                     np.rint(q.ask_price1 / TICK).to_numpy(int),
                                     q.bid_volume1.to_numpy(), q.ask_volume1.to_numpy())
        qt, qb, qa, bv, av = cache[row.session_id]
        e = int(np.searchsorted(qt, t + delay, side="right" if delay == 0 else "left"))
        expiry = t + delay + int(rules.entry_timeout_seconds * 1e9)
        if e == len(qt) or qt[e] > expiry:
            audit["entry_timeout"] += 1
            occupied_until = expiry
            continue
        if qa[e] - qb[e] > rules.max_spread_ticks:
            audit["entry_spread_cancel"] += 1
            occupied_until = int(qt[e])
            continue
        sign = int(row.direction)
        if sign not in (-1, 1):
            raise ValueError("交易方向必须为正负一。")
        depth = av[e] if sign == 1 else bv[e]
        if not np.isfinite(depth) or depth < 1:
            audit["depth_cancel"] += 1
            occupied_until = int(qt[e])
            continue
        entry_ticks = qa[e] + rules.slip_ticks if sign == 1 else qb[e] - rules.slip_ticks
        deadline = t + int(rules.horizon_seconds * 1e9)
        intended_exit = deadline + delay
        stop = np.searchsorted(qt, deadline, side="right")
        marks = qb[e:stop] - rules.slip_ticks if sign == 1 else qa[e:stop] + rules.slip_ticks
        gross_ticks = sign * (marks - entry_ticks)
        floating = gross_ticks * tick_value - 2 * rules.fee_per_side
        day_stop = daily_pnl.get(day, 0.) + floating <= -rules.daily_loss_cny
        loss_stop = gross_ticks <= -rules.stop_loss_ticks
        take_profit = gross_ticks >= rules.take_profit_ticks
        hits = np.flatnonzero(day_stop | loss_stop | take_profit)
        trigger, reason = deadline, "到期退出"
        if len(hits):
            first = int(hits[0])
            trigger = int(qt[e + first])
            reason = "日内止损" if day_stop[first] else ("价格止损" if loss_stop[first] else "价格止盈")
            if day_stop[first]:
                stopped_days.add(day)
        requested_exit = trigger + delay
        x = int(np.searchsorted(qt, requested_exit, side="right" if delay == 0 else "left"))
        if x >= len(qt):
            # 已开仓却缺退出不能当作零收益交易删除，也不能在下一时段继续开仓。
            audit["unresolved_positions"] += 1
            audit["open_positions"].append({"trade_date": day, "session_id": row.session_id,
                                          "entry_ns": int(qt[e]), "entry_price": entry_ticks * TICK,
                                          "direction": sign, "requested_exit_ns": requested_exit})
            break
        exit_ticks = qb[x] - rules.slip_ticks if sign == 1 else qa[x] + rules.slip_ticks
        gross = sign * (exit_ticks - entry_ticks) * tick_value
        fee = 2 * rules.fee_per_side
        mark = qb[e:x+1] - rules.slip_ticks if sign == 1 else qa[e:x+1] + rules.slip_ticks
        path = np.r_[0., sign * (mark - entry_ticks) * tick_value - fee]
        # 平仓指令已发出后仍可能触发日内止损，随后恢复也不能解除当天停手。
        if (daily_pnl.get(day, 0.) + path[1:] <= -rules.daily_loss_cny).any():
            stopped_days.add(day)
        late = qt[x] - requested_exit > int(2e9)
        audit["late_exits"] += int(late)
        spread_entry, spread_exit = qa[e] - qb[e], qa[x] - qb[x]
        move = sign * ((qa[x] + qb[x]) - (qa[e] + qb[e])) / 2
        records.append({"trade_date": day, "session_id": row.session_id, "decision_ns": t,
                        "entry_ns": int(qt[e]), "exit_ns": int(qt[x]), "direction": sign,
                        "entry_price": entry_ticks * TICK, "exit_price": exit_ticks * TICK,
                        "gross_cny": gross, "fee_cny": fee, "net_cny": gross - fee,
                        "holding_seconds": (qt[x] - qt[e]) / 1e9,
                        "exit_delay_seconds": (qt[x] - requested_exit) / 1e9, "late_exit": bool(late),
                        "path_min": path.min(), "path_max": path.max(),
                        "path_drawdown": (np.maximum.accumulate(path) - path).max(),
                        "horizon_seconds": rules.horizon_seconds, "intended_exit_ns": intended_exit,
                        "exit_trigger_ns": trigger, "exit_reason": reason,
                        "entry_spread_ticks": spread_entry, "exit_spread_ticks": spread_exit,
                        "directional_mid_move_ticks": move,
                        "spread_cost_ticks": (spread_entry + spread_exit) / 2,
                        "slippage_cost_ticks": 2 * rules.slip_ticks})
        daily_pnl[day] = daily_pnl.get(day, 0.) + gross - fee
        daily_count[day] = daily_count.get(day, 0) + 1
        occupied_until = int(qt[x]) + int(rules.cooldown_seconds * 1e9)
    return pd.DataFrame(records, columns=TRADE_COLUMNS), audit


def gate(check17, check18, stress17, stress18, minimum_trades=20):
    """历史两日及每边额外一跳压力场景均盈利才放行，不查看后三日结果。"""
    return bool(all(r["unresolved_positions"] == 0 and r["trades"] >= minimum_trades and r["net_cny"] > 0
                    for r in (check17, check18, stress17, stress18)))
