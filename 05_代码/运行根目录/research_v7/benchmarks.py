"""统一窗口的持有一手与空仓基准：预先约定平仓时间，按买卖价和开平性质收费。"""

import numpy as np
import pandas as pd

from common import Execution, TICK, TICK_VALUE, book_arrays


def holding(data, books, fees, days, execution=Execution()):
    """从首个模型决策起持有一手多头，到末日14:59:59发出平仓指令。"""
    start = int(data[data.trade_date.isin(days)].ts_ns.min())
    close = int(pd.Timestamp(days[-1] + " 15:00:00", tz="Asia/Shanghai").value)
    terminal_signal = close - int(1e9)
    parts = []
    for sid, q in books.items():
        day = sid.split("_")[0]
        if day in days:
            part = q.copy()
            part["trade_date"] = day
            parts.append(part)
    quotes = pd.concat(parts, ignore_index=True).sort_values("ts_ns").reset_index(drop=True)
    qt, bid, ask, bv, av = book_arrays(quotes)
    delay = int(execution.latency * 1e9)
    side = "left" if delay else "right"
    e = int(np.searchsorted(qt, start + delay, side=side))
    x = int(np.searchsorted(qt, terminal_signal + delay, side=side))
    if e >= len(qt) or x >= len(qt) or e >= x or qt[x] > close:
        raise ValueError("基准缺少预定边界的有效报价，不能用最后一条报价事后替代。")
    if qt[e] > start + delay + int(execution.entry_timeout * 1e9) or min(bv[e], av[e], bv[x], av[x]) < 1:
        raise ValueError("基准边界缺少及时的一手深度。")
    entry, exit_price = ask[e] + execution.slip_ticks, bid[x] - execution.slip_ticks
    entry_day, exit_day = quotes.trade_date.iloc[e], quotes.trade_date.iloc[x]
    open_fee, close_fee = fees.round_trip(entry_day, exit_day)
    gross = (exit_price - entry) * TICK_VALUE
    # 盯市按当时可平仓费用计价，跨交易日后使用平昨费，不伪造每日重新开平。
    daily_fee = {d: sum(fees.round_trip(entry_day, d)) for d in quotes.trade_date.iloc[e:x + 1].unique()}
    cost = quotes.trade_date.iloc[e:x + 1].map(daily_fee).to_numpy()
    path = np.r_[0., (bid[e:x + 1] - execution.slip_ticks - entry) * TICK_VALUE - cost]
    drawdown = float((np.maximum.accumulate(path) - path).max())
    return {"net_cny": float(gross - open_fee - close_fee), "gross_cny": float(gross), "fee_cny": open_fee + close_fee,
            "trades": 1, "mtm_drawdown": drawdown, "entry_ns": int(qt[e]), "exit_ns": int(qt[x]),
            "entry_price": entry * TICK, "exit_price": exit_price * TICK,
            "open_fee_cny": open_fee, "close_fee_cny": close_fee, "lots": 1,
            "start_signal_ns": start, "exit_signal_ns": terminal_signal, "unresolved_positions": 0}


def relative(stat, benchmark):
    """亏损策略也可跑赢持有；与现金比较单列，空仓不冒充主动预测贡献。"""
    excess = float(stat["net_cny"] - benchmark["net_cny"])
    return {"excess_hold_cny": excess, "excess_cash_cny": float(stat["net_cny"]),
            "beats_hold": excess > 1e-8, "not_worse_cash": stat["net_cny"] >= -1e-8,
            "lower_drawdown_than_hold": stat["mtm_drawdown"] <= benchmark["mtm_drawdown"] + 1e-8,
            "active_trades": stat["trades"] > 0, "trades_at_least_20": stat["trades"] >= 20,
            "utility": float(stat["net_cny"] - .25 * stat["mtm_drawdown"])}
