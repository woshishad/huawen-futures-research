"""带延迟、订单超时、延迟退出和持仓盯市的单手回测。"""

import numpy as np
import pandas as pd
from sc_data_research import TICK, MULTIPLIER, FEE

TRADE_COLUMNS = ["trade_date", "session_id", "decision_ns", "entry_ns", "exit_ns", "direction",
                 "entry_price", "exit_price", "gross_cny", "fee_cny", "net_cny", "holding_seconds",
                 "exit_delay_seconds", "late_exit", "path_min", "path_max", "path_drawdown"]


def simulate(decisions, books, threshold, latency=.1, slip_ticks=0, fee=FEE, enabled=True):
    """输入只含因果决策信息的信号流，在独立完整报价流上执行订单。

    下单延迟默认100毫秒；在延迟后第一条有效报价撮合，等待超过2秒取消。
    退出指令在信号后8秒发出，再计入相同延迟。已有仓位等待真实后续报价，
    即使超过标签容差也不得删除交易；没有任何退出报价时记为未平仓。
    enabled=False 时真正返回空交易，落实不交易门控。
    """
    if slip_ticks < 0 or int(slip_ticks) != slip_ticks:
        raise ValueError("滑点成交价必须按非负整数个最小跳动设置。")
    audit = {"signals": 0, "entry_timeout": 0, "entry_spread_cancel": 0,
             "late_exits": 0, "unresolved_positions": 0}
    records = []
    if not enabled:
        return pd.DataFrame(columns=TRADE_COLUMNS), audit
    delay_ns = int(latency * 1e9)
    for sid, g in decisions.groupby("session_id", sort=False):
        q = books[sid]
        qt = q.ts_ns.to_numpy()
        qb = np.rint(q.bid_price1.to_numpy()/TICK).astype(int)
        qa = np.rint(q.ask_price1.to_numpy()/TICK).astype(int)
        g = g.sort_values("ts_ns")
        times = g.ts_ns.to_numpy()
        close = g.close_ns.to_numpy()
        long, short = g.long_score.to_numpy(), g.short_score.to_numpy()
        dirs = np.where(long >= short, 1, -1)
        strength = np.maximum(long, short)
        candidates = np.flatnonzero((strength >= threshold) & (g.spread.to_numpy() <= 3) &
                                   (close-times > 20e9))
        occupied_until = -1
        for i in candidates:
            t = int(times[i])
            if t <= occupied_until:
                continue
            audit["signals"] += 1
            e = int(np.searchsorted(qt, t+delay_ns, side="right" if latency == 0 else "left"))
            if e == len(q) or qt[e] > t+delay_ns+2e9:
                audit["entry_timeout"] += 1
                occupied_until = t+delay_ns+int(2e9)
                continue
            # 开仓还要检查实际到达报价的一档价差；这是当时可见的取消条件。
            if qa[e]-qb[e] > 3:
                audit["entry_spread_cancel"] += 1
                occupied_until = int(qt[e])
                continue
            x = int(np.searchsorted(qt, t+int(8e9)+delay_ns))
            if x >= len(q):
                audit["unresolved_positions"] += 1
                occupied_until = np.iinfo(np.int64).max
                continue
            direction = int(dirs[i])
            entry_ticks = qa[e]+slip_ticks if direction == 1 else qb[e]-slip_ticks
            exit_ticks = qb[x]-slip_ticks if direction == 1 else qa[x]+slip_ticks
            gross = direction*(exit_ticks-entry_ticks)*TICK*MULTIPLIER
            net = gross-2*fee
            # 用平仓侧一档逐快照盯市，预扣往返费用；回撤覆盖未实现损失。
            mark = qb[e:x+1]-slip_ticks if direction == 1 else qa[e:x+1]+slip_ticks
            path = np.r_[0, direction*(mark-entry_ticks)*TICK*MULTIPLIER-2*fee]
            late = qt[x]-(t+int(8e9)+delay_ns) > 2e9
            audit["late_exits"] += int(late)
            records.append({"trade_date": g.trade_date.iloc[i], "session_id": sid, "decision_ns": t,
                            "entry_ns": int(qt[e]), "exit_ns": int(qt[x]), "direction": direction,
                            "entry_price": entry_ticks*TICK, "exit_price": exit_ticks*TICK,
                            "gross_cny": gross, "fee_cny": 2*fee, "net_cny": net,
                            "holding_seconds": (qt[x]-qt[e])/1e9,
                            "exit_delay_seconds": (qt[x]-t-int(8e9)-delay_ns)/1e9,
                            "late_exit": bool(late), "path_min": path.min(), "path_max": path.max(),
                            "path_drawdown": (np.maximum.accumulate(path)-path).max()})
            occupied_until = int(qt[x])
    result = pd.DataFrame(records, columns=TRADE_COLUMNS)
    return result.sort_values("decision_ns").reset_index(drop=True), audit


def summarize(trades, audit=None):
    """同时返回已实现回撤与逐快照盯市回撤；不虚构样本很短的年化夏普。"""
    n = len(trades)
    pnl = trades.net_cny.to_numpy(float)
    equity = np.r_[0, pnl.cumsum()]
    base, peak, mtm_dd = 0.0, 0.0, 0.0
    for row in trades.itertuples():
        mtm_dd = max(mtm_dd, peak-(base+row.path_min), row.path_drawdown)
        peak = max(peak, base+row.path_max)
        base += row.net_cny
    loss = -pnl[pnl < 0].sum()
    return {"trades": n, "net_cny": float(pnl.sum()), "gross_cny": float(trades.gross_cny.sum()),
            "fee_cny": float(trades.fee_cny.sum()), "avg_ticks": float(pnl.mean()/100) if n else 0.0,
            "win_rate": float((pnl>0).mean()) if n else 0.0,
            "profit_factor": float(pnl[pnl>0].sum()/loss) if loss else None,
            "realized_drawdown": float((np.maximum.accumulate(equity)-equity).max()),
            "mtm_drawdown": float(mtm_dd), **(audit or {})}


def select_threshold(decisions, books, thresholds, minimum_trades=30):
    """验证日上选择诊断候选并计算实际不交易门控；不使用留出日收益。"""
    rows = []
    for threshold in thresholds:
        trades, audit = simulate(decisions, books, threshold)
        rows.append({"threshold": float(threshold), **summarize(trades, audit)})
    table = pd.DataFrame(rows)
    enough = table[(table.trades >= minimum_trades) & (table.unresolved_positions == 0)]
    if enough.empty:
        # 没有达到样本量门槛的候选也保留诊断阈值，但绝不打开交易门控。
        choice = table.sort_values(["net_cny", "threshold"], ascending=[False, False]).iloc[0]
        return float(choice.threshold), False, table
    choice = enough.sort_values(["net_cny", "mtm_drawdown"], ascending=[False, True]).iloc[0]
    return float(choice.threshold), bool(choice.net_cny > 0), table
