"""第五版多周期撮合：预测5/8/10秒时，退出指令也按相应周期产生。"""

import numpy as np
import pandas as pd
from sc_data_research import TICK, MULTIPLIER, FEE
from sc_backtest_v2 import TRADE_COLUMNS, summarize

COLUMNS = TRADE_COLUMNS+["horizon_seconds", "intended_exit_ns"]


def simulate_horizon(decisions, books, threshold, horizon, latency=.1, slip_ticks=0,
                     fee=FEE, enabled=True):
    """沿用第二版执行规则，仅让退出期限与预测周期同步，不读标签列。"""
    if horizon not in (5, 8, 10):
        raise ValueError("预测与持仓信号周期仅支持5/8/10秒。")
    if not np.isfinite(latency) or latency<0 or not np.isfinite(fee) or fee<0:
        raise ValueError("延迟与手续费必须为有限非负值。")
    if slip_ticks<0 or int(slip_ticks)!=slip_ticks:
        raise ValueError("滑点只能为非负整数跳。")
    audit = {"signals": 0, "entry_timeout": 0, "entry_spread_cancel": 0,
             "late_exits": 0, "unresolved_positions": 0}
    if not enabled:
        return pd.DataFrame(columns=COLUMNS), audit
    delay, horizon_ns = int(latency*1e9), int(horizon*1e9)
    records = []
    for sid, g in decisions.groupby("session_id", sort=False):
        q = books[sid]
        qt = q.ts_ns.to_numpy()
        qb = np.rint(q.bid_price1.to_numpy()/TICK).astype(int)
        qa = np.rint(q.ask_price1.to_numpy()/TICK).astype(int)
        g = g.sort_values("ts_ns")
        times, close = g.ts_ns.to_numpy(), g.close_ns.to_numpy()
        long, short = g.long_score.to_numpy(), g.short_score.to_numpy()
        direction = np.where(long>=short, 1, -1)
        strength = np.maximum(long, short)
        candidates = np.flatnonzero((strength>=threshold)&(g.spread.to_numpy()<=3)&(close-times>20e9))
        occupied = -1
        for i in candidates:
            t = int(times[i])
            if t<=occupied:
                continue
            audit["signals"] += 1
            e = int(np.searchsorted(qt, t+delay, side="right" if latency==0 else "left"))
            if e==len(q) or qt[e]>t+delay+int(2e9):
                audit["entry_timeout"] += 1
                occupied = t+delay+int(2e9)
                continue
            if qa[e]-qb[e]>3:
                audit["entry_spread_cancel"] += 1
                occupied = int(qt[e])
                continue
            intended_exit = t+horizon_ns+delay
            x = int(np.searchsorted(qt, intended_exit))
            if x>=len(q):
                audit["unresolved_positions"] += 1
                occupied = np.iinfo(np.int64).max
                continue
            sign = int(direction[i])
            entry_ticks = qa[e]+slip_ticks if sign==1 else qb[e]-slip_ticks
            exit_ticks = qb[x]-slip_ticks if sign==1 else qa[x]+slip_ticks
            gross = sign*(exit_ticks-entry_ticks)*TICK*MULTIPLIER
            mark = qb[e:x+1]-slip_ticks if sign==1 else qa[e:x+1]+slip_ticks
            path = np.r_[0., sign*(mark-entry_ticks)*TICK*MULTIPLIER-2*fee]
            late = qt[x]-intended_exit>int(2e9)
            audit["late_exits"] += int(late)
            records.append({"trade_date": g.trade_date.iloc[i], "session_id": sid, "decision_ns": t,
                "entry_ns": int(qt[e]), "exit_ns": int(qt[x]), "direction": sign,
                "entry_price": entry_ticks*TICK, "exit_price": exit_ticks*TICK,
                "gross_cny": gross, "fee_cny": 2*fee, "net_cny": gross-2*fee,
                "holding_seconds": (qt[x]-qt[e])/1e9, "exit_delay_seconds": (qt[x]-intended_exit)/1e9,
                "late_exit": bool(late), "path_min": path.min(), "path_max": path.max(),
                "path_drawdown": (np.maximum.accumulate(path)-path).max(),
                "horizon_seconds": horizon, "intended_exit_ns": intended_exit})
            occupied = int(qt[x])
    return pd.DataFrame(records, columns=COLUMNS).sort_values("decision_ns").reset_index(drop=True), audit


def select_threshold(scores, books, thresholds, horizon):
    """校准交易阈值，未达到盈利及至少30笔要求时拒绝放行。"""
    rows = []
    for threshold in thresholds:
        trades, audit = simulate_horizon(scores, books, threshold, horizon)
        rows.append({"threshold": threshold, **summarize(trades, audit)})
    table = pd.DataFrame(rows)
    eligible = table[(table.trades>=30)&(table.unresolved_positions==0)]
    choices = eligible if len(eligible) else table
    choice = choices.sort_values(["net_cny", "mtm_drawdown", "threshold"], ascending=[False, True, False]).iloc[0]
    return float(choice.threshold), bool(len(eligible) and choice.net_cny>0), table
