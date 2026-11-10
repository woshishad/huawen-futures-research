"""固定到期和因果止盈止损撮合，标签与回测共用且独立测试关键边界。"""

from common11 import *

POLICIES = {"fixed8": dict(take=None, stop=None), "take2_stop10": dict(take=2., stop=10.),
            "take4_stop12": dict(take=4., stop=12.)}


def outcomes(data, books, policy, ex=EX):
    """到期为决策后8秒；触发后延迟成交，不使用未来窗口极值。"""
    rows = []
    delay = int(ex.latency*1e9)
    for sid, g in data.groupby("session_id", sort=False):
        qt, bid, ask, bv, av = book_arrays(books[sid])
        for r in g[META].itertuples(index=False):
            t = int(r.ts_ns)
            e = int(np.searchsorted(qt, t+delay, side="left" if delay else "right"))
            known = r.spread <= ex.max_spread+1e-6 and r.close_ns-t > int(20e9)
            timely = e < len(qt) and qt[e] <= t+delay+int(ex.entry_timeout*1e9)
            fill = timely and known and ask[e]-bid[e] <= ex.max_spread and min(bv[e], av[e]) >= 1
            state = "filled" if fill else "timeout" if not timely else "cancelled"
            fee = sum(FEES.round_trip(r.trade_date, r.trade_date))/TICK_VALUE
            record = dict(ts_ns=t, filled=fill, entry_state=state, entry_ns=int(qt[e]) if fill else None,
                          occupied_ns=int(qt[e]) if timely else t+delay+int(ex.entry_timeout*1e9))
            for sign, name in ((1, "long"), (-1, "short")):
                net, x, trigger, reason = 0., -1, t+int(8e9), "到期"
                opening = (ask[e]+ex.slip_ticks if sign==1 else bid[e]-ex.slip_ticks) if fill else None
                minimum, maximum, drawdown = 0., 0., 0.
                if fill:
                    if policy["take"] is not None:
                        # 当前报价可观察即可触发，随后一定再加延迟，不能在旧报价平仓。
                        for k in range(e, len(qt)):
                            if qt[k] >= trigger:
                                break
                            mark = (bid[k]-ex.slip_ticks if sign==1 else ask[k]+ex.slip_ticks)
                            floating = sign*(mark-opening)-fee
                            if floating >= policy["take"] or floating <= -policy["stop"]:
                                trigger = int(qt[k]); reason = "止盈" if floating >= policy["take"] else "止损"
                                break
                    x = int(np.searchsorted(qt, trigger+delay, side="left" if delay else "right"))
                    if x >= len(qt):
                        x, net = -1, np.nan
                    else:
                        closing = bid[x]-ex.slip_ticks if sign==1 else ask[x]+ex.slip_ticks
                        net = sign*(closing-opening)-fee
                        marks = bid[e:x+1]-ex.slip_ticks if sign==1 else ask[e:x+1]+ex.slip_ticks
                        path = np.r_[0., sign*(marks-opening)-fee]
                        minimum, maximum = float(path.min()), float(path.max())
                        drawdown = float((np.maximum.accumulate(path)-path).max())
                record.update({f"net_{name}": net, f"exit_{name}": int(qt[x]) if x>=0 else None,
                               f"trigger_{name}": trigger if fill else None, f"reason_{name}": reason if fill else state,
                               f"open_{name}": opening*TICK if fill else np.nan,
                               f"close_{name}": ((bid[x]-ex.slip_ticks if sign==1 else ask[x]+ex.slip_ticks)*TICK) if x>=0 else np.nan,
                               f"min_{name}": minimum*TICK_VALUE, f"max_{name}": maximum*TICK_VALUE,
                               f"drawdown_{name}": drawdown*TICK_VALUE})
            rows.append(record)
    result = pd.DataFrame(rows).set_index("ts_ns").loc[data.ts_ns].reset_index()
    # 构造DataFrame前时间值必须保持整数，None会使pandas自动转float，所以从原字典重建。
    by_time = {r["ts_ns"]: r for r in rows}
    for column in ["entry_ns", "occupied_ns"] + [f"{p}_{s}" for p in ("exit", "trigger") for s in SIDES]:
        result[column] = pd.array([by_time[int(t)][column] for t in result.ts_ns], dtype="Int64")
    return result


def simulate(scores, labels, threshold=0., ex=EX):
    """遍历每个预测点，执行占仓、冷却、日亏停开和每日笔数约束。"""
    labels = labels.set_index("ts_ns")
    rows, occupied, pnl, counts, stopped = [], -1, {}, {}, set()
    audit = dict(signals=0, entry_timeout=0, entry_spread_cancel=0, late_exits=0, unresolved_positions=0, daily_blocks=0)
    for r in scores.sort_values("ts_ns").itertuples(index=False):
        t, day = int(r.ts_ns), r.trade_date
        if max(r.pred_long, r.pred_short) <= threshold or t <= occupied or r.spread > ex.max_spread+1e-6 or r.close_ns-t <= int(20e9):
            continue
        if day in stopped or pnl.get(day, 0) <= -ex.daily_loss or counts.get(day, 0) >= ex.daily_limit:
            audit["daily_blocks"] += 1; continue
        audit["signals"] += 1
        lab = labels.loc[t]
        if not lab.filled:
            audit["entry_timeout" if lab.entry_state=="timeout" else "entry_spread_cancel"] += 1
            occupied = int(lab.occupied_ns); continue
        name = "long" if r.pred_long >= r.pred_short else "short"
        exit_ns = lab[f"exit_{name}"]
        if pd.isna(exit_ns):
            audit["unresolved_positions"] += 1; break
        net = float(lab[f"net_{name}"]*TICK_VALUE)
        if pnl.get(day, 0)+lab[f"min_{name}"] <= -ex.daily_loss:
            stopped.add(day)
        open_fee, close_fee = FEES.round_trip(day, day)
        late = int(exit_ns)-int(lab[f"trigger_{name}"])-int(ex.latency*1e9) > int(2e9)
        audit["late_exits"] += int(late)
        rows.append(dict(trade_date=day, session_id=r.session_id, decision_ns=t, entry_ns=int(lab.entry_ns), exit_ns=int(exit_ns),
                         direction=1 if name=="long" else -1, entry_price=lab[f"open_{name}"], exit_price=lab[f"close_{name}"],
                         gross_cny=net+open_fee+close_fee, open_fee_cny=open_fee, close_fee_cny=close_fee, fee_cny=open_fee+close_fee,
                         net_cny=net, holding_seconds=(int(exit_ns)-int(lab.entry_ns))/1e9,
                         path_min=lab[f"min_{name}"], path_max=lab[f"max_{name}"], path_drawdown=lab[f"drawdown_{name}"],
                         late_exit=late, exit_reason=lab[f"reason_{name}"], horizon=8,
                         predicted_net_ticks=max(r.pred_long,r.pred_short), account_fee_confirmed=FEES.account_confirmed))
        pnl[day] = pnl.get(day,0)+net; counts[day] = counts.get(day,0)+1
        occupied = int(exit_ns)+int(ex.cooldown*1e9)
    columns = ["trade_date", "session_id", "decision_ns", "entry_ns", "exit_ns", "direction", "entry_price", "exit_price", "gross_cny", "open_fee_cny", "close_fee_cny", "fee_cny", "net_cny", "holding_seconds", "path_min", "path_max", "path_drawdown", "late_exit", "exit_reason", "horizon", "predicted_net_ticks", "account_fee_confirmed"]
    return pd.DataFrame(rows, columns=columns), audit
