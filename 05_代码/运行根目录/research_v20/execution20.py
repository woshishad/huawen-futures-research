"""Causal threshold exits with an independent holding deadline."""

from common20 import *


def resolve(row, arrays, side, policy, ex=EX, extra_fee=0.):
    qt, bid, ask, bv, av = arrays
    t, delay = int(row.ts_ns), int(ex.latency*1e9)
    e = int(np.searchsorted(qt, t+delay, side="left" if delay else "right"))
    expires = t+delay+int(ex.entry_timeout*1e9)
    timely = e < len(qt) and qt[e] <= expires
    known = row.spread <= ex.max_spread+1e-6 and row.close_ns-t > 20_000_000_000
    filled = timely and known and ask[e]-bid[e] <= ex.max_spread and min(bv[e], av[e]) >= 1
    result = dict(filled=bool(filled), entry_state="filled" if filled else "cancelled" if timely else "timeout",
                  occupied_ns=int(qt[e]) if timely else expires, entry_ns=None, exit_ns=None, trigger_ns=None,
                  net_cny=0., entry_price=None, exit_price=None, path_min=0., path_max=0., path_drawdown=0.,
                  reason="cancelled", fee_cny=0., session_clipped=False, max_quote_gap=0.)
    if not filled:
        return result
    sign = 1 if side == "long" else -1
    opening = ask[e]+ex.slip_ticks if sign == 1 else bid[e]-ex.slip_ticks
    fee = sum(FEES.round_trip(row.trade_date, row.trade_date))+extra_fee
    nominal = t+int(policy["horizon"]*1e9)
    deadline = min(nominal, int(row.close_ns)-2_000_000_000)
    trigger, reason = deadline, "时段结束" if deadline < nominal else "到期"
    end = int(np.searchsorted(qt, deadline, side="left"))
    marks = bid[e:end]-ex.slip_ticks if sign == 1 else ask[e:end]+ex.slip_ticks
    gross_ticks = sign*(marks-opening)
    floating = gross_ticks-fee/TICK_VALUE
    stops = floating <= -policy["stop"]
    takes = floating >= policy["take"] if policy["take"] is not None else np.zeros(len(floating), bool)
    trails = np.zeros(len(floating), bool)
    if policy["arm"] is not None and len(floating):
        past_peak = np.maximum.accumulate(gross_ticks)
        trails = (past_peak-fee/TICK_VALUE >= policy["arm"]) & (past_peak-gross_ticks >= policy["back"])
    hits = np.flatnonzero(stops | takes | trails)
    if len(hits):
        k = int(hits[0])
        trigger = int(qt[e+k])
        reason = "止损" if stops[k] else "止盈" if takes[k] else "移动止盈"
    x = int(np.searchsorted(qt, trigger+delay, side="left" if delay else "right"))
    result.update(entry_ns=int(qt[e]), entry_price=float(opening*TICK), trigger_ns=trigger,
                  fee_cny=fee, reason=reason, session_clipped=bool(deadline < nominal), net_cny=np.nan)
    if x >= len(qt):
        return result
    closing = bid[x]-ex.slip_ticks if sign == 1 else ask[x]+ex.slip_ticks
    path_marks = bid[e:x+1]-ex.slip_ticks if sign == 1 else ask[e:x+1]+ex.slip_ticks
    path = np.r_[0., sign*(path_marks-opening)*TICK_VALUE-fee]
    result.update(exit_ns=int(qt[x]), exit_price=float(closing*TICK), net_cny=float(path[-1]),
                  path_min=float(path.min()), path_max=float(path.max()),
                  path_drawdown=float((np.maximum.accumulate(path)-path).max()),
                  max_quote_gap=float(np.diff(qt[e:x+1]).max()/1e9) if x > e else 0.)
    return result


def outcomes(frame, books, policy):
    records = []
    for sid, group in frame.groupby("session_id", sort=False):
        arrays = book_arrays(books[sid])
        for row in group[META].itertuples(index=False):
            record = dict(ts_ns=int(row.ts_ns))
            for side in SIDES:
                values = resolve(row, arrays, side, policy)
                record.update({f"{key}_{side}": value for key, value in values.items()})
            records.append(record)
    result = pd.DataFrame(records)
    for side in SIDES:
        for key in ("occupied_ns", "entry_ns", "exit_ns", "trigger_ns"):
            name = f"{key}_{side}"
            result[name] = pd.array([r[name] for r in records], dtype="Int64")
    return result.sort_values("ts_ns").reset_index(drop=True)


TRADE_COLUMNS = ["trade_date", "session_id", "decision_ns", "entry_ns", "exit_ns", "trigger_ns", "direction",
                 "entry_price", "exit_price", "gross_cny", "fee_cny", "net_cny", "holding_seconds", "decision_to_exit_seconds",
                 "path_min", "path_max", "path_drawdown", "late_exit", "exit_reason", "horizon", "entry_score",
                 "session_clipped", "max_quote_gap", "account_fee_confirmed"]


def simulate(scores, policy, labels=None, books=None, ex=EX, extra_fee=0.):
    indexed = labels.set_index("ts_ns") if labels is not None else None
    cache, rows, pnl, counts, stopped, occupied = {}, [], {}, {}, set(), -1
    audit = dict(signals=0, entry_timeout=0, entry_spread_cancel=0, late_exits=0, unresolved_positions=0, daily_blocks=0)
    assert scores.ts_ns.is_unique and np.isfinite(scores[["pred_long", "pred_short"]].to_numpy()).all()
    for row in scores.sort_values("ts_ns").itertuples(index=False):
        t, day = int(row.ts_ns), row.trade_date
        if max(row.pred_long, row.pred_short) <= 0 or t <= occupied or row.spread > ex.max_spread+1e-6 or row.close_ns-t <= 20_000_000_000:
            continue
        if day in stopped or pnl.get(day, 0) <= -ex.daily_loss or counts.get(day, 0) >= ex.daily_limit:
            audit["daily_blocks"] += 1
            continue
        audit["signals"] += 1
        side = "long" if row.pred_long >= row.pred_short else "short"
        if indexed is not None:
            saved = indexed.loc[t]
            q = {key.removesuffix(f"_{side}"): saved[key] for key in indexed.columns if key.endswith(f"_{side}")}
        else:
            if row.session_id not in cache:
                cache[row.session_id] = book_arrays(books[row.session_id])
            q = resolve(row, cache[row.session_id], side, policy, ex, extra_fee)
        if not q["filled"]:
            audit["entry_timeout" if q["entry_state"] == "timeout" else "entry_spread_cancel"] += 1
            occupied = int(q["occupied_ns"])
            continue
        if pd.isna(q["exit_ns"]):
            audit["unresolved_positions"] += 1
            break
        if pnl.get(day, 0)+q["path_min"] <= -ex.daily_loss:
            stopped.add(day)
        late = int(q["exit_ns"])-int(q["trigger_ns"])-int(ex.latency*1e9) > 2_000_000_000
        audit["late_exits"] += int(late)
        rows.append(dict(trade_date=day, session_id=row.session_id, decision_ns=t, entry_ns=int(q["entry_ns"]),
            exit_ns=int(q["exit_ns"]), trigger_ns=int(q["trigger_ns"]), direction=1 if side == "long" else -1,
            entry_price=q["entry_price"], exit_price=q["exit_price"], gross_cny=q["net_cny"]+q["fee_cny"],
            fee_cny=q["fee_cny"], net_cny=q["net_cny"], holding_seconds=(int(q["exit_ns"])-int(q["entry_ns"]))/1e9,
            decision_to_exit_seconds=(int(q["exit_ns"])-t)/1e9, path_min=q["path_min"], path_max=q["path_max"],
            path_drawdown=q["path_drawdown"], late_exit=bool(late), exit_reason=q["reason"], horizon=policy["horizon"],
            entry_score=max(row.pred_long, row.pred_short), session_clipped=bool(q["session_clipped"]),
            max_quote_gap=q["max_quote_gap"], account_fee_confirmed=FEES.account_confirmed))
        pnl[day] = pnl.get(day, 0)+q["net_cny"]
        counts[day] = counts.get(day, 0)+1
        occupied = int(q["exit_ns"])+int(ex.cooldown*1e9)
    return pd.DataFrame(rows, columns=TRADE_COLUMNS), audit
