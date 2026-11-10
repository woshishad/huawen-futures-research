"""Independent scalar quote replay and protection of short-horizon models."""

from common20 import *
from run20 import freeze
from dataclasses import replace


def independent_one(row, quotes, side, policy, ex=EX, extra_fee=0.):
    times = quotes.ts_ns.to_numpy(np.int64)
    bid = np.rint(quotes.bid_price1.to_numpy()/TICK).astype(np.int64)
    ask = np.rint(quotes.ask_price1.to_numpy()/TICK).astype(np.int64)
    t, delay = int(row.ts_ns), int(ex.latency*1e9)
    after = np.flatnonzero(times >= t+delay) if delay else np.flatnonzero(times > t)
    timely = len(after) and times[after[0]] <= t+delay+int(ex.entry_timeout*1e9)
    occupied = int(times[after[0]]) if timely else t+delay+int(ex.entry_timeout*1e9)
    q = dict(filled=False, occupied_ns=occupied, entry_state="cancelled" if timely else "timeout")
    if not timely or row.spread > ex.max_spread+1e-6 or row.close_ns-t <= 20_000_000_000:
        return q
    e = int(after[0])
    if ask[e]-bid[e] > ex.max_spread or min(quotes.bid_volume1.iloc[e], quotes.ask_volume1.iloc[e]) < 1:
        return q
    sign = 1 if side == "long" else -1
    opening = int(ask[e]+ex.slip_ticks if sign == 1 else bid[e]-ex.slip_ticks)
    fee = sum(FEES.round_trip(row.trade_date, row.trade_date))+extra_fee
    nominal = t+int(policy["horizon"]*1e9)
    trigger = min(nominal, int(row.close_ns)-2_000_000_000)
    clipped = trigger < nominal
    reason = "时段结束" if clipped else "到期"
    peak = None
    for k in range(e, len(times)):
        if times[k] >= trigger:
            break
        mark = int(bid[k]-ex.slip_ticks if sign == 1 else ask[k]+ex.slip_ticks)
        gross = sign*(mark-opening)
        peak = gross if peak is None else max(peak, gross)
        net = gross-fee/TICK_VALUE
        stop = net <= -policy["stop"]
        take = policy["take"] is not None and net >= policy["take"]
        trailing = policy["arm"] is not None and peak-fee/TICK_VALUE >= policy["arm"] and peak-gross >= policy["back"]
        if stop or take or trailing:
            trigger = int(times[k])
            reason = "止损" if stop else "止盈" if take else "移动止盈"
            break
    exits = np.flatnonzero(times >= trigger+delay) if delay else np.flatnonzero(times > trigger)
    q.update(filled=True, entry_state="filled", entry_ns=int(times[e]), trigger_ns=trigger, entry_price=opening*TICK,
             exit_ns=None, fee_cny=fee, reason=reason, session_clipped=bool(clipped))
    if not len(exits):
        return q
    x = int(exits[0])
    close = int(bid[x]-ex.slip_ticks if sign == 1 else ask[x]+ex.slip_ticks)
    path = [0.]
    for k in range(e, x+1):
        mark = int(bid[k]-ex.slip_ticks if sign == 1 else ask[k]+ex.slip_ticks)
        path.append(sign*(mark-opening)*TICK_VALUE-fee)
    peak_value, drawdown = 0., 0.
    for value in path:
        peak_value = max(peak_value, value)
        drawdown = max(drawdown, peak_value-value)
    q.update(exit_ns=int(times[x]), exit_price=close*TICK, net_cny=sign*(close-opening)*TICK_VALUE-fee,
             path_min=min(path), path_max=max(path), path_drawdown=drawdown,
             max_quote_gap=float(np.diff(times[e:x+1]).max()/1e9) if x > e else 0.)
    return q


def independent_replay(scores, books, policy, ex=EX, extra_fee=0.):
    occupied, pnl, counts, stopped, result = -1, {}, {}, set(), []
    audit = dict(signals=0, entry_timeout=0, entry_spread_cancel=0, late_exits=0, unresolved_positions=0, daily_blocks=0)
    for row in scores.sort_values("ts_ns").itertuples(index=False):
        t, day = int(row.ts_ns), row.trade_date
        if t <= occupied or max(row.pred_long, row.pred_short) <= 0 or row.spread > ex.max_spread+1e-6 or row.close_ns-t <= 20_000_000_000:
            continue
        if day in stopped or pnl.get(day, 0) <= -ex.daily_loss or counts.get(day, 0) >= ex.daily_limit:
            audit["daily_blocks"] += 1
            continue
        side = "long" if row.pred_long >= row.pred_short else "short"
        audit["signals"] += 1
        q = independent_one(row, books[row.session_id], side, policy, ex, extra_fee)
        if not q["filled"]:
            audit["entry_timeout" if q["entry_state"] == "timeout" else "entry_spread_cancel"] += 1
            occupied = q["occupied_ns"]
            continue
        if q["exit_ns"] is None:
            audit["unresolved_positions"] += 1
            break
        if pnl.get(day, 0)+q["path_min"] <= -ex.daily_loss:
            stopped.add(day)
        late = q["exit_ns"]-q["trigger_ns"]-int(ex.latency*1e9) > 2_000_000_000
        audit["late_exits"] += int(late)
        result.append(dict(trade_date=day, session_id=row.session_id, decision_ns=t, entry_ns=q["entry_ns"],
            exit_ns=q["exit_ns"], trigger_ns=q["trigger_ns"], direction=1 if side == "long" else -1,
            entry_price=q["entry_price"], exit_price=q["exit_price"], gross_cny=q["net_cny"]+q["fee_cny"],
            fee_cny=q["fee_cny"], net_cny=q["net_cny"], path_min=q["path_min"], path_max=q["path_max"],
            path_drawdown=q["path_drawdown"], late_exit=late, exit_reason=q["reason"], session_clipped=q["session_clipped"],
            max_quote_gap=q["max_quote_gap"], holding_seconds=(q["exit_ns"]-q["entry_ns"])/1e9))
        pnl[day] = pnl.get(day, 0)+q["net_cny"]
        counts[day] = counts.get(day, 0)+1
        occupied = q["exit_ns"]+int(ex.cooldown*1e9)
    return pd.DataFrame(result), audit


def main():
    plan = freeze()
    for name, h in read(OUT / "prepared.json")["files"].items():
        assert digest(OUT / name) == h, name
    frame = load_frame()
    candidate = pd.read_parquet(OUT / "候选时点.parquet")
    assert candidate.ts_ns.is_unique and candidate.ts_ns.is_monotonic_increasing
    rank_checks = 0
    for phase in (DATES[3], "final"):
        for entry, config in ENTRIES.items():
            source = predictions19(config["model"], phase, frame)
            scores = pd.read_parquet(OUT / "signals" / f"{entry}_{phase}.parquet")
            np.testing.assert_array_equal(source.ts_ns, scores.ts_ns)
            if config["gate"] == "positive":
                pd.testing.assert_frame_equal(source[META+["pred_long", "pred_short"]], scores)
            else:
                ref = reference_scores(config["model"], phase, frame)
                if config["model"] in ("cat", "gru"):
                    for side in SIDES:
                        ref[f"event_{side}"] = ref.p_fill*ref[f"p_{side}"]
                ref = ref[eligible(ref)].copy()
                ref["second"] = ref.ts_ns // 1_000_000_000
                ref = ref.drop_duplicates(["session_id", "second"])
                assert int(ref.ts_ns.max()) < int(scores.ts_ns.min())
                field = "pred" if config["model"] == "C_direct" else "event"
                for side in SIDES:
                    past = ref[f"{field}_{side}"].to_numpy()
                    for index in np.unique(np.linspace(0, len(scores)-1, 81).astype(int)):
                        value = source[f"{field}_{side}"].iloc[index]
                        expected = (np.count_nonzero(past < value)+.5*np.count_nonzero(past == value))/len(past)-.99
                        np.testing.assert_allclose(expected, scores[f"pred_{side}"].iloc[index], atol=1e-14)
                        rank_checks += 1
    original = pd.read_parquet(WORKSPACE / "04_实验结果/v18_规则模型融合/labels_take2.parquet").set_index("ts_ns").loc[candidate.ts_ns]
    current = pd.read_parquet(OUT / "outcomes/hold8.parquet").set_index("ts_ns").loc[candidate.ts_ns]
    for side in SIDES:
        np.testing.assert_array_equal(current[f"filled_{side}"], original.filled)
        for new, old in (("net_cny", "net"), ("entry_price", "open"), ("exit_price", "close"), ("path_min", "min"), ("path_max", "max"), ("path_drawdown", "drawdown")):
            if new in ("entry_price", "exit_price"):
                mask = original.filled.to_numpy()
            else:
                mask = np.ones(len(original), bool)
            np.testing.assert_allclose(current.loc[mask, f"{new}_{side}"], original.loc[mask, f"{old}_{side}"]*(TICK_VALUE if old == "net" else 1), atol=1e-7, equal_nan=True)
        for key in ("entry_ns", "exit_ns", "trigger_ns"):
            old = key if key == "entry_ns" else f"{key.removesuffix('_ns')}_{side}"
            np.testing.assert_array_equal(current[f"{key}_{side}"].fillna(-1), original[old].fillna(-1))
    books = joblib.load(ROOT / OLD["books_path"])
    strategy_checks, trades_checked = 0, 0
    for phase in (DATES[3], "final"):
        for entry in ENTRIES:
            scores = pd.read_parquet(OUT / "signals" / f"{entry}_{phase}.parquet")
            for policy, settings in POLICIES.items():
                actual, audit = independent_replay(scores, books, settings)
                stem = f"{entry}_{policy}_{phase}"
                expected = pd.read_csv(OUT / "trades" / f"{stem}.csv")
                assert len(actual) == len(expected), stem
                if len(actual):
                    pd.testing.assert_frame_equal(actual, expected[actual.columns], check_dtype=False, atol=1e-7, rtol=1e-12)
                    for column in ("entry_price", "exit_price"):
                        np.testing.assert_allclose(expected[column]/TICK, np.rint(expected[column]/TICK), atol=1e-8)
                    assert (expected.entry_ns >= expected.decision_ns+100_000_000).all()
                    assert (expected.exit_ns >= expected.trigger_ns+100_000_000).all()
                    assert (expected.decision_ns.iloc[1:].to_numpy() > expected.exit_ns.iloc[:-1].to_numpy()+2_000_000_000).all()
                assert audit == read(OUT / "trades" / f"{stem}.json")
                if policy == "hold8" and ENTRIES[entry]["gate"] == "positive":
                    prior = pd.read_csv(PREVIOUS / "trades" / f"{ENTRIES[entry]['model']}_{phase}.csv")
                    columns = ["decision_ns", "entry_ns", "exit_ns", "direction", "net_cny", "entry_price", "exit_price"]
                    pd.testing.assert_frame_equal(expected[columns], prior[columns], check_dtype=False, atol=1e-7)
                strategy_checks += 1
                trades_checked += len(actual)
        print("REPLAY", phase, strategy_checks, trades_checked, flush=True)
    point_checks = 0
    sample = candidate.iloc[np.unique(np.linspace(0, len(candidate)-1, min(151, len(candidate))).astype(int))]
    for policy, settings in POLICIES.items():
        labels = pd.read_parquet(OUT / "outcomes" / f"{policy}.parquet").set_index("ts_ns")
        for row in sample.itertuples(index=False):
            for side in SIDES:
                actual = independent_one(row, books[row.session_id], side, settings)
                saved = labels.loc[row.ts_ns]
                assert actual["filled"] == saved[f"filled_{side}"]
                if actual["filled"]:
                    assert actual["trigger_ns"] == saved[f"trigger_ns_{side}"]
                    if actual["exit_ns"] is None:
                        assert pd.isna(saved[f"exit_ns_{side}"])
                    else:
                        assert actual["exit_ns"] == saved[f"exit_ns_{side}"]
                        np.testing.assert_allclose(actual["net_cny"], saved[f"net_cny_{side}"], atol=1e-7)
                point_checks += 1
    for name, h in plan["protected"].items():
        assert digest(WORKSPACE / name) == h, name
    result = dict(passed=True, baseline_h8_side_points=2*len(candidate), historical_rank_checks=rank_checks,
                  additional_quote_side_checks=point_checks, strategy_replays=strategy_checks, trades_replayed=trades_checked,
                  protected_files=len(plan["protected"]), independent_unseen=False)
    dump(OUT / "audit.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
