"""Independent quote replay, OOF lineage, feature alignment and paired metrics."""

from common18 import *
from prepare18 import freeze_plan
from model18 import infer
from run18 import predictions
from audit12 import average_precision, compare_trades
from dataclasses import replace


def replay_one(row, quotes, side, policy, ex=EX, extra_fee=0.):
    times = quotes.ts_ns.to_numpy(np.int64)
    bid = np.rint(quotes.bid_price1.to_numpy()/TICK)
    ask = np.rint(quotes.ask_price1.to_numpy()/TICK)
    t, delay = int(row.ts_ns), int(ex.latency*1e9)
    available = np.flatnonzero(times >= t+delay) if delay else np.flatnonzero(times > t)
    timely = len(available) > 0 and times[available[0]] <= t+delay+int(ex.entry_timeout*1e9)
    occupied = int(times[available[0]]) if timely else t+delay+int(ex.entry_timeout*1e9)
    result = dict(filled=False, occupied_ns=occupied, entry_state="cancelled" if timely else "timeout")
    if not timely or row.spread > ex.max_spread+1e-6 or row.close_ns-t <= 20_000_000_000:
        return result
    e = int(available[0])
    if ask[e]-bid[e] > ex.max_spread or min(quotes.bid_volume1.iloc[e], quotes.ask_volume1.iloc[e]) < 1:
        return result
    sign = 1 if side == "long" else -1
    opening = ask[e]+ex.slip_ticks if sign == 1 else bid[e]-ex.slip_ticks
    fee = sum(FEES.round_trip(row.trade_date, row.trade_date))+extra_fee
    trigger, reason = t+8_000_000_000, "到期"
    for k in np.flatnonzero((times >= times[e]) & (times < trigger)):
        mark = bid[k]-ex.slip_ticks if sign == 1 else ask[k]+ex.slip_ticks
        floating = sign*(mark-opening)-fee/TICK_VALUE
        if floating >= policy["take"] or floating <= -policy["stop"]:
            trigger = int(times[k])
            reason = "止盈" if floating >= policy["take"] else "止损"
            break
    exits = np.flatnonzero(times >= trigger+delay) if delay else np.flatnonzero(times > trigger)
    result.update(filled=True, entry_state="filled", entry_ns=int(times[e]), trigger_ns=trigger,
                  reason=reason, entry_price=opening*TICK, fee_cny=fee)
    if not len(exits):
        return dict(result, exit_ns=None)
    x = int(exits[0])
    close = bid[x]-ex.slip_ticks if sign == 1 else ask[x]+ex.slip_ticks
    marks = bid[e:x+1]-ex.slip_ticks if sign == 1 else ask[e:x+1]+ex.slip_ticks
    path = np.r_[0., sign*(marks-opening)*TICK_VALUE-fee]
    return dict(result, exit_ns=int(times[x]), exit_price=close*TICK, net_cny=sign*(close-opening)*TICK_VALUE-fee,
                path_min=float(path.min()), path_max=float(path.max()), path_drawdown=float((np.maximum.accumulate(path)-path).max()))


def replay(scores, books, policy, ex=EX, extra_fee=0.):
    occupied, pnl, counts, stopped, trades = -1, {}, {}, set(), []
    audit = dict(signals=0, entry_timeout=0, entry_spread_cancel=0, late_exits=0, unresolved_positions=0, daily_blocks=0)
    for r in scores.sort_values("ts_ns").itertuples(index=False):
        t, day = int(r.ts_ns), r.trade_date
        if t <= occupied or max(r.pred_long, r.pred_short) <= 0 or r.spread > ex.max_spread+1e-6 or r.close_ns-t <= 20_000_000_000:
            continue
        if day in stopped or pnl.get(day, 0) <= -ex.daily_loss or counts.get(day, 0) >= ex.daily_limit:
            audit["daily_blocks"] += 1
            continue
        audit["signals"] += 1
        side = "long" if r.pred_long >= r.pred_short else "short"
        q = replay_one(r, books[r.session_id], side, policy, ex, extra_fee)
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
        trades.append(dict(trade_date=day, decision_ns=t, entry_ns=q["entry_ns"], exit_ns=q["exit_ns"],
                           direction=1 if side == "long" else -1, entry_price=q["entry_price"], exit_price=q["exit_price"],
                           net_cny=q["net_cny"], fee_cny=q["fee_cny"], path_min=q["path_min"], path_max=q["path_max"],
                           path_drawdown=q["path_drawdown"], exit_reason=q["reason"], late_exit=late,
                           holding_seconds=(q["exit_ns"]-q["entry_ns"])/1e9))
        pnl[day] = pnl.get(day, 0)+q["net_cny"]
        counts[day] = counts.get(day, 0)+1
        occupied = q["exit_ns"]+int(ex.cooldown*1e9)
    return pd.DataFrame(trades), audit


def check_labels(frame, books):
    count = 0
    for policy in POLICIES:
        labels = labels_for(policy).set_index("ts_ns")
        points = set(labels[(labels.net_long > 0) | (labels.net_short > 0)].index)
        for _, g in frame.groupby("session_id", sort=False):
            points.update(g.ts_ns.iloc[np.unique(np.linspace(0, len(g)-1, 8).astype(int))])
        for row in frame[frame.ts_ns.isin(points)].itertuples(index=False):
            saved = labels.loc[row.ts_ns]
            for side in SIDES:
                q = replay_one(row, books[row.session_id], side, POLICIES[policy])
                assert q["filled"] == saved.filled and q["entry_state"] == saved.entry_state
                assert q["occupied_ns"] == saved.occupied_ns
                if q["filled"]:
                    assert q["entry_ns"] == saved.entry_ns
                    assert q["trigger_ns"] == saved[f"trigger_{side}"] and q["reason"] == saved[f"reason_{side}"]
                    if q["exit_ns"] is None:
                        assert pd.isna(saved[f"exit_{side}"])
                    else:
                        assert q["exit_ns"] == saved[f"exit_{side}"]
                        np.testing.assert_allclose(q["net_cny"], saved[f"net_{side}"]*TICK_VALUE, atol=1e-7)
                        for key, prefix in (("entry_price", "open"), ("exit_price", "close"), ("path_min", "min"), ("path_max", "max"), ("path_drawdown", "drawdown")):
                            np.testing.assert_allclose(q[key], saved[f"{prefix}_{side}"], atol=1e-7)
                        np.testing.assert_allclose(q["entry_price"]/TICK, round(q["entry_price"]/TICK), atol=1e-8)
                        np.testing.assert_allclose(q["exit_price"]/TICK, round(q["exit_price"]/TICK), atol=1e-8)
                count += 1
    return count


def check_inputs(frame):
    b, _, ready = context()
    count = 0
    for record in read(OUT / "状态阈值.json"):
        phase = record["phase"]
        cat = pd.read_parquet(BASE / "adjusted" / f"cat_s8_{phase}.parquet")
        rows = np.flatnonzero(b.data.trade_date.isin(record["dates"]).to_numpy() & ready & eligible(b.data).to_numpy())
        assert int(b.times[rows].max()) == record["last_ns"] < int(cat.ts_ns.min())
        for f in STATE_FACTORS:
            np.testing.assert_array_equal(np.quantile(b.values[rows, FEATURES.index(f)], [.1, .9]), record["thresholds"][f])
        part = frame.set_index("ts_ns").loc[cat.ts_ns].reset_index()
        ix = pd.Index(b.times).get_indexer(part.ts_ns)
        for f in FACTOR_NAMES:
            np.testing.assert_array_equal(part[f], b.values[ix, FEATURES.index(f)])
        for side in SIDES:
            masks = [part[f].le(record["thresholds"][f][0]) if side == "long" else part[f].ge(record["thresholds"][f][1]) for f in STATE_FACTORS]
            state = pd.concat(masks, axis=1).any(axis=1)
            trigger = (part.momentum_1s.ge(0) & part.ofi1_1s.ge(0)) if side == "long" else (part.momentum_1s.le(0) & part.ofi1_1s.le(0))
            np.testing.assert_array_equal(part[f"gate_{side}"].astype(bool), state & trigger)
        for short, base in (("cat", "cat_s8"), ("gru", "gru_60s")):
            scores = pd.read_parquet(BASE / "adjusted" / f"{base}_{phase}.parquet")
            checkpoint = read(BASE / "checkpoints" / f"{base}_{phase}.json")
            assert max(checkpoint["last_exit_ns"], checkpoint["last_decision_ns"]) < int(scores.ts_ns.min())
            np.testing.assert_array_equal(scores.ts_ns, part.ts_ns)
            for field in BASE_FIELDS:
                np.testing.assert_array_equal(scores[field], part[f"{short}_{field}"])
            count += 1
    return count


def main():
    plan = freeze_plan()
    frame = load_frame()
    bases = check_inputs(frame)
    print("INPUTS", bases, flush=True)
    books = joblib.load(ROOT / OLD["books_path"])
    quote_checks = check_labels(frame, books)
    print("QUOTES", quote_checks, flush=True)
    bundles, rows_checked, metric_checks, strategies, ntrades = 0, 0, 0, 0, 0
    for checkpoint_path in sorted((OUT / "checkpoints").glob("*.json")):
        record = read(checkpoint_path)
        assert record["plan_hash"] == digest(OUT / "plan.json")
        for p, expected in record["files"].items():
            assert digest(OUT / p) == expected
        bundle = joblib.load(OUT / "models" / f"{record['id']}.joblib")
        labels = labels_for(bundle["policy"])
        rows = bundle["training_rows"]
        allowed = DATES[2:3] if bundle["phase"] == DATES[3] else DATES[2:4]
        assert frame.trade_date.iloc[rows].isin(allowed).all()
        assert eligible(frame.iloc[rows]).all()
        assert (frame.ts_ns.iloc[rows]+10_000_000_000 < bundle["next_ns"]).all()
        assert (labels.iloc[rows][["exit_long", "exit_short"]].max(axis=1).fillna(0) < bundle["next_ns"]).all()
        saved = pd.read_parquet(OUT / "predictions" / f"{record['id']}.parquet")
        sample = saved.iloc[np.unique(np.linspace(0, len(saved)-1, 121).astype(int))]
        original = frame.set_index("ts_ns").loc[sample.ts_ns].reset_index()
        pd.testing.assert_frame_equal(infer(bundle, original), sample.reset_index(drop=True), atol=1e-10, rtol=1e-10)
        rows_checked += len(sample)
        bundles += 1
    for phase in (DATES[3], "final"):
        metrics = pd.read_csv(OUT / f"预测指标_{phase}.csv")
        for policy in POLICIES:
            labels = labels_for(policy)
            for name in plan["comparisons"]:
                scores = predictions(name, policy, phase, frame)
                actual, audit = replay(scores, books, POLICIES[policy])
                stem = f"{name}_{policy}_{phase}"
                compare_trades(actual, pd.read_csv(OUT / "trades" / f"{stem}.csv"))
                assert audit == read(OUT / "trades" / f"{stem}.json")
                strategies += 1
                ntrades += len(actual)
                truth = labels.set_index("ts_ns").loc[scores.ts_ns].reset_index(drop=True)
                valid = eligible(scores).to_numpy() & np.isfinite(truth[["net_long", "net_short"]]).all(axis=1).to_numpy()
                y = truth.loc[valid, ["net_long", "net_short"]].to_numpy()
                net = scores.loc[valid, ["pred_long", "pred_short"]].to_numpy()
                event = scores.loc[valid, ["event_long", "event_short"]].to_numpy()
                r = metrics[(metrics.model == name) & (metrics.policy == policy)].iloc[0]
                np.testing.assert_allclose(r.event_ap, average_precision(y > 0, event), atol=1e-12)
                np.testing.assert_allclose(r.payoff_ap, average_precision(y > 0, net, abs(y)), atol=1e-12)
                metric_checks += 2
    protected = 0
    for name, expected in plan["protected"].items():
        assert digest(WORKSPACE / name) == expected
        for p, h in read(WORKSPACE / name).items():
            assert digest(WORKSPACE / p) == h, p
            protected += 1
    result = dict(passed=True, base_folds=bases, quote_side_checks=quote_checks, model_bundles=bundles,
                  prediction_rows_replayed=rows_checked, ranking_metrics=metric_checks,
                  strategy_replays=strategies, trades_replayed=ntrades, protected_v16_v17_files=protected,
                  independent_unseen=False)
    dump(OUT / "audit.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
