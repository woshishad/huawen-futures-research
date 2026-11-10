"""逐笔核对冻结信号的方向、盘口成交和成本，潜在机会与实际交易严格分开。"""

from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research_v7"))
from common import OUT, DATES, Fees, Execution, TICK, TICK_VALUE, book_arrays, read, dump, current_eligible
from scoring import simulate


def decompose(scores, data, books, fees, execution, horizon):
    """mid只用于归因恒等式，所有成交和收益均直接来自真实bid/ask加滑点。"""
    labels = data.set_index("ts_ns")
    parts = []
    for sid, group in scores.groupby("session_id", sort=False):
        qt, bid, ask, _, _ = book_arrays(books[sid])
        t = group.ts_ns.to_numpy(np.int64)
        delay = int(execution.latency * 1e9)
        decision = np.searchsorted(qt, t, side="right") - 1
        entry = np.searchsorted(qt, t + delay, side="left")
        exit_index = np.searchsorted(qt, t + int(horizon * 1e9) + delay, side="left")
        matched = labels.loc[t]
        filled = (matched[f"target_{horizon}_entry_state"].to_numpy() == "filled") & current_eligible(group, execution).to_numpy()
        keep = np.flatnonzero(filled)
        if not len(keep):
            continue
        d, e, x = decision[keep], entry[keep], exit_index[keep]
        pred = group[[f"pred_{horizon}_long", f"pred_{horizon}_short"]].to_numpy()[keep]
        direction = np.where(pred[:, 0] >= pred[:, 1], 1, -1)
        mid = (bid + ask) / 2
        ep = np.where(direction == 1, ask[e] + execution.slip_ticks, bid[e] - execution.slip_ticks)
        xp = np.where(direction == 1, bid[x] - execution.slip_ticks, ask[x] + execution.slip_ticks)
        fee = np.array([sum(fees.round_trip(day, day)) for day in group.trade_date.iloc[keep]])
        gross = direction * (xp - ep) * TICK_VALUE
        spread_cost = ((ask[e] - bid[e]) + (ask[x] - bid[x])) / 2
        move = direction * (mid[x] - mid[e])
        net = gross - fee
        np.testing.assert_allclose(net / TICK_VALUE, move - spread_cost - 2 * execution.slip_ticks - fee / TICK_VALUE)
        target = np.where(direction == 1, matched[f"target_{horizon}_long"].to_numpy()[keep], matched[f"target_{horizon}_short"].to_numpy()[keep])
        np.testing.assert_allclose(net / TICK_VALUE, target)
        parts.append(pd.DataFrame({"decision_ns": t[keep], "entry_ns": qt[e], "exit_ns": qt[x],
            "trade_date": group.trade_date.to_numpy()[keep], "direction": direction, "predicted_net_ticks": pred.max(1),
            "predicted_move_ticks": (pred[:, 0] - pred[:, 1]) / 2,
            "entry_price": ep * TICK, "exit_price": xp * TICK, "gross_cny": gross, "fee_cny": fee, "net_cny": net,
            "signal_to_exit_ticks": direction * (mid[x] - mid[d]), "before_entry_ticks": direction * (mid[e] - mid[d]),
            "after_entry_ticks": move, "spread_cost_ticks": spread_cost, "slippage_ticks": 2 * execution.slip_ticks,
            "fee_ticks": fee / TICK_VALUE, "signal_direction_correct": direction * (mid[x] - mid[d]) > .5,
            "after_entry_direction_correct": move > .5}))
    return pd.concat(parts, ignore_index=True)


def run():
    """完整决策覆盖只用于诊断；实际交易仍复用冻结选择与原撮合器。"""
    destination = ROOT / "output_v8"
    destination.mkdir(exist_ok=True)
    p, frozen = read(OUT / "prepared.json"), read(OUT / "train/frozen_selection.json")
    data = pd.read_parquet(OUT / "dataset.parquet")
    books = joblib.load(ROOT / p["books_path"])
    fees, execution = Fees(**p["fees"]), Execution(**p["execution"])
    summaries, actual_rows = [], []
    for h in (5, 8, 10):
        choice = frozen["relative_active"][str(h)]
        name, threshold = choice["id"], choice["threshold"]
        for stage in (DATES[1], DATES[2], "检查18", "后三日"):
            scores = pd.read_parquet(OUT / "train/predictions" / f"{name}_{stage}.parquet")
            detail = decompose(scores, data, books, fees, execution, h)
            trades, audit = simulate(scores, books, fees, execution, h, threshold)
            joined = trades.merge(detail, on="decision_ns", suffixes=("", "_recomputed"), how="left", validate="one_to_one")
            for key in ("direction", "entry_ns", "exit_ns", "entry_price", "exit_price", "gross_cny", "fee_cny", "net_cny"):
                if key in ("direction", "entry_ns", "exit_ns"):
                    np.testing.assert_array_equal(joined[key].to_numpy(np.int64), joined[key + "_recomputed"].to_numpy(np.int64))
                else:
                    np.testing.assert_allclose(joined[key].to_numpy(float), joined[key + "_recomputed"].to_numpy(float), atol=1e-8, rtol=0)
            joined["模型"], joined["阶段"], joined["周期秒"] = name, stage, h
            actual_rows.append(joined)
            above = detail.predicted_net_ticks > threshold
            for label, rows in (("可成交潜在信号_重叠不能累加收益", detail), ("超过冻结门槛_仍可能受风控限制", detail[above]), ("实际交易", joined)):
                correct = rows["signal_direction_correct"] if len(rows) else pd.Series(dtype=bool)
                after = rows["after_entry_direction_correct"] if len(rows) else pd.Series(dtype=bool)
                summaries.append({"模型": name, "阶段": stage, "周期秒": h, "口径": label, "样本数": len(rows),
                    "多头数": int((rows.direction == 1).sum()), "空头数": int((rows.direction == -1).sum()),
                    "信号时方向正确数": int(correct.sum()), "入场后方向正确数": int(after.sum()),
                    "信号方向正确仍净亏数": int((correct & (rows.net_cny < 0)).sum()),
                    "入场后方向正确仍净亏数": int((after & (rows.net_cny < 0)).sum()),
                    "净盈利数": int((rows.net_cny > 0).sum()), "平均净跳数": float(rows.net_cny.mean() / TICK_VALUE) if len(rows) else None,
                    **{f"平均_{c}": float(rows[c].mean()) if len(rows) else None for c in
                       ("before_entry_ticks", "after_entry_ticks", "spread_cost_ticks", "slippage_ticks", "fee_ticks")}})
    pd.DataFrame(summaries).to_csv(destination / "第七版信号归因汇总.csv", index=False, encoding="utf-8-sig")
    pd.concat(actual_rows, ignore_index=True).to_csv(destination / "第七版逐笔信号核对.csv", index=False, encoding="utf-8-sig")
    dump(destination / "第七版信号审计.json", {"status": "通过", "direction_mismatches": 0,
        "actual_trades_checked": sum(len(x) for x in actual_rows), "cost_identity_checked": True,
        "counterfactual_is_tradable_pnl": False, "account_fee_confirmed": fees.account_confirmed})
    print(pd.DataFrame(summaries).to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
