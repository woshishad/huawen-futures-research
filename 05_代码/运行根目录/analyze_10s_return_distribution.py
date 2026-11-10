#!/usr/bin/env python3
"""Describe the distribution of 10-second forward returns in the SC2608 quotes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


WORKSPACE = Path(__file__).resolve().parents[2]
RAW = WORKSPACE / "03_数据" / "原始行情" / "sc(1)"
OUT = WORKSPACE / "03_数据" / "十秒收益率分布"
TICK = 0.1
MATCH_TOLERANCE_NS = 2_000_000_000
HORIZON_NS = 10_000_000_000


def assign_session(frame: pd.DataFrame) -> pd.DataFrame:
    ts = pd.to_datetime(frame["local_recv_timestamp_ns"], unit="ns", utc=True).dt.tz_convert("Asia/Shanghai")
    sec = ts.dt.hour * 3600 + ts.dt.minute * 60 + ts.dt.second + ts.dt.microsecond / 1_000_000
    session = np.full(len(frame), None, dtype=object)
    session[(sec >= 21 * 3600) | (sec <= 2 * 3600 + 30 * 60 + 2)] = "night"
    session[(sec >= 9 * 3600) & (sec <= 10 * 3600 + 15 * 60 + 2)] = "day_am1"
    session[(sec >= 10 * 3600 + 30 * 60) & (sec <= 11 * 3600 + 30 * 60 + 2)] = "day_am2"
    session[(sec >= 13 * 3600 + 30 * 60) & (sec <= 15 * 3600 + 2)] = "day_pm"
    out = frame.copy()
    out["timestamp"] = ts
    out["session_name"] = session
    out["session_id"] = out["trade_date"].astype(str) + "_" + pd.Series(session, index=out.index).astype(str)
    out.loc[pd.isna(session), "session_id"] = None
    return out


def filter_quotes(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    bid = frame[[f"bid_price{i}" for i in range(1, 6)]].to_numpy(float)
    ask = frame[[f"ask_price{i}" for i in range(1, 6)]].to_numpy(float)
    ladder_ok = (np.diff(bid, axis=1) < 0).all(axis=1) & (np.diff(ask, axis=1) > 0).all(axis=1)
    spread_ok = (frame["ask_price1"] - frame["bid_price1"]) > 0
    top_ok = (
        (frame["bid_price1"] > 0)
        & (frame["ask_price1"] > 0)
        & (frame["bid_volume1"] > 0)
        & (frame["ask_volume1"] > 0)
    )
    session_ok = frame["session_name"].notna().to_numpy()
    valid = session_ok & ladder_ok & spread_ok.to_numpy() & top_ok.to_numpy()
    audit = {
        "raw_rows": int(len(frame)),
        "outside_continuous_session": int((~session_ok).sum()),
        "invalid_ladder": int((session_ok & ~ladder_ok).sum()),
        "locked_or_crossed": int((session_ok & ladder_ok & ~spread_ok.to_numpy()).sum()),
        "nonpositive_top": int((session_ok & ladder_ok & spread_ok.to_numpy() & ~top_ok.to_numpy()).sum()),
        "valid_rows": int(valid.sum()),
    }
    return frame.loc[valid].sort_values("local_recv_timestamp_ns").reset_index(drop=True), audit


def future_index(ts: np.ndarray) -> np.ndarray:
    target = ts + HORIZON_NS
    ix = np.searchsorted(ts, target, side="left")
    result = np.full(len(ts), -1, dtype=np.int64)
    good = ix < len(ts)
    positions = np.flatnonzero(good)
    close = ts[ix[good]] - target[good] <= MATCH_TOLERANCE_NS
    result[positions[close]] = ix[good][close]
    return result


def make_points(data: pd.DataFrame) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for sid, group in data.groupby("session_id", sort=False):
        group = group.sort_values("local_recv_timestamp_ns").reset_index(drop=True)
        ts = group["local_recv_timestamp_ns"].to_numpy(np.int64)
        ix = future_index(ts)
        good = ix >= 0
        if not good.any():
            continue
        bid = group["bid_price1"].to_numpy(float)
        ask = group["ask_price1"].to_numpy(float)
        mid = (bid + ask) / 2.0
        future_bid = np.full(len(group), np.nan)
        future_ask = np.full(len(group), np.nan)
        future_mid = np.full(len(group), np.nan)
        future_ts = np.full(len(group), np.nan)
        future_bid[good] = bid[ix[good]]
        future_ask[good] = ask[ix[good]]
        future_mid[good] = mid[ix[good]]
        future_ts[good] = ts[ix[good]]
        cur = group.loc[good, ["trade_date", "session_name", "local_recv_timestamp_ns", "timestamp", "bid_price1", "ask_price1"]].copy()
        cur = cur.rename(columns={"local_recv_timestamp_ns": "timestamp_ns", "bid_price1": "bid", "ask_price1": "ask"})
        cur["session_id"] = sid
        cur["future_timestamp_ns"] = future_ts[good].astype(np.int64)
        cur["future_timestamp"] = pd.to_datetime(cur["future_timestamp_ns"], unit="ns", utc=True).dt.tz_convert("Asia/Shanghai")
        cur["future_bid"] = future_bid[good]
        cur["future_ask"] = future_ask[good]
        cur["mid"] = mid[good]
        cur["future_mid"] = future_mid[good]
        cur["match_delay_ms"] = (cur["future_timestamp_ns"] - cur["timestamp_ns"] - HORIZON_NS) / 1e6
        cur["mid_return"] = cur["future_mid"] / cur["mid"] - 1.0
        cur["mid_return_pct"] = cur["mid_return"] * 100.0
        cur["mid_log_return_bps"] = np.log(cur["future_mid"] / cur["mid"]) * 10000.0
        cur["mid_move"] = cur["future_mid"] - cur["mid"]
        cur["mid_move_ticks"] = cur["mid_move"] / TICK
        cur["long_return"] = cur["future_bid"] / cur["ask"] - 1.0
        cur["long_return_pct"] = cur["long_return"] * 100.0
        cur["short_return"] = cur["bid"] / cur["future_ask"] - 1.0
        cur["short_return_pct"] = cur["short_return"] * 100.0
        cur["long_move_ticks"] = (cur["future_bid"] - cur["ask"]) / TICK
        cur["short_move_ticks"] = (cur["bid"] - cur["future_ask"]) / TICK
        cur["mid_direction"] = np.select([cur["mid_move"] > 0, cur["mid_move"] < 0], ["up", "down"], default="flat")
        rows.append(cur)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def qstats(s: pd.Series) -> dict[str, float | int]:
    s = pd.to_numeric(s, errors="coerce").dropna()
    qs = s.quantile([0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.999])
    return {
        "n": int(s.size),
        "mean": float(s.mean()),
        "std": float(s.std(ddof=1)),
        "min": float(s.min()),
        "q0.1%": float(qs.loc[0.001]),
        "q1%": float(qs.loc[0.01]),
        "q5%": float(qs.loc[0.05]),
        "q10%": float(qs.loc[0.1]),
        "q25%": float(qs.loc[0.25]),
        "median": float(qs.loc[0.5]),
        "q75%": float(qs.loc[0.75]),
        "q90%": float(qs.loc[0.9]),
        "q95%": float(qs.loc[0.95]),
        "q99%": float(qs.loc[0.99]),
        "q99.9%": float(qs.loc[0.999]),
        "max": float(s.max()),
        "positive_rate": float((s > 0).mean()),
        "negative_rate": float((s < 0).mean()),
        "flat_rate": float((s == 0).mean()),
    }


def summarize(points: pd.DataFrame, by: list[str], metric: str) -> pd.DataFrame:
    rows = []
    for keys, g in points.groupby(by, sort=False, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(by, keys))
        row.update(qstats(g[metric]))
        rows.append(row)
    return pd.DataFrame(rows)


def plot(points: pd.DataFrame) -> None:
    plt.rcParams.update({"axes.unicode_minus": False, "font.size": 10})
    plt.figure(figsize=(11, 6))
    x = points["mid_return_pct"].to_numpy()
    lo, hi = np.quantile(x, [0.001, 0.999])
    clipped = x[(x >= lo) & (x <= hi)]
    plt.hist(clipped, bins=121, color="#2f6f9f", alpha=0.85, edgecolor="white", linewidth=0.25)
    plt.axvline(np.median(x), color="#d62728", linestyle="--", label=f"median {np.median(x):.5f}%")
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("10-second mid-price return (%) [plot clipped to 0.1%–99.9% quantiles]")
    plt.ylabel("count")
    plt.title("SC2608 10-second forward mid-price return")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "十秒中间价收益率直方图.png", dpi=180)
    plt.close()

    days = sorted(points.trade_date.astype(str).unique())
    fig, ax = plt.subplots(figsize=(11, max(5, len(days) * 0.55)))
    data = []
    labels = []
    for day in days:
        vals = points.loc[points.trade_date.astype(str).eq(day), "mid_return_pct"].to_numpy()
        lo, hi = np.quantile(vals, [0.005, 0.995])
        data.append(vals[(vals >= lo) & (vals <= hi)])
        labels.append(day)
    # Matplotlib 3.9 renamed ``labels`` to ``tick_labels``.
    try:
        ax.boxplot(data, vert=False, tick_labels=labels, showfliers=False)
    except TypeError:
        ax.boxplot(data, vert=False, labels=labels, showfliers=False)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("10-second mid-price return (%) [each day clipped to 0.5%–99.5% quantiles]")
    ax.set_title("10-second forward mid-price return by trade date")
    fig.tight_layout()
    fig.savefig(OUT / "十秒中间价收益率按日箱线图.png", dpi=180)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frames = []
    audits = []
    for path in sorted(RAW.glob("*.parquet")):
        raw = assign_session(pd.read_parquet(path))
        clean, audit = filter_quotes(raw)
        audit["trade_date"] = str(path.stem[:4] + "-" + path.stem[4:6] + "-" + path.stem[6:])
        audits.append(audit)
        frames.append(clean)
    clean = pd.concat(frames, ignore_index=True)
    points = make_points(clean)
    points["trade_date"] = points["trade_date"].astype(str)
    points["sample_split"] = np.where(points.trade_date.isin(["2026-06-15", "2026-06-16", "2026-06-17", "2026-06-18", "2026-06-22"]), "前五日训练池", "后两日验证回测")
    points.to_parquet(OUT / "逐点十秒收益率.parquet", index=False)
    points.drop(columns=["timestamp", "future_timestamp"]).to_csv(OUT / "逐点十秒收益率.csv", index=False, float_format="%.10g")
    pd.DataFrame(audits).to_csv(OUT / "数据过滤审计.csv", index=False)

    metrics = ["mid_return_pct", "mid_log_return_bps", "mid_move_ticks", "long_return_pct", "short_return_pct", "long_move_ticks", "short_move_ticks"]
    overall = pd.DataFrame([{"metric": metric, **qstats(points[metric])} for metric in metrics])
    daily = pd.concat([summarize(points, ["trade_date"], metric).assign(metric=metric) for metric in metrics], ignore_index=True)
    session = pd.concat([summarize(points, ["trade_date", "session_name"], metric).assign(metric=metric) for metric in metrics], ignore_index=True)
    split = pd.concat([summarize(points, ["sample_split"], metric).assign(metric=metric) for metric in metrics], ignore_index=True)
    overall.to_csv(OUT / "整体分布统计.csv", index=False, float_format="%.10g")
    daily.to_csv(OUT / "逐日分布统计.csv", index=False, float_format="%.10g")
    session.to_csv(OUT / "逐时段分布统计.csv", index=False, float_format="%.10g")
    split.to_csv(OUT / "前五日与后两日分布统计.csv", index=False, float_format="%.10g")
    plot(points)

    metadata = {
        "instrument": "sc2608",
        "source_files": len(frames),
        "raw_rows": int(sum(x["raw_rows"] for x in audits)),
        "valid_quote_rows": int(len(clean)),
        "forward_return_points": int(len(points)),
        "horizon_seconds": 10,
        "future_match": "same continuous session, first valid quote at or after t+10s, delay <= 2s",
        "mid_return_definition": "future_mid/current_mid - 1; mid=(bid1+ask1)/2",
        "executable_return_definition": "long=future_bid/entry_ask-1; short=entry_bid/future_ask-1",
        "split": {"train_pool": ["2026-06-15", "2026-06-16", "2026-06-17", "2026-06-18", "2026-06-22"], "validation_backtest": ["2026-06-23", "2026-06-24"]},
    }
    (OUT / "分析口径.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({"clean_rows": len(clean), "forward_points": len(points), "overall": overall.to_dict("records")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
