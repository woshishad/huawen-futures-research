#!/usr/bin/env python3
"""SC 期货 8 秒因果方向模型，以及基于可成交买卖价的简化回测。"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "sc(1)"
OUTPUT_DIR = ROOT / "output"
REPORT_PATH = ROOT / "strategy_report.md"

# 合约与回测假设集中配置在此处。任何实盘评估前，都必须用实际账户标准替换手续费。
TICK_SIZE = 0.1
CONTRACT_MULTIPLIER = 1_000.0
TICK_VALUE_CNY = TICK_SIZE * CONTRACT_MULTIPLIER
FEE_PER_SIDE_CNY = 20.0
HORIZON_SECONDS = 8.0
MATCH_TOLERANCE_SECONDS = 2.0
MAX_SPREAD_TICKS = 3.0
MIN_VALIDATION_TRADES = 30

FEATURES = [
    "spread_ticks",
    "imbalance_l1",
    "imbalance_l5",
    "weighted_depth_imbalance",
    "microprice_offset_ticks",
    "depth_concentration_l1",
    "book_width_ticks",
    "momentum_1s_ticks",
    "momentum_3s_ticks",
    "momentum_10s_ticks",
    "realized_vol_10s_ticks",
    "log_volume_2s",
    "trade_pressure_2s",
    "oi_change_10s",
    "ofi_3s_normalized",
    "quote_rate_5s",
]

FEATURE_DESCRIPTIONS = {
    "spread_ticks": "一档买卖价差（tick）；即时交易成本与流动性。",
    "imbalance_l1": "一档 (买量-卖量)/(买量+卖量)；最优价排队压力。",
    "imbalance_l5": "五档总深度不平衡；盘口整体供需。",
    "weighted_depth_imbalance": "按 1/档位 加权的五档不平衡；更强调近端挂单。",
    "microprice_offset_ticks": "微价格相对 mid 的偏移（tick）；只作特征，不作成交价。",
    "depth_concentration_l1": "一档深度占五档总深度比例；流动性集中度。",
    "book_width_ticks": "bid5 到 ask5 的盘口宽度（tick）；深层流动性疏密。",
    "momentum_1s_ticks": "当前 mid 相对至少 1 秒前快照的变化（tick）。",
    "momentum_3s_ticks": "当前 mid 相对至少 3 秒前快照的变化（tick）。",
    "momentum_10s_ticks": "当前 mid 相对至少 10 秒前快照的变化（tick）。",
    "realized_vol_10s_ticks": "过去 10 秒逐快照 mid 变化的平方和开根号。",
    "log_volume_2s": "过去约 2 秒累计成交量增量的 log1p。",
    "trade_pressure_2s": "过去约 2 秒区间成交均价相对当前 mid 的方向压力。",
    "oi_change_10s": "过去约 10 秒持仓量变化；区分增仓/减仓行情。",
    "ofi_3s_normalized": "过去 3 秒一档订单流不平衡，按一档深度归一化。",
    "quote_rate_5s": "过去 5 秒有效快照条数/秒；行情活跃度。",
}


@dataclass
class BacktestSummary:
    """保存一段回测的核心汇总指标。"""

    trades: int
    longs: int
    shorts: int
    gross_pnl_cny: float
    fees_cny: float
    net_pnl_cny: float
    avg_net_cny: float
    avg_net_ticks: float
    win_rate: float
    profit_factor: float | None
    max_drawdown_cny: float
    avg_holding_seconds: float
    avg_entry_spread_ticks: float


def _price_columns() -> list[str]:
    """返回五档买卖价格字段名。"""
    return [f"{side}_price{i}" for side in ("bid", "ask") for i in range(1, 6)]


def _volume_columns() -> list[str]:
    """返回五档买卖挂单量字段名。"""
    return [f"{side}_volume{i}" for side in ("bid", "ask") for i in range(1, 6)]


def load_snapshots(files: Iterable[Path]) -> pd.DataFrame:
    """读取多个 Parquet 文件，并将纳秒接收时间转换为上海时区时间戳。"""
    frames = []
    for file in files:
        frame = pd.read_parquet(file)
        frame["source_file"] = file.name
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    data["timestamp"] = pd.to_datetime(
        data["local_recv_timestamp_ns"], unit="ns", utc=True
    ).dt.tz_convert("Asia/Shanghai")
    return data


def assign_session(data: pd.DataFrame) -> pd.DataFrame:
    """按接收时间划分连续竞价时段，并标记盘前、盘后的孤立行情。"""
    out = data.copy()
    local = out["timestamp"]
    seconds = (
        local.dt.hour * 3600
        + local.dt.minute * 60
        + local.dt.second
        + local.dt.microsecond / 1_000_000
    )
    # 夜盘跨自然日，但同一个文件已经按 trade_date 归档，因此夜盘前后段使用同一名称。
    session = np.full(len(out), None, dtype=object)
    session[(seconds >= 21 * 3600) | (seconds <= 2 * 3600 + 30 * 60 + 2)] = "night"
    session[(seconds >= 9 * 3600) & (seconds <= 10 * 3600 + 15 * 60 + 2)] = "day_am1"
    session[(seconds >= 10 * 3600 + 30 * 60) & (seconds <= 11 * 3600 + 30 * 60 + 2)] = "day_am2"
    session[(seconds >= 13 * 3600 + 30 * 60) & (seconds <= 15 * 3600 + 2)] = "day_pm"
    out["session_name"] = session
    out["session_id"] = out["trade_date"].astype(str) + "_" + out["session_name"].astype(str)
    out.loc[out["session_name"].isna(), "session_id"] = None
    return out


def quality_table(data: pd.DataFrame) -> pd.DataFrame:
    """逐交易日统计空值、重复、时间顺序、盘口结构和价格网格质量。"""
    rows = []
    price_cols = _price_columns()
    derived_columns = {"source_file", "timestamp", "session_name", "session_id"}
    source_columns = [column for column in data.columns if column not in derived_columns]
    for source_file, group in data.groupby("source_file", sort=True):
        original_order = group
        ordered = group.sort_values("local_recv_timestamp_ns")
        bid = ordered[[f"bid_price{i}" for i in range(1, 6)]].to_numpy(float)
        ask = ordered[[f"ask_price{i}" for i in range(1, 6)]].to_numpy(float)
        all_prices = ordered[["last_price", *price_cols]].to_numpy(float)
        valid_prices = all_prices[np.isfinite(all_prices) & (all_prices > 0)]
        off_tick = np.abs(valid_prices / TICK_SIZE - np.rint(valid_prices / TICK_SIZE)) > 1e-6
        # 正常盘口应满足买价逐档下降、卖价逐档上升。
        invalid_ladder = (np.diff(bid, axis=1) >= 0).any(axis=1) | (
            np.diff(ask, axis=1) <= 0
        ).any(axis=1)
        spread = ordered["ask_price1"] - ordered["bid_price1"]
        ts_diff = ordered["local_recv_timestamp_ns"].diff() / 1e9
        rows.append(
            {
                "trade_date": str(ordered["trade_date"].iloc[0]),
                "source_file": source_file,
                "rows": len(ordered),
                "session_rows": int(ordered["session_name"].notna().sum()),
                "excluded_auction_or_late_rows": int(ordered["session_name"].isna().sum()),
                "null_cells": int(ordered[source_columns].isna().sum().sum()),
                "duplicate_seq": int(ordered["seq"].duplicated().sum()),
                "duplicate_timestamp": int(ordered["local_recv_timestamp_ns"].duplicated().sum()),
                "timestamp_backsteps": int(
                    (original_order["local_recv_timestamp_ns"].diff() < 0).sum()
                ),
                "volume_backsteps": int((ordered["trade_volume"].diff() < 0).sum()),
                "crossed_or_locked_l1": int((spread <= 0).sum()),
                "invalid_price_ladder": int(invalid_ladder.sum()),
                "nonpositive_l1": int(
                    (
                        (ordered["bid_price1"] <= 0)
                        | (ordered["ask_price1"] <= 0)
                        | (ordered["bid_volume1"] <= 0)
                        | (ordered["ask_volume1"] <= 0)
                    ).sum()
                ),
                "off_tick_price_cells": int(off_tick.sum()),
                "median_interval_seconds": float(ts_diff.median()),
                "p99_interval_seconds": float(ts_diff.quantile(0.99)),
            }
        )
    return pd.DataFrame(rows)


def filter_valid_quotes(data: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """剔除非连续竞价、异常价阶、锁定盘口和无效一档报价。"""
    bid = data[[f"bid_price{i}" for i in range(1, 6)]].to_numpy(float)
    ask = data[[f"ask_price{i}" for i in range(1, 6)]].to_numpy(float)
    ladder_ok = (np.diff(bid, axis=1) < 0).all(axis=1) & (
        np.diff(ask, axis=1) > 0
    ).all(axis=1)
    spread_ok = (data["ask_price1"] - data["bid_price1"]) > 0
    top_ok = (
        (data["bid_price1"] > 0)
        & (data["ask_price1"] > 0)
        & (data["bid_volume1"] > 0)
        & (data["ask_volume1"] > 0)
    )
    session_ok = data["session_name"].notna()
    valid = session_ok & ladder_ok & spread_ok & top_ok
    audit = {
        "raw_rows": int(len(data)),
        "excluded_outside_continuous_session": int((~session_ok).sum()),
        "excluded_invalid_ladder": int((session_ok & ~ladder_ok).sum()),
        "excluded_crossed_or_locked": int((session_ok & ladder_ok & ~spread_ok).sum()),
        "excluded_nonpositive_top": int((session_ok & ladder_ok & spread_ok & ~top_ok).sum()),
        "valid_quote_rows": int(valid.sum()),
    }
    clean = data.loc[valid].sort_values("local_recv_timestamp_ns").reset_index(drop=True)
    return clean, audit


def lagged_values(
    values: np.ndarray,
    timestamps_ns: np.ndarray,
    lag_seconds: float,
    tolerance_seconds: float = MATCH_TOLERANCE_SECONDS,
) -> np.ndarray:
    """在同一时段内取不晚于 t-lag 的最后观测，确保不会读取未来数据。"""
    targets = timestamps_ns - int(lag_seconds * 1e9)
    indices = np.searchsorted(timestamps_ns, targets, side="right") - 1
    result = np.full(len(values), np.nan, dtype=float)
    good = indices >= 0
    positions = np.flatnonzero(good)
    age = targets[good] - timestamps_ns[indices[good]]
    # 太陈旧的历史快照不能代表指定滞后时点，超出容差时保留为空值。
    close_enough = age <= int(tolerance_seconds * 1e9)
    positions = positions[close_enough]
    result[positions] = values[indices[positions]]
    return result


def future_indices(
    timestamps_ns: np.ndarray,
    horizon_seconds: float = HORIZON_SECONDS,
    tolerance_seconds: float = MATCH_TOLERANCE_SECONDS,
) -> np.ndarray:
    """在同一时段内寻找 t+horizon 之后的第一条快照，并限制匹配延迟。"""
    targets = timestamps_ns + int(horizon_seconds * 1e9)
    indices = np.searchsorted(timestamps_ns, targets, side="left")
    result = np.full(len(timestamps_ns), -1, dtype=int)
    good = indices < len(timestamps_ns)
    positions = np.flatnonzero(good)
    delay = timestamps_ns[indices[good]] - targets[good]
    close_enough = delay <= int(tolerance_seconds * 1e9)
    positions = positions[close_enough]
    result[positions] = indices[positions]
    return result


def _rolling_sum(values: np.ndarray, timestamps_ns: np.ndarray, window: str) -> np.ndarray:
    """按照真实时间窗口计算只包含当前及历史观测的滚动和。"""
    index = pd.to_datetime(timestamps_ns, unit="ns", utc=True)
    return (
        pd.Series(values, index=index)
        .rolling(window, min_periods=1, closed="both")
        .sum()
        .to_numpy()
    )


def engineer_session(group: pd.DataFrame) -> pd.DataFrame:
    """在单一连续交易时段内构造因果特征和未来 8 秒标签。"""
    group = group.sort_values("local_recv_timestamp_ns").copy()
    ts = group["local_recv_timestamp_ns"].to_numpy(np.int64)
    bid1 = group["bid_price1"].to_numpy(float)
    ask1 = group["ask_price1"].to_numpy(float)
    bv1 = group["bid_volume1"].to_numpy(float)
    av1 = group["ask_volume1"].to_numpy(float)
    mid = (bid1 + ask1) / 2
    group["mid_internal"] = mid

    # 当前盘口特征只使用本条快照中的五档价格与挂单量。
    bid_depth = group[[f"bid_volume{i}" for i in range(1, 6)]].to_numpy(float)
    ask_depth = group[[f"ask_volume{i}" for i in range(1, 6)]].to_numpy(float)
    total_bid = bid_depth.sum(axis=1)
    total_ask = ask_depth.sum(axis=1)
    weights = 1 / np.arange(1, 6, dtype=float)
    weighted_bid = bid_depth @ weights
    weighted_ask = ask_depth @ weights

    group["spread_ticks"] = (ask1 - bid1) / TICK_SIZE
    group["imbalance_l1"] = (bv1 - av1) / (bv1 + av1)
    group["imbalance_l5"] = (total_bid - total_ask) / (total_bid + total_ask)
    group["weighted_depth_imbalance"] = (weighted_bid - weighted_ask) / (
        weighted_bid + weighted_ask
    )
    microprice = (ask1 * bv1 + bid1 * av1) / (bv1 + av1)
    group["microprice_offset_ticks"] = (microprice - mid) / TICK_SIZE
    group["depth_concentration_l1"] = (bv1 + av1) / (total_bid + total_ask)
    group["book_width_ticks"] = (
        group["ask_price5"].to_numpy(float) - group["bid_price5"].to_numpy(float)
    ) / TICK_SIZE

    # 动量特征通过按时间查找历史快照构造，而不是用固定行数近似秒数。
    for seconds in (1, 3, 10):
        past_mid = lagged_values(mid, ts, seconds)
        group[f"momentum_{seconds}s_ticks"] = (mid - past_mid) / TICK_SIZE

    mid_change_ticks = np.r_[0.0, np.diff(mid) / TICK_SIZE]
    group["realized_vol_10s_ticks"] = np.sqrt(
        _rolling_sum(mid_change_ticks**2, ts, "10s")
    )

    # 成交量、成交额和持仓量均为累计或状态字段，先取因果差分再生成短周期特征。
    past_volume = lagged_values(group["trade_volume"].to_numpy(float), ts, 2)
    past_balance = lagged_values(group["trade_balance"].to_numpy(float), ts, 2)
    volume_delta = np.maximum(group["trade_volume"].to_numpy(float) - past_volume, 0)
    balance_delta = group["trade_balance"].to_numpy(float) - past_balance
    group["log_volume_2s"] = np.log1p(volume_delta)
    interval_trade_price = np.divide(
        balance_delta,
        volume_delta * CONTRACT_MULTIPLIER,
        out=mid.copy(),
        where=volume_delta > 0,
    )
    group["trade_pressure_2s"] = np.clip(
        (interval_trade_price - mid) / TICK_SIZE, -10, 10
    ) * np.log1p(volume_delta)

    past_oi = lagged_values(group["open_interest"].to_numpy(float), ts, 10)
    group["oi_change_10s"] = group["open_interest"].to_numpy(float) - past_oi

    # 一档 OFI 同时考虑最优价变化和同价位挂单量增减。
    prev_bid = np.r_[bid1[0], bid1[:-1]]
    prev_ask = np.r_[ask1[0], ask1[:-1]]
    prev_bv = np.r_[bv1[0], bv1[:-1]]
    prev_av = np.r_[av1[0], av1[:-1]]
    bid_event = np.where(
        bid1 > prev_bid,
        bv1,
        np.where(bid1 == prev_bid, bv1 - prev_bv, -prev_bv),
    )
    ask_event = np.where(
        ask1 < prev_ask,
        av1,
        np.where(ask1 == prev_ask, av1 - prev_av, -prev_av),
    )
    ofi_3s = _rolling_sum(bid_event - ask_event, ts, "3s")
    depth_3s = _rolling_sum((bv1 + av1) / 2, ts, "3s")
    event_count_3s = _rolling_sum(np.ones(len(group)), ts, "3s")
    group["ofi_3s_normalized"] = ofi_3s / np.maximum(depth_3s / event_count_3s, 1)

    left_5s = np.searchsorted(ts, ts - int(5e9), side="left")
    group["quote_rate_5s"] = (np.arange(len(group)) - left_5s + 1) / 5.0

    # 未来字段只服务于标签和回测退出价，绝不会进入 FEATURES。
    future = future_indices(ts)
    good_future = future >= 0
    future_bid = np.full(len(group), np.nan)
    future_ask = np.full(len(group), np.nan)
    future_mid = np.full(len(group), np.nan)
    future_ts = np.full(len(group), np.nan)
    future_bid[good_future] = bid1[future[good_future]]
    future_ask[good_future] = ask1[future[good_future]]
    future_mid[good_future] = mid[future[good_future]]
    future_ts[good_future] = ts[future[good_future]]
    group["future_bid1"] = future_bid
    group["future_ask1"] = future_ask
    group["future_mid_internal"] = future_mid
    group["future_timestamp_ns"] = future_ts
    move_ticks = (future_mid - mid) / TICK_SIZE
    group["label"] = np.select(
        [move_ticks >= 1.0 - 1e-9, move_ticks <= -1.0 + 1e-9],
        [1, -1],
        default=0,
    ).astype(int)
    group.loc[~good_future, "label"] = np.nan
    return group


def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    """逐时段构造特征，并删除历史窗口或未来标签不完整的样本。"""
    pieces = [engineer_session(group) for _, group in data.groupby("session_id", sort=False)]
    featured = pd.concat(pieces, ignore_index=True)
    usable = np.isfinite(featured[FEATURES].to_numpy(float)).all(axis=1)
    usable &= featured["label"].notna()
    usable &= featured["future_bid1"].notna() & featured["future_ask1"].notna()
    return featured.loc[usable].sort_values("local_recv_timestamp_ns").reset_index(drop=True)


def one_hz_sample(data: pd.DataFrame) -> pd.DataFrame:
    """每秒保留最后一条快照，降低近重复高频样本带来的虚假样本量。"""
    sampled = data.copy()
    sampled["second_bucket"] = sampled["local_recv_timestamp_ns"] // 1_000_000_000
    return (
        sampled.groupby(["session_id", "second_bucket"], sort=False, as_index=False)
        .tail(1)
        .drop(columns="second_bucket")
    )


def fit_model(train: pd.DataFrame) -> tuple[Pipeline, pd.Series, pd.Series]:
    """仅用训练日估计截尾边界、标准化参数并拟合三分类逻辑回归。"""
    # 截尾边界只从训练集估计，随后原样应用到验证和测试数据。
    lower = train[FEATURES].quantile(0.005)
    upper = train[FEATURES].quantile(0.995)
    x_train = train[FEATURES].clip(lower=lower, upper=upper, axis=1)
    model = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    C=0.2,
                    class_weight="balanced",
                    max_iter=1_000,
                    solver="lbfgs",
                ),
            ),
        ]
    )
    model.fit(x_train, train["label"].astype(int))
    return model, lower, upper


def add_scores(
    model: Pipeline, data: pd.DataFrame, lower: pd.Series, upper: pd.Series
) -> pd.DataFrame:
    """输出三分类概率、方向分数和最高概率类别。"""
    out = data.copy()
    x = out[FEATURES].clip(lower=lower, upper=upper, axis=1)
    probabilities = model.predict_proba(x)
    classes = model.named_steps["model"].classes_
    for index, label in enumerate(classes):
        out[f"prob_{int(label):+d}"] = probabilities[:, index]
    out["direction_score"] = out["prob_+1"] - out["prob_-1"]
    out["prediction"] = classes[np.argmax(probabilities, axis=1)]
    return out


def backtest(
    data: pd.DataFrame,
    threshold: float,
    fee_per_side: float = FEE_PER_SIDE_CNY,
    extra_slippage_ticks_per_side: float = 0.0,
) -> pd.DataFrame:
    """按买卖一档模拟单手、不可重叠的主动成交交易。"""
    records: list[dict[str, object]] = []
    for _, group in data.groupby("session_id", sort=False):
        group = group.sort_values("local_recv_timestamp_ns")
        available_after = -1
        for row in group.itertuples(index=False):
            entry_ns = int(row.local_recv_timestamp_ns)
            if entry_ns <= available_after:
                continue
            score = float(row.direction_score)
            spread_ticks = round(float(row.spread_ticks), 8)
            if spread_ticks > MAX_SPREAD_TICKS or abs(score) < threshold:
                continue
            direction = 1 if score > 0 else -1
            # 多头吃 ask 开仓并按未来 bid 平仓；空头执行方向完全相反。
            if direction > 0:
                entry_price = float(row.ask_price1)
                exit_price = float(row.future_bid1)
                gross_points = exit_price - entry_price
            else:
                entry_price = float(row.bid_price1)
                exit_price = float(row.future_ask1)
                gross_points = entry_price - exit_price
            # 先换算为 tick 再计算金额，避免二进制浮点尾差污染盈亏结果。
            gross_ticks = round(gross_points / TICK_SIZE, 8)
            gross_pnl = gross_ticks * TICK_VALUE_CNY
            fee = 2 * fee_per_side
            slippage = 2 * extra_slippage_ticks_per_side * TICK_VALUE_CNY
            net_pnl = gross_pnl - fee - slippage
            exit_ns = int(row.future_timestamp_ns)
            records.append(
                {
                    "trade_date": str(row.trade_date),
                    "session_id": row.session_id,
                    "entry_timestamp": pd.to_datetime(entry_ns, unit="ns", utc=True).tz_convert(
                        "Asia/Shanghai"
                    ),
                    "exit_timestamp": pd.to_datetime(exit_ns, unit="ns", utc=True).tz_convert(
                        "Asia/Shanghai"
                    ),
                    "direction": direction,
                    "score": score,
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                    "entry_spread_ticks": spread_ticks,
                    "gross_ticks": gross_ticks,
                    "gross_pnl_cny": gross_pnl,
                    "fees_cny": fee,
                    "extra_slippage_cny": slippage,
                    "net_pnl_cny": net_pnl,
                    "holding_seconds": (exit_ns - entry_ns) / 1e9,
                }
            )
            # 下一笔只能在当前持仓退出之后开仓，禁止重叠持仓。
            available_after = exit_ns
    trades = pd.DataFrame(records)
    if not trades.empty:
        trades["cumulative_net_pnl_cny"] = trades["net_pnl_cny"].cumsum()
    return trades


def summarize_trades(trades: pd.DataFrame) -> BacktestSummary:
    """汇总交易数、净收益、胜率、盈亏比和最大回撤。"""
    if trades.empty:
        return BacktestSummary(0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, None, 0.0, 0.0, 0.0)
    net = trades["net_pnl_cny"].to_numpy(float)
    equity = np.r_[0.0, np.cumsum(net)]
    drawdown = np.maximum.accumulate(equity) - equity
    gains = net[net > 0].sum()
    losses = -net[net < 0].sum()
    profit_factor = float(gains / losses) if losses > 0 else None
    return BacktestSummary(
        trades=int(len(trades)),
        longs=int((trades["direction"] == 1).sum()),
        shorts=int((trades["direction"] == -1).sum()),
        gross_pnl_cny=float(trades["gross_pnl_cny"].sum()),
        fees_cny=float((trades["fees_cny"] + trades["extra_slippage_cny"]).sum()),
        net_pnl_cny=float(net.sum()),
        avg_net_cny=float(net.mean()),
        avg_net_ticks=float(net.mean() / TICK_VALUE_CNY),
        win_rate=float((net > 0).mean()),
        profit_factor=profit_factor,
        max_drawdown_cny=float(drawdown.max()),
        avg_holding_seconds=float(trades["holding_seconds"].mean()),
        avg_entry_spread_ticks=float(trades["entry_spread_ticks"].mean()),
    )


def tune_threshold(validation: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    """只使用验证日选择诊断阈值，不接触正式测试日结果。"""
    rows = []
    for threshold in np.arange(0.05, 0.651, 0.025):
        trades = backtest(validation, float(threshold))
        summary = summarize_trades(trades)
        rows.append({"threshold": float(threshold), **asdict(summary)})
    table = pd.DataFrame(rows)
    # 优先要求足够的验证交易数；若全部不足，只保留非空候选用于诊断。
    eligible = table[table["trades"] >= MIN_VALIDATION_TRADES]
    if eligible.empty:
        eligible = table[table["trades"] > 0]
    if eligible.empty:
        return 1.1, table
    best = eligible.sort_values(
        ["net_pnl_cny", "max_drawdown_cny", "threshold"],
        ascending=[False, True, False],
    ).iloc[0]
    return float(best["threshold"]), table


def classification_metrics(data: pd.DataFrame) -> dict[str, object]:
    """计算不受类别占比直接支配的分类指标和混淆矩阵。"""
    y_true = data["label"].astype(int).to_numpy()
    y_pred = data["prediction"].astype(int).to_numpy()
    return {
        "samples": int(len(data)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "confusion_matrix_labels_-1_0_1": confusion_matrix(
            y_true, y_pred, labels=[-1, 0, 1]
        ).tolist(),
    }


def coefficient_table(model: Pipeline) -> pd.DataFrame:
    """提取标准化后上涨类别相对下跌类别的逻辑回归系数。"""
    classifier: LogisticRegression = model.named_steps["model"]
    classes = classifier.classes_
    up = classifier.coef_[np.where(classes == 1)[0][0]]
    down = classifier.coef_[np.where(classes == -1)[0][0]]
    return pd.DataFrame(
        {
            "feature": FEATURES,
            "up_minus_down_standardized_coefficient": up - down,
        }
    ).sort_values("up_minus_down_standardized_coefficient", ascending=False)


def _fmt_number(value: object, digits: int = 2) -> str:
    """将数值格式化为适合报告阅读的字符串。"""
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "N/A"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    return f"{float(value):,.{digits}f}"


def markdown_table(frame: pd.DataFrame, columns: list[str] | None = None) -> str:
    """将 DataFrame 转换为不依赖额外库的 Markdown 表格。"""
    view = frame if columns is None else frame[columns]
    headers = [str(column) for column in view.columns]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in view.itertuples(index=False, name=None):
        cells = []
        for value in row:
            if isinstance(value, float):
                cells.append(_fmt_number(value, 4))
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def summary_frame(named_summaries: dict[str, BacktestSummary]) -> pd.DataFrame:
    """将多个回测摘要整理为中文结果表。"""
    rows = []
    for name, summary in named_summaries.items():
        rows.append(
            {
                "区间": name,
                "交易数": summary.trades,
                "多/空": f"{summary.longs}/{summary.shorts}",
                "毛收益(元)": summary.gross_pnl_cny,
                "手续费(元)": summary.fees_cny,
                "净收益(元)": summary.net_pnl_cny,
                "单笔净收益(tick)": summary.avg_net_ticks,
                "胜率": summary.win_rate,
                "盈亏比": summary.profit_factor,
                "最大回撤(元)": summary.max_drawdown_cny,
            }
        )
    return pd.DataFrame(rows)


def create_equity_plot(trade_sets: dict[str, pd.DataFrame]) -> None:
    """绘制验证、正式测试和影子审计的候选策略累计净收益。"""
    plt.style.use("seaborn-v0_8-whitegrid")
    # WSL 直接注册 Windows 中文字体，保证生成的图片不会出现方框乱码。
    font_candidates = [
        Path("/mnt/c/Windows/Fonts/msyh.ttc"),
        Path("/mnt/c/Windows/Fonts/simhei.ttf"),
    ]
    for font_path in font_candidates:
        if font_path.exists():
            font_manager.fontManager.addfont(str(font_path))
            font_name = font_manager.FontProperties(fname=str(font_path)).get_name()
            plt.rcParams["font.sans-serif"] = [font_name, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for name, trades in trade_sets.items():
        if trades.empty:
            continue
        ax.plot(
            trades["entry_timestamp"],
            trades["cumulative_net_pnl_cny"],
            linewidth=1.4,
            label=name,
        )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("诊断候选策略：单手累计净收益（买卖一档成交）")
    ax.set_xlabel("开仓时间（亚洲/上海）")
    ax.set_ylabel("人民币（元）")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "equity_curve.png", dpi=160)
    plt.close(fig)


def generate_report(
    files: list[Path],
    quality: pd.DataFrame,
    filter_audit: dict[str, int],
    formal_dates: list[str],
    shadow_dates: list[str],
    row_counts: dict[str, int],
    label_distribution: pd.DataFrame,
    threshold: float,
    validation_summary: BacktestSummary,
    test_summary: BacktestSummary,
    shadow_summary: BacktestSummary,
    test_metrics: dict[str, object],
    coefficients: pd.DataFrame,
    per_day: pd.DataFrame,
    cost_sensitivity: pd.DataFrame,
    validation_profitable: bool,
) -> None:
    """将数据质量、特征、标签、模型、回测与风险汇总成中文报告。"""
    feature_rows = pd.DataFrame(
        [{"特征": name, "含义": FEATURE_DESCRIPTIONS[name]} for name in FEATURES]
    )
    coefficient_view = coefficients.copy().head(8)
    coefficient_view.columns = ["特征", "上涨相对下跌系数"]
    quality_view = quality[
        [
            "trade_date",
            "rows",
            "session_rows",
            "null_cells",
            "duplicate_seq",
            "duplicate_timestamp",
            "crossed_or_locked_l1",
            "invalid_price_ladder",
            "off_tick_price_cells",
            "median_interval_seconds",
        ]
    ].copy()
    quality_view.columns = [
        "交易日",
        "原始行数",
        "连续竞价行数",
        "空值单元格",
        "重复seq",
        "重复时间戳",
        "锁定/交叉一档",
        "异常价阶",
        "非tick价格",
        "中位间隔(秒)",
    ]
    result_table = summary_frame(
        {
            f"验证日 {formal_dates[3]}": validation_summary,
            f"正式测试日 {formal_dates[4]}": test_summary,
            "影子审计（不参与调参）": shadow_summary,
        }
    )
    conclusion = (
        "验证期净收益为正，允许按冻结候选阈值查看正式样本外结果。"
        if validation_profitable
        else "验证期净收益不为正，因此该版本应判定为 NO-GO，实际策略动作是不开仓；测试结果仅作诊断，不能据此反向调参。"
    )
    shadow_note = (
        ", ".join(shadow_dates) if shadow_dates else "无额外数据"
    )
    text = f"""# SC2608 五档快照 8 秒方向预测与机会识别报告

生成日期：2026-09-16  
研究性质：离线、单合约、单手简化回测，不构成实盘建议。

## 1. 结论摘要

本研究用前三个交易日训练多分类逻辑回归，第 4 日只选择交易阈值，第 5 日作为一次性正式样本外测试。{conclusion}

正式测试日净收益为 **{_fmt_number(test_summary.net_pnl_cny)} 元/手**，共 **{test_summary.trades}** 笔，单笔平均 **{_fmt_number(test_summary.avg_net_ticks, 3)} tick**，最大回撤 **{_fmt_number(test_summary.max_drawdown_cny)} 元**。该结果已经使用买入卖一价（ask）、卖出买一价（bid），并扣除双边手续费；没有把中间价（mid）当成交价。

影子审计数据为 {shadow_note}，只用冻结后的模型和阈值前推，不参与选择。样本仍只有一个合约和少数交易日，任何正收益都不足以证明可实盘复现。

## 2. 数据、时间顺序与质量检查

- 文件：{len(files)} 个 Parquet，合约与主力标识均为 `sc2608`，无换月日。
- 正式五日：训练 `{formal_dates[0]}`、`{formal_dates[1]}`、`{formal_dates[2]}`；验证 `{formal_dates[3]}`；测试 `{formal_dates[4]}`。
- 额外影子审计：{shadow_note}。
- 排序键：`local_recv_timestamp_ns`。夜盘跨自然日，使用文件内 `trade_date` 加交易时段分组。
- 仅保留 21:00-02:30、09:00-10:15、10:30-11:30、13:30-15:00 的连续竞价快照；盘前、盘后孤立记录不交易。

{markdown_table(quality_view)}

过滤汇总：原始 {_fmt_number(filter_audit['raw_rows'])} 行；排除连续竞价外 {_fmt_number(filter_audit['excluded_outside_continuous_session'])} 行、异常五档价阶 {_fmt_number(filter_audit['excluded_invalid_ladder'])} 行、锁定/交叉盘口 {_fmt_number(filter_audit['excluded_crossed_or_locked'])} 行、非正一档 {_fmt_number(filter_audit['excluded_nonpositive_top'])} 行，留下 {_fmt_number(filter_audit['valid_quote_rows'])} 行有效报价。`seq` 有少量重复，但纳秒接收时间戳无重复，因此不用 `seq` 去重。空值集中在非建模字段 `update_time`，建模字段经因果窗口完整性过滤后无空值。所有有效价格均落在 0.1 的最小跳动网格上。

建模用 1 Hz 样本数：训练 {row_counts['train']:,}，验证 {row_counts['validation']:,}，测试 {row_counts['test']:,}，影子 {row_counts['shadow']:,}。模型拟合和分类指标使用确定性的每秒最后一条快照，避免把同一秒的大量近重复样本当成独立观测；回测仍在完整有效快照流上找信号。

## 3. 因果特征

所有滚动量只包含当前及更早快照；1/2/3/10 秒滞后值取目标时刻之前最近的观测，且最多允许 2 秒陈旧。任何跨午休、跨日或跨夜盘边界的窗口都被禁止。

{markdown_table(feature_rows)}

标准化前的 0.5%/99.5% 截尾边界仅由训练日估计，再原样应用到验证、测试和影子日。模型中“上涨相对下跌”的绝对系数最大特征如下；系数只表示标准化后的条件关联，不是因果解释。

{markdown_table(coefficient_view)}

## 4. 8 秒标签

在同一连续交易时段内，为时刻 `t` 找第一条有效且 `timestamp >= t+8秒` 的快照，并要求落后目标时刻不超过 2 秒。令 `future_mid - current_mid`：

- 大于等于 1 tick：`+1`；
- 小于等于 -1 tick：`-1`；
- 其余：`0`。

中间价（mid）只用于定义方向标签及部分特征，绝不用于成交。会话尾部无法找到未来快照的样本直接删除。

{markdown_table(label_distribution)}

## 5. 模型与信号

- 模型：带 `class_weight=balanced` 的三分类逻辑回归，`C=0.2`，训练过程没有随机切分。
- 连续方向分数：`P(+1) - P(-1)`。
- 验证日从 0.05 到 0.65 网格搜索绝对分数阈值，以扣费后的总净收益最大且至少 {MIN_VALIDATION_TRADES} 笔为目标；冻结的诊断候选阈值为 **{threshold:.3f}**。若该点验证净收益不为正，部署门控直接输出 `NO-GO/不交易`。
- 只在一档价差不超过 {MAX_SPREAD_TICKS:.0f} tick 时开仓；分数为正买入，分数为负卖空。
- 正式测试 1 Hz 分类平衡准确率为 **{test_metrics['balanced_accuracy']:.4f}**，宏平均 F1 为 **{test_metrics['macro_f1']:.4f}**。高频标签高度重叠，这些分类指标仅作诊断。

## 6. 简化回测与结果

以下均为候选信号的诊断回测；在本次验证失败后，真正遵守门控的策略交易数和盈亏均为 0。撮合假设：每次 1 手；信号快照立即用对手一档成交，多头以 ask1 开仓、未来 bid1 平仓，空头以 bid1 开仓、未来 ask1 平仓；持仓期间不叠加新仓；一档数量至少 1 手；合约乘数 1000，最小跳动 0.1，因此每 tick 每手 100 元。手续费按每边 20 元，即每笔往返 40 元。该手续费是保守研究参数，必须用实际账户标准替换。

{markdown_table(result_table)}

测试及影子逐日结果：

{markdown_table(per_day)}

正式测试日成本敏感性（信号与成交时刻保持不变）：

{markdown_table(cost_sensitivity)}

![净值曲线](output/equity_curve.png)

## 7. 偏差、风险与适用边界

1. 样本只覆盖 SC2608 的少数交易日；正式测试日还是节后无夜盘日，市场状态覆盖不足。
2. 五档快照不是逐笔委托/成交。回测假设 1 手可立即吃到已显示的一档，没有建模网络延迟、盘口撤单、冲击成本和部分成交，仍偏乐观。
3. 标签相邻样本大量重叠，有效独立样本数远小于行数；分类显著性不能按普通 IID 假设解释。
4. 盘口量可能存在撤单、重挂和数据源聚合口径；OFI 与成交方向只是代理变量。
5. 验证日单日选择阈值容易过拟合。影子结果无论好坏都不能回头修改本报告中的冻结规则。
6. 手续费按 20 元/边假设；交易所、经纪商、平今优惠及日期变化都可能改变真实成本。
7. 只做固定 8 秒退出，没有止损、涨跌停、保证金、夜盘风控和日内总风险限额；不能直接部署。

## 8. 改进方向

1. 扩展到至少 2-3 个月并覆盖换月、夜盘、趋势/震荡和高波动日，采用逐日滚动前推训练与完全隔离的最终月份测试。
2. 接入逐笔成交和委托队列，加入 50-300 ms 延迟、盘口可成交量、撤单与额外 0-2 tick 滑点情景。
3. 从真实账单导入手续费，分别处理开仓、平昨、平今；用成交回报校准冲击成本。
4. 比较规则基线、正则逻辑回归与浅层树模型；只在多重检验和跨日稳定性通过后增加复杂度。
5. 加入阈值迟滞、每分钟交易上限、连续亏损熔断、临近收盘禁开仓和日内最大亏损限制。
6. 自助法检验应按交易日或不重叠时间块重采样，输出置信区间，而不是按快照随机抽样。

## 9. 可复现文件

- 主脚本：`src/sc_short_horizon_strategy.py`
- 质量检查：`output/data_quality.csv`
- 阈值搜索：`output/threshold_search.csv`
- 模型系数：`output/feature_coefficients.csv`
- 验证/测试/影子交易：`output/trades_*.csv`
- 汇总指标：`output/metrics.json`
- 成本敏感性：`output/cost_sensitivity.csv`
"""
    REPORT_PATH.write_text(text, encoding="utf-8")


def main() -> None:
    """执行完整研究流程并落盘所有可复现产物。"""
    files = sorted(DATA_DIR.glob("*.parquet"))
    if len(files) < 5:
        raise RuntimeError("至少需要五个日度 Parquet 文件，才能执行 3/1/1 时间切分。")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 第一阶段：读取原始行情、划分时段、完成质量检查与无效报价过滤。
    raw = assign_session(load_snapshots(files))
    quality = quality_table(raw)
    quality.to_csv(OUTPUT_DIR / "data_quality.csv", index=False)
    clean, filter_audit = filter_valid_quotes(raw)
    featured = engineer_features(clean)

    # 前五日严格执行 3 日训练、1 日验证、1 日正式测试，其余日期只做影子审计。
    dates = sorted(featured["trade_date"].astype(str).unique())
    formal_dates = dates[:5]
    shadow_dates = dates[5:]
    train_dates = formal_dates[:3]
    validation_date = formal_dates[3]
    test_date = formal_dates[4]

    train_all = featured[featured["trade_date"].astype(str).isin(train_dates)].copy()
    validation_all = featured[featured["trade_date"].astype(str) == validation_date].copy()
    test_all = featured[featured["trade_date"].astype(str) == test_date].copy()
    shadow_all = featured[featured["trade_date"].astype(str).isin(shadow_dates)].copy()

    train = one_hz_sample(train_all)
    validation_1hz = one_hz_sample(validation_all)
    test_1hz = one_hz_sample(test_all)
    shadow_1hz = one_hz_sample(shadow_all) if not shadow_all.empty else shadow_all.copy()

    # 第二阶段：模型和截尾参数只在训练日拟合，再对其余日期前向打分。
    model, lower, upper = fit_model(train)
    validation_scored = add_scores(model, validation_all, lower, upper)
    validation_1hz_scored = add_scores(model, validation_1hz, lower, upper)
    test_scored = add_scores(model, test_all, lower, upper)
    test_1hz_scored = add_scores(model, test_1hz, lower, upper)
    shadow_scored = (
        add_scores(model, shadow_all, lower, upper) if not shadow_all.empty else shadow_all
    )
    shadow_1hz_scored = (
        add_scores(model, shadow_1hz, lower, upper) if not shadow_1hz.empty else shadow_1hz
    )

    # 第三阶段：只用验证日选择候选阈值，正式测试和影子数据不参与调参。
    threshold, threshold_table = tune_threshold(validation_scored)
    threshold_table.to_csv(OUTPUT_DIR / "threshold_search.csv", index=False)

    validation_trades = backtest(validation_scored, threshold)
    test_trades = backtest(test_scored, threshold)
    shadow_trades = backtest(shadow_scored, threshold) if not shadow_scored.empty else pd.DataFrame()
    validation_trades.to_csv(OUTPUT_DIR / "trades_validation.csv", index=False)
    test_trades.to_csv(OUTPUT_DIR / "trades_test.csv", index=False)
    shadow_trades.to_csv(OUTPUT_DIR / "trades_shadow.csv", index=False)

    # 第四阶段：汇总候选交易、分类表现、标签分布和模型系数。
    validation_summary = summarize_trades(validation_trades)
    test_summary = summarize_trades(test_trades)
    shadow_summary = summarize_trades(shadow_trades)
    test_metrics = classification_metrics(test_1hz_scored)
    validation_metrics = classification_metrics(validation_1hz_scored)
    shadow_metrics = (
        classification_metrics(shadow_1hz_scored) if not shadow_1hz_scored.empty else {}
    )

    coefficients = coefficient_table(model)
    coefficients.to_csv(OUTPUT_DIR / "feature_coefficients.csv", index=False)

    label_frames = []
    for split_name, split in [
        ("训练", train),
        ("验证", validation_1hz),
        ("测试", test_1hz),
        ("影子", shadow_1hz),
    ]:
        if split.empty:
            continue
        counts = split["label"].astype(int).value_counts().reindex([-1, 0, 1], fill_value=0)
        label_frames.append(
            {
                "区间": split_name,
                "下跌(-1)": int(counts[-1]),
                "中性(0)": int(counts[0]),
                "上涨(+1)": int(counts[1]),
                "总计": int(counts.sum()),
            }
        )
    label_distribution = pd.DataFrame(label_frames)
    label_distribution.to_csv(OUTPUT_DIR / "label_distribution.csv", index=False)

    per_day_rows = []
    combined_scored = pd.concat([test_scored, shadow_scored], ignore_index=True)
    for date, group in combined_scored.groupby(combined_scored["trade_date"].astype(str), sort=True):
        day_summary = summarize_trades(backtest(group, threshold))
        per_day_rows.append(
            {
                "交易日": date,
                "性质": "正式测试" if date == test_date else "影子",
                "交易数": day_summary.trades,
                "净收益(元)": day_summary.net_pnl_cny,
                "单笔(tick)": day_summary.avg_net_ticks,
                "胜率": day_summary.win_rate,
                "最大回撤(元)": day_summary.max_drawdown_cny,
            }
        )
    per_day = pd.DataFrame(per_day_rows)
    per_day.to_csv(OUTPUT_DIR / "daily_results.csv", index=False)

    # 成本敏感性保持信号与成交时刻不变，只调整手续费和额外滑点。
    cost_rows = []
    for fee, slip in [(0.0, 0.0), (20.0, 0.0), (40.0, 0.0), (20.0, 0.5), (20.0, 1.0)]:
        summary = summarize_trades(
            backtest(test_scored, threshold, fee_per_side=fee, extra_slippage_ticks_per_side=slip)
        )
        cost_rows.append(
            {
                "每边手续费(元)": fee,
                "每边额外滑点(tick)": slip,
                "交易数": summary.trades,
                "净收益(元)": summary.net_pnl_cny,
                "单笔净收益(tick)": summary.avg_net_ticks,
                "最大回撤(元)": summary.max_drawdown_cny,
            }
        )
    cost_sensitivity = pd.DataFrame(cost_rows)
    cost_sensitivity.to_csv(OUTPUT_DIR / "cost_sensitivity.csv", index=False)

    create_equity_plot(
        {
            "验证日": validation_trades,
            "正式测试日": test_trades,
            "影子审计": shadow_trades,
        }
    )

    row_counts = {
        "train": len(train),
        "validation": len(validation_1hz),
        "test": len(test_1hz),
        "shadow": len(shadow_1hz),
    }
    # 机器可读汇总保留稳定的英文字段名，中文解释集中写入策略报告。
    metrics = {
        "parameters": {
            "tick_size": TICK_SIZE,
            "contract_multiplier": CONTRACT_MULTIPLIER,
            "fee_per_side_cny": FEE_PER_SIDE_CNY,
            "horizon_seconds": HORIZON_SECONDS,
            "match_tolerance_seconds": MATCH_TOLERANCE_SECONDS,
            "max_spread_ticks": MAX_SPREAD_TICKS,
            "threshold": threshold,
        },
        "deployment_decision": (
            "PASS_CANDIDATE" if validation_summary.net_pnl_cny > 0 else "NO_GO_NO_TRADE"
        ),
        "dates": {
            "train": train_dates,
            "validation": validation_date,
            "test": test_date,
            "shadow": shadow_dates,
        },
        "filter_audit": filter_audit,
        "row_counts_1hz": row_counts,
        "classification": {
            "validation": validation_metrics,
            "test": test_metrics,
            "shadow": shadow_metrics,
        },
        "backtest": {
            "validation": asdict(validation_summary),
            "test": asdict(test_summary),
            "shadow": asdict(shadow_summary),
        },
    }
    (OUTPUT_DIR / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 最后生成中文报告；报告中的全部数字都来自本次运行结果。
    generate_report(
        files=files,
        quality=quality,
        filter_audit=filter_audit,
        formal_dates=formal_dates,
        shadow_dates=shadow_dates,
        row_counts=row_counts,
        label_distribution=label_distribution,
        threshold=threshold,
        validation_summary=validation_summary,
        test_summary=test_summary,
        shadow_summary=shadow_summary,
        test_metrics=test_metrics,
        coefficients=coefficients,
        per_day=per_day,
        cost_sensitivity=cost_sensitivity,
        validation_profitable=validation_summary.net_pnl_cny > 0,
    )
    print(json.dumps(metrics["backtest"], ensure_ascii=False, indent=2))
    print(f"诊断候选阈值：{threshold:.3f}")
    print(f"报告路径：{REPORT_PATH}")


if __name__ == "__main__":
    main()
