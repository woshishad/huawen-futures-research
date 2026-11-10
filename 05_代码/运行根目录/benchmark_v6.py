"""计算第六版与买入持有、完全不操作基准的绝对盈亏比较。"""

from pathlib import Path
import argparse

import joblib
import pandas as pd

from research_v6.fees import Fees
from research_v6.market import TICK, TICK_VALUE


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "output_v6"
DATES = ["2026-06-15", "2026-06-16", "2026-06-17", "2026-06-18", "2026-06-22", "2026-06-23", "2026-06-24"]


def hold_result(data, books, fees, days, slip_ticks=1):
    """期间首个有效卖一买入、末个有效买一卖出，保持一手不加仓。"""
    selected = data[data.trade_date.isin(days)]
    quotes = []
    for session_id in selected.session_id.drop_duplicates():
        quotes.append(books[session_id].sort_values("ts_ns"))
    quote = pd.concat(quotes, ignore_index=True).sort_values("ts_ns")
    first, last = quote.iloc[0], quote.iloc[-1]
    entry = float(first.ask_price1 + slip_ticks * TICK)
    exit_price = float(last.bid_price1 - slip_ticks * TICK)
    open_fee, close_fee = fees.round_trip(days[0], days[-1])
    # 报价差先换算成最小跳，再乘以每跳价值，避免把元/桶误当成每跳金额。
    gross = (exit_price - entry) / TICK * TICK_VALUE
    net = gross - open_fee - close_fee
    return {
        "阶段": "、".join(days),
        "首个时间": int(first.ts_ns),
        "最后时间": int(last.ts_ns),
        "方向": "买入持有多头",
        "手数": 1,
        "额外滑点跳": slip_ticks,
        "开仓价": entry,
        "平仓价": exit_price,
        "毛收益元": gross,
        "手续费元": open_fee + close_fee,
        "净收益元": net,
        "完全不操作净收益元": 0.0,
        "相对持有改善元": -net,
    }


def main():
    """保存可复核的基准表；不读取模型标签，也不启动训练。"""
    parser = argparse.ArgumentParser(description="第六版买入持有与空仓基准")
    parser.add_argument("--output", type=Path, default=DATA / "train" / "基准比较.csv")
    args = parser.parse_args()
    data = pd.read_parquet(DATA / "dataset.parquet", columns=["trade_date", "session_id", "ts_ns"])
    books = joblib.load(DATA / "books.joblib")
    fees = Fees()
    windows = {
        "18日检查": [DATES[3]],
        "后三日回溯": DATES[4:],
        "全数据窗口": DATES,
    }
    rows = []
    for name, days in windows.items():
        row = hold_result(data, books, fees, days, slip_ticks=1)
        row["阶段"] = name
        rows.append(row)
    result = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(result[["阶段", "净收益元", "完全不操作净收益元", "相对持有改善元"]].to_string(index=False))


if __name__ == "__main__":
    main()
