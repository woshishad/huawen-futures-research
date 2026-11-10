"""第二版研究的数据入口：字段审计、时钟核查和逐日逐时段形态分析。"""

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output_v2"
TICK = 0.1
MULTIPLIER = 1000
FEE = 20.0


def chinese_plot_style():
    """加载本机可用中文字体；设置必须在应用绘图样式之后执行。"""
    plt.style.use("seaborn-v0_8-whitegrid")
    for path in ["/mnt/c/Windows/Fonts/msyh.ttc", "/mnt/c/Windows/Fonts/simhei.ttf"]:
        if Path(path).exists():
            font_manager.fontManager.addfont(path)
            plt.rcParams["font.sans-serif"] = [font_manager.FontProperties(fname=path).get_name()]
            break
    plt.rcParams["axes.unicode_minus"] = False


def md_table(frame):
    """将表格转为 Markdown，统一保留四位小数。"""
    header = "| " + " | ".join(map(str, frame.columns)) + " |\n"
    header += "| " + " | ".join(["---"] * len(frame.columns)) + " |\n"
    rows = []
    for row in frame.itertuples(index=False, name=None):
        rows.append("| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in row) + " |")
    return header + "\n".join(rows)


def read_raw():
    """读取原始文件，不依赖标签或收益过滤任何记录。"""
    files = sorted((ROOT / "sc(1)").glob("*.parquet"))
    frames = []
    for file in files:
        g = pd.read_parquet(file)
        g["source_file"] = file.name
        frames.append(g)
    return pd.concat(frames, ignore_index=True)


def prepare_stream(raw):
    """建立保留异常记录的报价流，同时标记特征和成交各自可用的记录。

    时段依据行情携带的 action_day/update_time，事件先后依据接收时间。
    异常记录不凭空修复：五档异常不能生成特征，但有效一档仍可供退出撮合。
    """
    d = raw.sort_values("local_recv_timestamp_ns", kind="stable").reset_index(drop=True).copy()
    d["ts_ns"] = d.local_recv_timestamp_ns.astype("int64")
    d["receive_time"] = pd.to_datetime(d.ts_ns, unit="ns", utc=True).dt.tz_convert("Asia/Shanghai")
    parsed_market = pd.to_datetime(d.action_day + " " + d.update_time, errors="coerce").dt.tz_localize("Asia/Shanghai")
    d["market_clock_missing"] = parsed_market.isna()
    # 本数据4条缺失均发生于午夜。只为判定时段回退到当前接收时间，不使用后续行情补值。
    # 原始行情时间缺失标志保留，时钟偏移统计仍只使用真正有行情时钟的记录。
    market = parsed_market.fillna(d.receive_time)
    d["market_time"] = market
    sec = market.dt.hour * 3600 + market.dt.minute * 60 + market.dt.second + market.dt.microsecond / 1e6
    conditions = [(sec >= 75600) | (sec <= 9000.5),
                  (sec >= 32400) & (sec <= 36900.5),
                  (sec >= 37800) & (sec <= 41400.5),
                  (sec >= 48600) & (sec <= 54000.5)]
    d["session_name"] = np.select(conditions, ["夜盘", "早盘一", "早盘二", "午盘"], default="非连续竞价")
    d["session_id"] = d.trade_date + "_" + d.session_name
    close_sec = np.select(conditions, [9000, 36900, 41400, 54000], default=0)
    close = market.dt.normalize() + pd.to_timedelta(close_sec, unit="s")
    close += pd.to_timedelta((sec >= 75600).astype(int), unit="D")
    # 收盘时刻来自固定交易时段，不从未来最后一条快照反推。
    d["close_ns"] = close.astype("int64")
    bp = d[[f"bid_price{i}" for i in range(1, 6)]].to_numpy(float)
    ap = d[[f"ask_price{i}" for i in range(1, 6)]].to_numpy(float)
    depth = d[[f"{s}_volume{i}" for s in ["bid", "ask"] for i in range(1, 6)]].to_numpy(float)
    prices = np.c_[bp, ap]
    finite = np.isfinite(prices).all(1) & np.isfinite(depth).all(1)
    grid = (np.abs(prices / TICK - np.rint(prices / TICK)) < 1e-6).all(1)
    bounds = ((prices >= d.lower_limit_price.to_numpy()[:, None] - 1e-6) &
              (prices <= d.upper_limit_price.to_numpy()[:, None] + 1e-6)).all(1)
    ladder = (np.diff(bp, axis=1) < 0).all(1) & (np.diff(ap, axis=1) > 0).all(1)
    top = np.c_[bp[:, 0], ap[:, 0], depth[:, 0], depth[:, 5]]
    d["top_valid"] = np.isfinite(top).all(1) & (top > 0).all(1) & (ap[:, 0] > bp[:, 0])
    d["top_valid"] &= (np.abs(top[:, :2] / TICK - np.rint(top[:, :2] / TICK)) < 1e-6).all(1)
    d["top_valid"] &= ((top[:, :2] >= d.lower_limit_price.to_numpy()[:, None]-1e-6) &
                       (top[:, :2] <= d.upper_limit_price.to_numpy()[:, None]+1e-6)).all(1)
    counters = d[["trade_volume", "trade_balance", "open_interest", "last_price"]].to_numpy(float)
    counter_ok = np.isfinite(counters).all(1) & (counters >= 0).all(1)
    d["feature_valid"] = finite & grid & bounds & ladder & (prices > 0).all(1) & (depth > 0).all(1) & counter_ok & d.top_valid
    d["ladder_invalid"] = ~ladder
    d["spread_ticks"] = np.round((ap[:, 0] - bp[:, 0]) / TICK, 6)
    d["mid"] = (ap[:, 0] + bp[:, 0]) / 2
    d["clock_offset_ms"] = (d.receive_time - parsed_market).dt.total_seconds() * 1000
    d["persist_delay_ms"] = (d.persist_timestamp_ns - d.ts_ns) / 1e6
    d["duplicate_receive"] = d.duplicated(["instrument_id", "ts_ns"])
    d.loc[d.duplicate_receive, ["top_valid", "feature_valid"]] = False
    return d


def run_eda(raw, stream):
    """生成字段、质量、逐时段分布和可视化；不以测试日收益选择因子。"""
    OUT.mkdir(exist_ok=True)
    source_cols = [c for c in raw if c != "source_file"]
    schema = pd.DataFrame([{
        "字段": c, "类型": str(raw[c].dtype), "空值数": int(raw[c].isna().sum()),
        "唯一值数": int(raw[c].nunique(dropna=False)),
        "全为零": bool((raw[c] == 0).all()),
        "处理": "不入模：常量" if raw[c].nunique(dropna=False) <= 1 else "按字段口径审查",
    } for c in source_cols])
    schema.to_csv(OUT / "字段结构.csv", index=False, encoding="utf-8-sig")
    daily, sessions = [], []
    active = stream[stream.session_name != "非连续竞价"]
    for date, g in stream.groupby("trade_date", sort=True):
        v = g[g.feature_valid & (g.session_name != "非连续竞价")]
        daily.append({"交易日": date, "原始行数": len(g), "有效五档": len(v),
                      "非连续竞价": int((g.session_name == "非连续竞价").sum()),
                      "异常价阶": int(g.ladder_invalid.sum()), "一档无效": int((~g.top_valid).sum()),
                      "重复序号": int(g.seq.duplicated().sum()), "重复接收时刻": int(g.duplicate_receive.sum()),
                      "中位价差tick": v.spread_ticks.median(), "中位价格": v.mid.median(),
                      "价格最小": v.mid.min(), "价格最大": v.mid.max()})
    for sid, g in active.groupby("session_id", sort=True):
        dt = g.ts_ns.diff() / 1e9
        dv = g.trade_volume.diff()
        db = g.trade_balance.diff()
        v = g[g.feature_valid]
        # 区间成交均价仅用于核查成交额/手数/乘数口径。
        implied = db[dv > 0] / dv[dv > 0] / MULTIPLIER
        sessions.append({"时段": sid, "行数": len(g), "首条接收": str(g.receive_time.iloc[0]),
                         "末条接收": str(g.receive_time.iloc[-1]), "间隔中位秒": dt.median(),
                         "间隔99分位秒": dt.quantile(.99), "大于5秒间隔": int((dt > 5).sum()),
                         "无新增成交比例": float((dv.iloc[1:] == 0).mean()),
                         "累计成交量回退": int((dv < 0).sum()), "累计成交额回退": int((db < 0).sum()),
                         "新增成交手数": float(dv.clip(lower=0).sum()),
                         "一档总深度中位": float((v.bid_volume1 + v.ask_volume1).median()),
                         "价差99分位tick": v.spread_ticks.quantile(.99),
                         "区间成交均价中位": implied.median(),
                         "持仓变化": int(g.open_interest.iloc[-1] - g.open_interest.iloc[0])})
    daily = pd.DataFrame(daily)
    sessions = pd.DataFrame(sessions)
    daily.to_csv(OUT / "逐日数据质量.csv", index=False, encoding="utf-8-sig")
    sessions.to_csv(OUT / "逐时段数据形态.csv", index=False, encoding="utf-8-sig")
    clock = active.clock_offset_ms.dropna()
    summary = {"rows": len(raw), "columns": len(source_cols), "constant_columns": schema.loc[schema.唯一值数 == 1, "字段"].tolist(),
               "zero_columns": schema.loc[schema.全为零, "字段"].tolist(),
               "source_nulls": raw.isna().sum()[lambda x: x > 0].to_dict(),
               "clock_offset_ms": clock.quantile([0, .01, .5, .99, 1]).to_dict(),
               "clock_negative_over_10ms": int((clock < -10).sum()),
               "missing_market_clock_rows": int(stream.market_clock_missing.sum()),
               "missing_clock_receive_times": stream.loc[stream.market_clock_missing, "receive_time"].astype(str).tolist(),
               "active_rows": len(active), "valid_feature_rows": int(active.feature_valid.sum()),
               "gaps_over_5s": int(sessions["大于5秒间隔"].sum()),
               "counter_backsteps": int(sessions[["累计成交量回退", "累计成交额回退"]].sum().sum())}
    (OUT / "eda_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    chinese_plot_style()
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    for date, g in active[active.feature_valid].groupby("trade_date"):
        thin = g.iloc[::30]
        ax[0, 0].plot(np.arange(len(thin)) / max(len(thin) - 1, 1), thin.mid, label=date, linewidth=.8)
    ax[0, 0].set(title="逐日中间价形态（只作观察）", xlabel="日内样本进度", ylabel="价格")
    ax[0, 0].legend(fontsize=7)
    v = active[active.feature_valid]
    freq = v.spread_ticks.value_counts(normalize=True).sort_index().loc[:10]
    ax[0, 1].bar(freq.index, freq.values)
    ax[0, 1].set(title="买卖价差分布", xlabel="价差（跳）", ylabel="快照占比")
    interval = active.groupby("session_id").ts_ns.diff().dropna() / 1e9
    ax[1, 0].hist(interval.clip(upper=10), bins=50)
    ax[1, 0].set(title="时段内采样间隔（10 秒以上归末箱）", xlabel="秒", ylabel="频数", yscale="log")
    ax[1, 1].hist(clock, bins=80)
    ax[1, 1].set(title="接收时钟减行情时钟（含时钟误差）", xlabel="毫秒", ylabel="频数", yscale="log")
    fig.tight_layout()
    fig.savefig(OUT / "数据形态.png", dpi=150)
    plt.close(fig)
    report = f"""# 数据形态与结构研究

数据共 {len(raw):,} 行、{len(source_cols)} 个原始字段，7 个文件均为 SC2608。
本报告先检查字段口径和市场形态，模型实验尚不参与这些统计。

## 字段与时钟

全程常量 {len(summary['constant_columns'])} 列，其中全零 {len(summary['zero_columns'])} 列。
全零列：{', '.join(summary['zero_columns'])}。这些字段不能当作真实委托笔数或总深度使用。
`trade_volume`、`trade_balance` 是累计量；成交额差分除以成交手数差分及 1000 后与成交价量级吻合。
`open_interest` 是状态量。`seq` 在不同时段可能重复，但不是重复行情；不得直接删除。
`close_price` 和 `settlement_price` 盘后才可能更新，拒绝作为盘中特征。
4条 `update_time` 缺失全部发生在接收时间午夜00:00:00附近，符合时间字段零值转换异常的形态，
具体上游原因仍未核实。它们不是盘外报价：仅在判定时段时回退到当条接收时间，并保留缺失标志；
不凭借未来记录填充，也不把回退时钟纳入延迟分布。

接收时钟减行情时钟的中位数为 {clock.median():.2f} 毫秒，1% 分位 {clock.quantile(.01):.2f} 毫秒。
负偏移说明两个时钟并非完全同步，因此此差不能直接解释为网络延迟。
按接收时间建立信息可用顺序；按行情携带的自然日期和时间判定交易时段。

## 逐日质量与价格范围

{md_table(daily)}

时段内超过 5 秒的采样间隔共 {summary['gaps_over_5s']} 个；不能把“16 行”固定理解成“8 秒”。
累计成交量/额回退共 {summary['counter_backsteps']} 次。
06-22 文件只有日盘，其他日期含夜盘；训练和评估应分时段审视，不能假定分布相同。
异常五档包含相邻档同价与买档倒序，不能通过排序凭空重建真实深度。

![数据形态](output_v2/数据形态.png)

## 对后续实现的约束

1. 按单一时段及历史断流切分特征窗口，成交量从累计值做差分。
2. 保留完整报价事件流，分别标记可构造五档特征与可用一档撮合的记录。
3. 只用训练日评价因子和拟合预处理，按日向前验证；7 日均为已看过结果的回溯数据。
4. 未来 5/8/10 秒按时间检索；回测不得因事后缺少退出快照而预先删除开仓信号。
5. 市场状态偏移、报价间隔和大价差必须纳入结果解释，不能仅凭更多因子判定改进。
"""
    (ROOT / "数据研究报告.md").write_text(report, encoding="utf-8")
    return summary


if __name__ == "__main__":
    raw = read_raw()
    print(json.dumps(run_eda(raw, prepare_stream(raw)), ensure_ascii=False, indent=2))
