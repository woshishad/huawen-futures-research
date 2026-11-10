"""绘制逐交易日行情图，仅作数据展示，不改变任何实验和回测产物。"""

from pathlib import Path
import json

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import numpy as np
import pandas as pd

from sc_data_research import read_raw, prepare_stream, chinese_plot_style


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output_daily_charts"
COLORS = {"price": "#216c8a", "volume": "#52938b", "interest": "#925b88"}


def broken_line(times, values):
    """超过五秒未观察到报价时断线，避免把缺失区间画成连续观测。"""
    times = np.asarray(times, dtype=float)
    values = np.asarray(values, dtype=float)
    x, y = np.repeat(times, 2), np.repeat(values, 2)
    gaps = np.flatnonzero(np.diff(times) > 5/60)
    y[2*gaps+1] = np.nan
    return x, y


def segments(day):
    """时段内保留真实分钟比例，休市时段缩短为留白，不跨段连接。"""
    result, offset = [], 0.
    for sid, frame in day.groupby("session_id", sort=False):
        frame = frame.sort_values("ts_ns").copy()
        start, end = frame.receive_time.iloc[0], frame.receive_time.iloc[-1]
        duration = (int(frame.ts_ns.iloc[-1])-int(frame.ts_ns.iloc[0]))/60e9
        result.append(dict(id=sid, name=frame.session_name.iloc[0], data=frame,
                           start=start, end=end, offset=offset, duration=duration))
        offset += duration+14.
    return result


def time_axis(parts):
    """时间标签使用北京时间，夜盘长时段补充整点，短时段只显示首尾。"""
    positions, labels = [], []
    for part in parts:
        positions.append(part["offset"])
        labels.append(part["start"].strftime("%H:%M"))
        if part["duration"] > 180:
            candidates = pd.date_range(part["start"].ceil("2h"), part["end"].floor("2h"), freq="2h")
            for stamp in candidates:
                delta = (stamp-part["start"]).total_seconds()/60
                if 40 < delta < part["duration"]-40:
                    positions.append(part["offset"]+delta)
                    labels.append(stamp.strftime("%H:%M"))
        positions.append(part["offset"]+part["duration"])
        labels.append(part["end"].strftime("%H:%M"))
    return positions, labels


def decorate(ax, parts):
    """用浅灰背景区分时段，白色窄条代表被压缩的休市或无数据区间。"""
    for index, part in enumerate(parts):
        if index % 2 == 0:
            ax.axvspan(part["offset"], part["offset"]+part["duration"], color="#f0f3f4", zorder=0)
    ax.grid(axis="y", color="#dce0e2", linewidth=.6)
    ax.grid(axis="x", visible=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(-3, parts[-1]["offset"]+parts[-1]["duration"]+3)


def draw_day(day, summary, pdf):
    """价格画全部有效一档中间价，成交量按时段内累计量差分后分分钟汇总。"""
    parts = segments(day)
    fig, axes = plt.subplots(3, 1, figsize=(16, 8.8), sharex=True,
                             gridspec_kw={"height_ratios": [3.3, 1.1, 1.2]})
    fig.subplots_adjust(left=.07, right=.97, top=.81, bottom=.15, hspace=.16)
    date = summary["交易日"]
    fig.suptitle(f"SC2608  |  交易日 {date}", x=.07, ha="left", y=.965, fontsize=21, fontweight="bold")
    info = (f"首价 {summary['首价']:.2f}     末价 {summary['末价']:.2f}     "
            f"首尾变化 {summary['首尾变化']:+.2f} 元/桶 ({summary['首尾变化百分比']:+.2f}%)     "
            f"日内低/高 {summary['最低价']:.2f} / {summary['最高价']:.2f}")
    fig.text(.07, .911, info, fontsize=11.5, color="#34454b")
    subtitle = f"有效一档快照 {len(day):,} 条；价格为中间价，仅用于观察，不是实际成交价"
    if len(parts) == 3:
        subtitle += "；本文件未提供夜盘"
    fig.text(.07, .874, subtitle, fontsize=10, color="#5c6265")
    for part in parts:
        g = part["data"]
        x = part["offset"]+(g.ts_ns.to_numpy(np.int64)-int(g.ts_ns.iloc[0]))/60e9
        bx, by = broken_line(x, g.mid.to_numpy())
        axes[0].plot(bx, by, color=COLORS["price"], linewidth=.85)
        ix, iy = broken_line(x, g.open_interest.to_numpy()/10000)
        axes[2].plot(ix, iy, color=COLORS["interest"], linewidth=1.)
        # 每段第一条没有可比前值，不能把累计成交量当成当分钟成交量。
        delta = g.trade_volume.diff()
        assert not (delta.dropna() < 0).any(), "时段内累计成交量回退，需先检查数据"
        minutes = pd.Series(delta.to_numpy(), index=g.receive_time).resample("1min").sum(min_count=1).dropna()
        mx = part["offset"]+(minutes.index-part["start"]).total_seconds().to_numpy()/60+.5
        axes[1].bar(mx, minutes.to_numpy(), width=.86, color=COLORS["volume"], linewidth=0)
        center = part["offset"]+part["duration"]/2
        date_label = part["start"].strftime("%m-%d")
        if part["end"].date() != part["start"].date():
            date_label += " / "+part["end"].strftime("%m-%d")
        axes[0].text(center, 1.03, part["name"]+" · "+date_label,
                     transform=axes[0].get_xaxis_transform(), ha="center", fontsize=10, color="#34454b")
    axes[0].axhline(summary["首价"], color="#9b9b9b", linestyle="--", linewidth=.7)
    axes[0].scatter([0, parts[-1]["offset"]+parts[-1]["duration"]],
                    [summary["首价"], summary["末价"]], color=COLORS["price"], s=22, zorder=4)
    axes[0].set_ylabel("价格（元/桶）", fontsize=11)
    axes[1].set_ylabel("分钟成交量\n（手）", fontsize=10)
    axes[2].set_ylabel("持仓量\n（万手）", fontsize=10)
    for ax in axes:
        decorate(ax, parts)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5 if ax == axes[0] else 3))
        formatter = ScalarFormatter(useOffset=False)
        formatter.set_scientific(False)
        ax.yaxis.set_major_formatter(formatter)
        ax.tick_params(labelsize=9)
    ticks, labels = time_axis(parts)
    axes[2].set_xticks(ticks, labels, rotation=35, ha="right")
    axes[2].set_xlabel("北京时间；时段内按真实分钟比例，休市压缩为留白，各段不连线", fontsize=10, labelpad=8)
    fig.text(.07, .038, "灰虚线为当日首价。各图价格纵轴独立；分钟成交量仅汇总时段内已观察到的累计量增量。", fontsize=9, color="#666666")
    fig.text(.07, .016, "超过5秒的报价缺口断线；夜盘按交易日归属，时段标题另列实际自然日期。", fontsize=9, color="#666666")
    output = OUT/f"{date}_日内行情.png"
    fig.savefig(output, dpi=150, facecolor="white")
    pdf.savefig(fig, facecolor="white")
    plt.close(fig)
    return output


def overview(stream, summaries):
    """七日共用价格轴便于比较价格水平，缺失第八格不填造数据。"""
    fig, axes = plt.subplots(4, 2, figsize=(16, 13), sharey=True)
    fig.subplots_adjust(left=.065, right=.98, top=.925, bottom=.065, wspace=.13, hspace=.55)
    fig.suptitle("SC2608 · 七个交易日价格总览", x=.065, ha="left", y=.98, fontsize=22, fontweight="bold")
    fig.text(.065, .948, "各图共用价格纵轴；中间价只作观察；同日时段之间不连线，休市时间已压缩。", fontsize=11, color="#5c6265")
    for ax, summary in zip(axes.ravel(), summaries):
        d = stream[stream.trade_date == summary["交易日"]]
        parts = segments(d)
        for part in parts:
            g = part["data"]
            x = part["offset"]+(g.ts_ns.to_numpy(np.int64)-int(g.ts_ns.iloc[0]))/60e9
            ax.plot(*broken_line(x, g.mid), color=COLORS["price"], linewidth=.65)
        decorate(ax, parts)
        ax.set_title(f"{summary['交易日']}    {summary['首价']:.2f} → {summary['末价']:.2f}    ({summary['首尾变化']:+.2f})",
                     loc="left", fontsize=12, pad=8)
        ax.set_xticks([p["offset"]+p["duration"]/2 for p in parts], [p["name"] for p in parts])
        ax.set_ylabel("元/桶")
        ax.tick_params(labelsize=9)
    axes.ravel()[-1].set_visible(False)
    fig.text(.065, .02, "06-22仅提供日盘；夜盘归属交易日，不等同于自然日。逐日大图另含分钟成交量和持仓量。", fontsize=10, color="#666666")
    fig.savefig(OUT/"00_七日价格总览.png", dpi=150, facecolor="white")
    plt.close(fig)


def main():
    """读取原始行情绘图，只向独立展示目录写入文件，不启动模型训练。"""
    OUT.mkdir(exist_ok=True)
    chinese_plot_style()
    stream = prepare_stream(read_raw())
    active = stream[(stream.session_name != "非连续竞价") & stream.top_valid].sort_values("ts_ns").copy()
    assert active.ts_ns.is_unique and active.ts_ns.is_monotonic_increasing
    summaries, paths = [], []
    with PdfPages(OUT/"SC2608_七个交易日行情.pdf") as pdf:
        for date, day in active.groupby("trade_date", sort=True):
            first, last = float(day.mid.iloc[0]), float(day.mid.iloc[-1])
            summary = {"交易日": date, "有效一档快照": len(day), "首价": first, "末价": last,
                       "首尾变化": last-first, "首尾变化百分比": (last/first-1)*100,
                       "最低价": float(day.mid.min()), "最高价": float(day.mid.max()), "时段数": day.session_id.nunique()}
            summaries.append(summary)
            paths.append(draw_day(day, summary, pdf))
            print(f"已绘制 {date}，{len(day):,} 条快照", flush=True)
    overview(active, summaries)
    pd.DataFrame(summaries).to_csv(OUT/"逐日行情摘要.csv", index=False, encoding="utf-8-sig")
    lines = ["# SC2608 逐日行情图", "", "价格为有效一档中间价，仅作观察；不是成交价。夜盘按交易日归属。", "",
             "![七日价格总览](00_七日价格总览.png)", "", "[下载七日图册PDF](SC2608_七个交易日行情.pdf)", ""]
    for summary, path in zip(summaries, paths):
        lines += [f"## {summary['交易日']}", "", f"首价 {summary['首价']:.2f}，末价 {summary['末价']:.2f}，首尾变化 {summary['首尾变化']:+.2f} 元/桶。", "",
                  f"![{summary['交易日']}行情]({path.name})", ""]
    (OUT/"逐日行情图册.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT/"生成记录.json").write_text(json.dumps({"days": len(summaries), "quote_rows": len(active),
                                                "source": "sc(1)/*.parquet", "price": "有效一档中间价，仅用于观察",
                                                "training_performed": False, "historical_outputs_modified": False}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(pd.DataFrame(summaries).round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
