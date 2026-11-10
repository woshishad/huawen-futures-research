"""保留一分钟或两分钟内每条有效快照，不用统计量替代历史截面。"""

from common14 import *
from sc_data_research import read_raw, prepare_stream

PRICE = ["last_price", "pre_settlement_price", "pre_close_price", "open_price",
         "highest_price", "lowest_price", "upper_limit_price", "lower_limit_price"]
PRICE += [f"{side}_price{i}" for side in ("bid", "ask") for i in range(1, 6)]
DEPTH = [f"{side}_volume{i}" for side in ("bid", "ask") for i in range(1, 6)]
LEVEL = ["trade_volume", "trade_balance", "open_interest", "pre_open_interest"]
RAW = PRICE + DEPTH + LEVEL
CHANNELS = RAW + ["age_seconds", "gap_seconds", "market_offset_ms", "market_clock_missing", "present"]
# 容量在计划中冻结，超限拒绝该次预测，绝不静默截掉更早快照。
CAPACITY = {0: 1, 60: 128, 120: 256}


def indexed_stream(stream):
    """任何异常、断流、累计计数回退和时段变换都中断连续历史。"""
    d = stream.copy().reset_index(drop=True)
    valid = d.feature_valid & d.session_name.ne("非连续竞价")
    reset = (~valid | ~valid.shift(fill_value=False) | d.session_id.ne(d.session_id.shift()) |
             d.ts_ns.diff().gt(5_000_000_000) | d.trade_volume.diff().lt(0) | d.trade_balance.diff().lt(0))
    d["block_id"] = reset.cumsum()
    d = d[valid].copy().reset_index(drop=True)
    d["block_start"] = d.groupby("block_id", sort=False).ts_ns.transform("min")
    d["gap_seconds"] = d.groupby("block_id", sort=False).ts_ns.diff().fillna(0) / 1e9
    # 缺失交易所时钟只留缺失标记；不把落库时钟引入决策特征。
    d["market_offset_ms"] = d.clock_offset_ms.fillna(0)
    keep = ["ts_ns", "trade_date", "session_id", "block_id", "block_start", "gap_seconds",
            "market_offset_ms", "market_clock_missing"] + RAW
    return d[keep]


def window_index(stream, decision_ns, seconds):
    """以真实接收时间搜索闭区间[t-W,t]，不把固定行数误当秒数。"""
    times = stream.ts_ns.to_numpy(np.int64)
    t = np.asarray(decision_ns, dtype=np.int64)
    end = np.searchsorted(times, t, side="left")
    assert (end < len(times)).all() and np.array_equal(times[end], t)
    start = np.searchsorted(times, t - int(seconds * 1e9), side="left")
    block_start = stream.block_start.to_numpy(np.int64)[end]
    start = np.maximum(start, np.searchsorted(times, block_start, side="left"))
    count = end - start + 1
    ready = (t - block_start >= int(seconds * 1e9)) & (count <= CAPACITY[seconds])
    return start, end, count, ready


class MatrixBuilder:
    """按需展开小批矩阵，避免把全部相互重叠窗口同时放入内存。"""

    def __init__(self, stream, data):
        self.stream, self.data = stream, data
        self.values = stream[RAW].to_numpy(np.float64)
        self.times = stream.ts_ns.to_numpy(np.int64)
        self.extra = stream[["gap_seconds", "market_offset_ms", "market_clock_missing"]].to_numpy(np.float32)
        self.names = current_features()
        self.context = data[self.names].to_numpy(np.float32)
        assert np.isfinite(self.context).all()
        self.indices = {sec: window_index(stream, data.ts_ns, sec) for sec in CAPACITY}

    def feature_names(self, seconds):
        """lag0为当前截面，较大lag为更早截面；age给出各条真实时间距离。"""
        sequence = [f"lag{lag}_{name}" for lag in range(CAPACITY[seconds]) for name in CHANNELS]
        return sequence + ["anchor_mid", "anchor_volume", "anchor_balance", "anchor_oi"] + self.names

    def matrix(self, rows, seconds):
        """每个窗口完整展开；只有左侧不存在的填充位为零并标present=0。"""
        rows = np.asarray(rows, dtype=np.int64)
        begin, end, _, ready = self.indices[seconds]
        assert ready[rows].all(), "历史不足或容量超限，不能截短窗口继续预测"
        capacity, channels = CAPACITY[seconds], len(CHANNELS)
        result = np.empty((len(rows), capacity * channels + 4 + len(self.names)), dtype=np.float32)
        for offset in range(0, len(rows), 512):
            r = rows[offset:offset + 512]
            e = end[r]
            ix = e[:, None] - np.arange(capacity)[None, :]
            present = ix >= begin[r, None]
            safe = np.maximum(ix, 0)
            a = self.values[safe].copy()
            now = self.values[e]
            mid = (now[:, RAW.index("bid_price1")] + now[:, RAW.index("ask_price1")]) / 2
            # 相对当前已知锚点平移，保留每个历史值；不裁剪、不做窗口聚合。
            a[:, :, :len(PRICE)] = (a[:, :, :len(PRICE)] - mid[:, None, None]) / TICK
            for name in LEVEL:
                j = RAW.index(name)
                anchor = now[:, RAW.index("open_interest")] if name == "pre_open_interest" else now[:, j]
                a[:, :, j] -= anchor[:, None]
                if name == "trade_balance":
                    a[:, :, j] /= 1000
            z = np.zeros((len(r), capacity, channels), dtype=np.float32)
            z[:, :, :len(RAW)] = a
            z[:, :, len(RAW)] = (self.times[e, None] - self.times[safe]) / 1e9
            z[:, :, len(RAW) + 1:len(RAW) + 4] = self.extra[safe]
            z[:, :, -1] = present
            z[~present] = 0
            anchors = np.column_stack([mid, now[:, RAW.index("trade_volume")],
                                       now[:, RAW.index("trade_balance")] / 1000, now[:, RAW.index("open_interest")]])
            result[offset:offset + len(r)] = np.column_stack([z.reshape(len(r), -1), anchors, self.context[r]])
        assert np.isfinite(result).all()
        return result


def training_rows(data, labels, ready, days, next_ns, stride_seconds=2):
    """只稀疏训练决策锚点以控制重叠；每个被选锚点的历史快照一条不少。"""
    last_exit = labels[["exit_long", "exit_short"]].max(axis=1).fillna(0).to_numpy(np.int64)
    keep = data.trade_date.isin(days).to_numpy() & ready & eligible(data).to_numpy()
    keep &= np.isfinite(labels[["net_long", "net_short"]]).all(axis=1).to_numpy()
    keep &= (data.ts_ns.to_numpy() + 10_000_000_000 < next_ns) & (last_exit < next_ns)
    # 先按历史已知时钟取锚点，再读对应标签；不用盈利标签保留稀有样本。
    candidates = data.loc[keep, ["session_id", "ts_ns"]].copy()
    candidates["clock_bucket"] = candidates.ts_ns // int(stride_seconds * 1e9)
    return candidates.drop_duplicates(["session_id", "clock_bucket"], keep="first").index.to_numpy()


def prepare():
    """先审计窗口覆盖率和维度，标签不参与窗口可用性判定。"""
    OUT.mkdir(exist_ok=True)
    stream = indexed_stream(prepare_stream(read_raw()))
    stream.to_parquet(OUT / "stream.parquet", index=False)
    data = load_data()
    records = []
    for sec in (60, 120):
        _, _, count, ready = window_index(stream, data.ts_ns, sec)
        for day in DATES:
            mask = data.trade_date.eq(day).to_numpy()
            records.append(dict(date=day, seconds=sec, decision_rows=int(mask.sum()),
                                complete_rows=int((ready & mask).sum()), max_snapshots=int(count[mask].max()),
                                median_snapshots=float(np.median(count[mask])),
                                overflow_rows=int(((count > CAPACITY[sec]) & mask).sum())))
    csv(OUT / "完整窗口覆盖.csv", pd.DataFrame(records))
    info = dict(channels=CHANNELS, channels_per_snapshot=len(CHANNELS), capacities=CAPACITY,
                current_context_features=current_features(), raw_fields=RAW, input_rows=len(stream),
                excluded="盘后close/settlement、落库时间、序号、常量标识和全零无信息字段不入模",
                dimensions={str(s): CAPACITY[s] * len(CHANNELS) + 4 + len(current_features()) for s in CAPACITY},
                stream_hash=digest(OUT / "stream.parquet"), independent_unseen=False)
    dump(OUT / "prepared.json", info)
    print(pd.DataFrame(records).to_string(index=False), flush=True)
    print(info["dimensions"], flush=True)


if __name__ == "__main__":
    prepare()
