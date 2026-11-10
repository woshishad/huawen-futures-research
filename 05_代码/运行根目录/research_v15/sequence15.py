"""每条历史快照对应完整438因子向量，不以原始32字段或滚动摘要替代。"""

from common15 import *
from sequence14 import indexed_stream
from sc_data_research import prepare_stream, read_raw


def metadata(data, raw_stream):
    """缺任何历史快照的完整因子就中断窗口，禁止前填、回填或跳过缺行。"""
    assert data.ts_ns.is_unique and data.ts_ns.is_monotonic_increasing
    raw_index = pd.Index(raw_stream.ts_ns).get_indexer(data.ts_ns)
    assert (raw_index >= 0).all()
    raw_block = raw_stream.block_id.to_numpy()[raw_index]
    t = data.ts_ns.to_numpy(np.int64)
    reset = np.r_[True, (np.diff(raw_index) != 1) | (raw_block[1:] != raw_block[:-1])]
    starts = np.maximum.accumulate(np.where(reset, t, np.iinfo(np.int64).min))
    m = data[META].copy().reset_index(drop=True)
    m["raw_index"] = raw_index
    m["factor_block"] = np.cumsum(reset)
    m["factor_start_ns"] = starts
    m["gap_seconds"] = raw_stream.gap_seconds.to_numpy()[raw_index]
    return m


class FactorWindows:
    """因子矩阵按到达时间索引，按批生成固定宽度树输入。"""

    def __init__(self, data, values, names=None):
        self.data = data
        self.names = list(FEATURES if names is None else names)
        self.channels = self.names + ["age_seconds", "gap_seconds", "present"]
        self.values = values
        assert values.shape == (len(data), len(self.names))
        self.times = data.ts_ns.to_numpy(np.int64)
        assert pd.Index(self.times).is_unique and (np.diff(self.times) > 0).all()
        self.indices = {}
        for seconds in CAPACITY:
            earliest = np.maximum(self.times - int(seconds * 1e9), data.factor_start_ns.to_numpy(np.int64))
            begin = np.searchsorted(self.times, earliest, side="left")
            count = np.arange(len(data)) - begin + 1
            ready = ((self.times - data.factor_start_ns.to_numpy(np.int64) >= int(seconds * 1e9)) &
                     (count <= CAPACITY[seconds]))
            self.indices[seconds] = (begin, np.arange(len(data)), count, ready)

    def width(self, seconds):
        """所有因子每个位置出现一次，当前向量就是lag0，不额外重复追加。"""
        return CAPACITY[seconds] * len(self.channels)

    def matrix(self, rows, seconds):
        """矩阵每个历史位置逐值复制F(t_i)，仅增加真实年龄、间隔和有效标记。"""
        rows = np.asarray(rows, dtype=np.int64)
        begin, _, _, ready = self.indices[seconds]
        assert ready[rows].all(), "完整因子历史不足或窗口容量超限"
        # 限制批量而不是截短历史，调用方必须分批处理大样本集合。
        if len(rows) * self.width(seconds) * 4 > 512 * 1024**2:
            raise MemoryError("单批超过512MiB，请分批或使用磁盘映射，不能删因子/历史行")
        ix = rows[:, None] - np.arange(CAPACITY[seconds])[None, :]
        present = ix >= begin[rows, None]
        safe = np.maximum(ix, 0)
        z = np.zeros((len(rows), CAPACITY[seconds], len(self.channels)), dtype=np.float32)
        z[:, :, :len(self.names)] = self.values[safe]
        z[:, :, -3] = (self.times[rows, None] - self.times[safe]) / 1e9
        z[:, :, -2] = self.data.gap_seconds.to_numpy()[safe]
        z[:, :, -1] = present
        z[~present] = 0
        assert np.isfinite(z).all()
        return z.reshape(len(rows), -1)

    def batch_rows(self, seconds):
        """常规每批不超过64MiB，预留取数临时数组和训练库内存。"""
        return max(1, min(512, (64 * 1024**2) // (self.width(seconds) * 4)))


def load_builder():
    """只读映射，多个阶段复用基础因子而不复制十万列完整窗口。"""
    return FactorWindows(load_data(), np.load(OUT / "factors.npy", mmap_mode="r"))


def training_rows(data, labels, ready, days, next_ns, stride_seconds=8):
    """每8秒取一个训练起点；每个输入窗口仍包含逐快照全部因子。"""
    exits = labels[["exit_long", "exit_short"]].max(axis=1).fillna(0).to_numpy(np.int64)
    mask = data.trade_date.isin(days).to_numpy() & ready & eligible(data).to_numpy()
    mask &= np.isfinite(labels[["net_long", "net_short"]]).all(axis=1).to_numpy()
    mask &= (data.ts_ns.to_numpy() + 10_000_000_000 < next_ns) & (exits < next_ns)
    rows = data.loc[mask, ["ts_ns", "session_id"]].copy()
    rows["bucket"] = rows.ts_ns // int(stride_seconds * 1e9)
    return rows.drop_duplicates(["session_id", "bucket"], keep="first").index.to_numpy()


def cache_matrix(builder, rows, seconds, key):
    """磁盘保存完整展开矩阵；原子完成后才允许不同树模型复用。"""
    directory = OUT / "matrices"
    directory.mkdir(exist_ok=True)
    path, record = directory / f"{key}.npy", directory / f"{key}.json"
    rows = np.asarray(rows, np.int64)
    import hashlib
    identity = dict(rows_hash=hashlib.sha256(rows.tobytes()).hexdigest(), seconds=seconds,
                    shape=[len(rows), builder.width(seconds)], prepared_hash=digest(OUT / "prepared.json"))
    if record.exists():
        old = read(record)
        assert old["identity"] == identity
        assert digest(path) == old["matrix_hash"]
        return np.load(path, mmap_mode="r")
    temporary = path.with_suffix(".partial.npy")
    matrix = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32, shape=tuple(identity["shape"]))
    batch = builder.batch_rows(seconds)
    for start in range(0, len(rows), batch):
        matrix[start:start + batch] = builder.matrix(rows[start:start + batch], seconds)
    matrix.flush()
    del matrix
    temporary.replace(path)
    dump(record, dict(identity=identity, matrix_hash=digest(path)))
    return np.load(path, mmap_mode="r")


def prepare():
    """复用冻结的438因子历史，不重新定义因子，也不借当前时间重算过去值。"""
    OUT.mkdir(exist_ok=True)
    assert len(FEATURES) == 438 and len(set(FEATURES)) == 438
    assert not any(n.startswith(("target_", "future_", "net_")) for n in FEATURES)
    source = ROOT / "output_v13/data.parquet"
    d = pd.read_parquet(source, columns=list(dict.fromkeys(META + FEATURES)))
    stream = indexed_stream(prepare_stream(read_raw()))
    m = metadata(d, stream)
    m.to_parquet(OUT / "metadata.parquet", index=False)
    values = np.lib.format.open_memmap(OUT / "factors.npy", mode="w+", dtype=np.float32, shape=(len(d), len(FEATURES)))
    for start in range(0, len(d), 4096):
        block = d.iloc[start:start + 4096][FEATURES].to_numpy(np.float32)
        assert np.isfinite(block).all()
        values[start:start + len(block)] = block
    values.flush()
    b = FactorWindows(m, values)
    records, checks = [], []
    for seconds in (60, 120):
        begin, end, count, ready = b.indices[seconds]
        # 全部合格窗口中，因子行数必须等于原始有效行情行数，防止缺行被跳过。
        raw_count = m.raw_index.to_numpy()[end] - m.raw_index.to_numpy()[begin] + 1
        np.testing.assert_array_equal(count[ready], raw_count[ready])
        for day in DATES:
            mask = m.trade_date.eq(day).to_numpy()
            records.append(dict(date=day, seconds=seconds, rows=int(mask.sum()), complete_rows=int((mask & ready).sum()),
                                max_steps=int(count[mask].max()), overflow=int(((count > CAPACITY[seconds]) & mask).sum()),
                                factors_per_step=len(FEATURES), width=b.width(seconds)))
    for day in DATES:
        candidates = np.flatnonzero(m.trade_date.eq(day).to_numpy() & b.indices[120][3])
        row = int(candidates[len(candidates) // 2])
        prefix = FactorWindows(m.iloc[:row + 1].copy(), values[:row + 1])
        for seconds in CAPACITY:
            np.testing.assert_array_equal(b.matrix([row], seconds), prefix.matrix([row], seconds))
        checks.append(dict(day=day, cutoff_ns=int(m.ts_ns.iloc[row]), passed=True))
    csv(OUT / "完整因子窗口覆盖.csv", pd.DataFrame(records))
    labels = load_labels()
    estimates = []
    ready = b.indices[60][3] & b.indices[120][3]
    for days, valid, suffix in FOLDS:
        rows = training_rows(m, labels, ready, days, int(m.loc[m.trade_date.isin(valid), "ts_ns"].min()))
        for seconds in CAPACITY:
            estimates.append(dict(phase=suffix, seconds=seconds, train_rows=len(rows), width=b.width(seconds),
                                  matrix_gib=len(rows) * b.width(seconds) * 4 / 1024**3))
    csv(OUT / "训练资源估算.csv", pd.DataFrame(estimates))
    dump(OUT / "prepared.json", dict(features=FEATURES, factor_count=438, channels=CHANNELS, capacities=CAPACITY,
                                    dimensions={str(s): b.width(s) for s in CAPACITY}, prefix_checks=checks,
                                    common_rows=int(ready.sum()), total_rows=len(m), matrix_dtype="float32",
                                    factor_source_hash=digest(source), values_hash=digest(OUT / "factors.npy"),
                                    metadata_hash=digest(OUT / "metadata.parquet"), independent_unseen=False))
    print(pd.DataFrame(records).to_string(index=False), flush=True)
    print(pd.DataFrame(estimates).to_string(index=False), flush=True)


if __name__ == "__main__":
    prepare()
