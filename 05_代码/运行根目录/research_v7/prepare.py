"""第七版数据准备与因果复核，不导入任何模型训练入口。"""

import joblib
import numpy as np
import pandas as pd

from common import ROOT, OUT, Fees, DATES, digest, read, dump
from factors import extend, sequence_index, SEQUENCE_FEATURES
from benchmarks import holding
from sc_data_research import read_raw, prepare_stream, md_table


def main():
    """保留完整决策和原净收益标签，只扩充当时可见的特征与历史索引。"""
    if (OUT / "prepared.json").exists():
        raise FileExistsError("第七版数据已准备，拒绝覆盖冻结输入。")
    old = read(ROOT / "output_v6/prepared.json")
    for name, expected in old["manifest"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"旧输入发生变化：{name}")
    OUT.mkdir(exist_ok=True)
    fees = Fees(**old["fees"])
    data = pd.read_parquet(ROOT / "output_v6/dataset.parquet")
    stream = prepare_stream(read_raw())
    print("原输入一致；开始构造72项因子和真实时间序列索引，不训练。", flush=True)
    extended, dictionary = extend(data, stream, fees)
    added = [r["因子"] for r in dictionary]
    base = old["features"]["执行增强190"]
    features = base + added
    assert len(extended) == len(data) == 147165 and len(features) == 262
    pd.testing.assert_frame_equal(extended[data.columns], data)
    for day, g in data.groupby("trade_date", sort=False):
        cutoff = int(g.ts_ns.iloc[len(g) // 2])
        before = g[g.ts_ns <= cutoff]
        checked, _ = extend(before, stream[stream.ts_ns <= cutoff], fees)
        np.testing.assert_allclose(checked[added], extended.loc[before.index, added], rtol=0, atol=1e-8)
        print(f"{day}因果前缀检查通过", flush=True)
    indexes, ages = sequence_index(extended)
    used = indexes >= 0
    stamps = extended.ts_ns.to_numpy(np.int64)
    for column, lag in enumerate(range(15, -1, -1)):
        mask = used[:, column]
        assert (stamps[indexes[mask, column]] <= stamps[mask] - int(lag * 1e9)).all()
        np.testing.assert_array_equal(extended.context_id.to_numpy()[indexes[mask, column]], extended.context_id.to_numpy()[mask])
    extended.to_parquet(OUT / "dataset.parquet", index=False)
    np.savez_compressed(OUT / "sequence_index.npz", indexes=indexes, ages=ages)
    previous = pd.read_csv(ROOT / "output_v6/因子字典.csv")
    pd.concat([previous, pd.DataFrame(dictionary)], ignore_index=True).to_csv(OUT / "因子字典.csv", index=False, encoding="utf-8-sig")
    quality = []
    for day, g in extended.groupby("trade_date", sort=False):
        quality.append({"交易日": day, "决策数": len(g), "新增因子数": len(added),
                        "因子非有限值": int((~np.isfinite(g[features].to_numpy())).sum()),
                        "当日常量因子数": int((g[features].nunique() <= 1).sum()),
                        "历史帧缺失比例": float((indexes[g.index] < 0).mean())})
    table = pd.DataFrame(quality)
    table.to_csv(OUT / "数据检查.csv", index=False, encoding="utf-8-sig")
    books = joblib.load(ROOT / "output_v6/books.joblib")
    benchmarks = {name: holding(extended, books, fees, days) for name, days in
                  [("前推16", DATES[1:2]), ("前推17", DATES[2:3]), ("检查18", DATES[3:4]), ("后三日", DATES[4:])]}
    dump(OUT / "持有基准.json", benchmarks)
    files = [p for p in OUT.iterdir() if p.is_file()]
    files += [ROOT / "output_v6/prepared.json", ROOT / "output_v6/dataset.parquet", ROOT / "output_v6/books.joblib"]
    files += [p for p in (ROOT / "research_v7").glob("*.py") if p.name in ("common.py", "factors.py", "prepare.py", "benchmarks.py")]
    manifest = {str(p.relative_to(ROOT)): digest(p) for p in files}
    prepared = {"rows": len(data), "features": {"基线190": base, "扩展262": features, "训练内精选96": features},
                "sequence_features": SEQUENCE_FEATURES, "sequence_steps": 16, "fees": old["fees"],
                "execution": old["execution"], "fee_basis": old["fee_basis"], "account_fee_confirmed": old["account_fee_confirmed"],
                "manifest": manifest, "upstream_manifest": old["manifest"], "causal_prefix_days": 7,
                "model_training_performed": False, "books_path": "output_v6/books.joblib", "independent_unseen": False}
    dump(OUT / "prepared.json", prepared)
    report = f"""# 第七版数据与模型准备

190项因子扩展至262项，新增72项，保持147165个决策及全部5/8/10秒净收益标签不变。
所有新增因子在7个交易日的未来截断检查通过，序列索引仅取t-lag之前同片段最近观测。
16帧为当前及过去15个整秒的快照，8帧取末8帧；额外提供实际年龄与缺失标志，不用未来补齐。

{md_table(table)}

因子方向包括五档可见扫单成本与深度缺口、价格坐标匹配的挂单补充消耗、可见档位迁移、
量价/持仓价关联、事件间隔与深度变化、波动上下行不对称及成本条件交互。
快照量变不是逐笔真实撤单，因子中的mid只作分析，实际成交仍使用bid/ask。
训练内精选96只在每折训练段筛常量、重复和高度相关因子，再按历史标签关联筛选；全7日统计不用于筛因子。

本次未训练。手续费仍为已核查的历史交易所成本下界，账户加收未知。
持有基准与模型从相同首决策起比较，预定末日14:59:59发平仓指令，加100毫秒后首个报价成交；
不再用事后最后一条报价作为可执行平仓规则，不把未评估的训练日期写成策略业绩。
每次及最多持仓一手，初始资金和保证金仍未指定，只报告元数，不虚构收益率。
训练、组合与验证规则见项目根目录《第七版运行说明.md》。
"""
    (OUT / "准备报告.md").write_text(report, encoding="utf-8")
    print("准备完成：262因子，16帧索引，未训练。", flush=True)


if __name__ == "__main__":
    main()
