"""汇总研究证据和每一步实现路径；诊断表不反向改变冻结交易策略。"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import experiment as exp
from benchmarks import holding
import joblib


def table(frame):
    """生成紧凑Markdown表，保留中文和实际数值，不依赖额外绘图库。"""
    text = frame.copy().fillna("未定义")
    for column in text:
        text[column] = text[column].map(lambda x: f"{x:.6f}" if isinstance(x, float) else str(x))
    return "\n".join(["| " + " | ".join(text.columns) + " |", "| " + " | ".join(["---"]*len(text.columns)) + " |"] +
                     ["| " + " | ".join(row) + " |" for row in text.to_numpy()])


def run():
    """只读取已冻结结果，输出因子消融、收益尾部和与基准的可比结果。"""
    plan = exp.read(exp.DEST / "experiment_plan.json")
    data = pd.read_parquet(exp.DEST / "dataset.parquet")
    records = exp.read(exp.DEST / "search_evaluation.json")
    frozen = exp.read(exp.DEST / "frozen_selection.json")
    ablations = []
    for h in exp.HORIZONS:
        group = [r for r in records if r["horizon"] == h]
        base = next(r for r in group if r["id"] == "lgb_base")
        for r in group:
            ablations.append({"周期秒": h, "模型": r["id"],
                "两折平均相对常量RMSE": np.mean([r["metric16"]["rmse_ratio"], r["metric17"]["rmse_ratio"]]),
                "相对同版262因子LGB误差变化百分比": 100*(np.mean([r["metric16"]["rmse"],r["metric17"]["rmse"]])/
                    np.mean([base["metric16"]["rmse"],base["metric17"]["rmse"]])-1),
                "17日盈利AP": r["metric17"]["profit_average_precision"], "17日盈利基准率": r["metric17"]["profit_base_rate"]})
    pd.DataFrame(ablations).to_csv(exp.DEST / "因子模型消融.csv", index=False, encoding="utf-8-sig")
    tails, maximums = [], []
    for h in exp.HORIZONS:
        name = frozen[str(h)]["forecast"]
        for day in exp.DATES[1:3]:
            scores = pd.read_parquet(exp.DEST / "predictions" / f"{name}_{h}_{day}.parquet")
            d = data[data.trade_date == day]
            keep = exp.spaced_sample(d[exp.current_eligible(d)], seconds=13)
            p = scores.set_index("ts_ns").loc[keep.ts_ns, ["pred_long", "pred_short"]].to_numpy()
            y = keep[[f"target_{h}_long", f"target_{h}_short"]].to_numpy()
            side, best = p.argmax(1), p.max(1)
            actual = y[np.arange(len(y)),side]
            # 使用当日整体分位数只作事后排序诊断，不将它作为当日可执行交易门槛。
            for quantile in (0., .9, .99):
                selected = best >= np.quantile(best, quantile)
                tails.append({"周期秒": h, "模型": name, "日期": day, "分组": {0.: "全部", .9:"预测最高10%", .99:"预测最高1%"}[quantile],
                              "样本数": int(selected.sum()), "预测平均净跳": float(best[selected].mean()),
                              "实际平均净跳": float(actual[selected].mean()), "净盈利比例": float((actual[selected] > 0).mean()),
                              "用途": "事后排序诊断_不是策略收益"})
        for path in (exp.DEST / "predictions").glob(f"*_{h}_*.parquet"):
            scores = pd.read_parquet(path)
            best = scores[["pred_long", "pred_short"]].max(axis=1)
            maximums.append({"预测文件": path.name, "周期秒": h, "最大预测净跳": float(best.max()),
                             "正预期决策数": int(((best > 0) & exp.current_eligible(scores)).sum()), "决策数": len(scores)})
    pd.DataFrame(tails).to_csv(exp.DEST / "前推预测尾部诊断.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(maximums).to_csv(exp.DEST / "预测范围检查.csv", index=False, encoding="utf-8-sig")
    forecasts = pd.read_csv(exp.DEST / "预测结果.csv")
    previous = pd.read_csv(exp.ROOT / "output_v7/train/预测结果.csv")
    comparison = forecasts.merge(previous[previous["前推冻结预测赢家"]], on=["阶段","周期秒"], suffixes=("_v8","_v7"))
    comparison["RMSE变化百分比"] = (comparison.rmse_v8/comparison.rmse_v7-1)*100
    comparison = comparison[["阶段", "周期秒", "模型_v8", "rmse_v7", "rmse_v8", "RMSE变化百分比"]]
    comparison.to_csv(exp.DEST / "与第七版预测比较.csv", index=False, encoding="utf-8-sig")
    # 同一时间范围重新核对持有基准，不能把多周期策略结果相加。
    books = joblib.load(exp.ROOT / plan["books_path"])
    fees, execution = exp.Fees(**plan["fees"]), exp.Execution(**plan["execution"])
    baselines, benchmark_rows = {}, []
    trades = pd.read_csv(exp.DEST / "策略结果.csv")
    for stage, days in (("检查18",exp.DATES[3:4]),("后三日",exp.DATES[4:])):
        base = holding(data, books, fees, days, execution)
        baselines[stage] = base
        benchmark_rows.append({"阶段":stage,"策略":"买入持有一手","周期秒":0,"净收益元":base["net_cny"],"盯市回撤元":base["mtm_drawdown"],"交易笔数":1})
        benchmark_rows.append({"阶段":stage,"策略":"完全不操作","周期秒":0,"净收益元":0.,"盯市回撤元":0.,"交易笔数":0})
        for row in trades[(trades["阶段"]==stage)&(trades["口径"]=="冻结策略")&(trades["场景"]=="默认")].to_dict("records"):
            benchmark_rows.append({"阶段":stage,"策略":"第八版冻结策略","周期秒":row["周期秒"],"净收益元":row["net_cny"],
                                   "盯市回撤元":row["mtm_drawdown"],"交易笔数":row["trades"]})
    pd.DataFrame(benchmark_rows).to_csv(exp.DEST / "策略与基准.csv", index=False, encoding="utf-8-sig")
    exp.dump(exp.DEST / "持有基准.json", baselines)
    audit = exp.read(exp.DEST / "独立审计.json")
    numeric = exp.read(exp.DEST / "第七版跨设备数值审计.json")
    max_error = max(r["cpu_gpu_max_ticks"] for r in numeric["records"])
    actual = pd.read_csv(exp.DEST / "第七版逐笔信号核对.csv")
    actual = actual[["模型","阶段","周期秒","direction","after_entry_ticks","spread_cost_ticks","slippage_ticks","fee_ticks","net_cny"]]
    actual = actual.rename(columns={"direction":"交易方向", "after_entry_ticks":"入场后有利移动跳数", "spread_cost_ticks":"价差跳数",
                                    "slippage_ticks":"滑点跳数", "fee_ticks":"手续费跳数", "net_cny":"净收益元"})
    selected_factors = pd.read_csv(exp.DEST / "实际入模因子.csv")
    new_selected = selected_factors[(selected_factors["折次"]=="final")&(selected_factors["模型"]=="extra_select")&(selected_factors["新增因子"])]
    choices = pd.DataFrame([{"期限秒":h,"第八版前推预测赢家":frozen[str(h)]["forecast"],"冻结策略":frozen[str(h)]["policy"]} for h in exp.HORIZONS])
    report = f"""# 第八版研究与逐笔审计报告

本轮完成真实训练、回测和独立复核，但没有找到可证明正收益的策略。新增因子和模型没有稳定超过第七版：后三日RMSE分别高约0.156%、0.135%、0.169%。正预期净收益门槛下三个周期均不交易，净收益0元，胜率未定义。空仓优于这段数据中的买入持有，不属于主动预测盈利。

## 1. 每一步实现路径和结果

| 步骤 | 代码路径 | 结果及文件 |
| --- | --- | --- |
| 数据结构与质量复核 | `research_v8/experiment.py::prepare` | 7日147165决策，唯一且递增的时间戳，304因子有限；`output_v8/数据形态与标签.csv` |
| 旧模型数值审计 | `research_v8/audit_previous.py` | 42个模型、72份预测与冻结交易通过；`output_v8/第七版跨设备数值审计.json` |
| 多空信号与成本归因 | `research_v8/signal_audit.py` | 4笔跨周期诊断交易方向错配0；`output_v8/第七版逐笔信号核对.csv` |
| 扩充因子 | `research_v8/experiment.py::expand` | 262→304，新增42个；7日截断未来检查通过；`output_v8/新增因子字典.csv` |
| 标签核对 | `research_v6/audit.py::label_checks` | 独立核对882990个多空标签值，无未知退出；`output_v8/准备审计.json` |
| 前推训练 | `research_v8/experiment.py::fit/task` | 24个基础配置×2折，加3个最终模型，共51个模型包；`train_v8.log` |
| 因子与模型选型 | `research_v8/experiment.py::search` | 16日定门槛、17日定模型；`output_v8/前推比较.csv`、`因子模型消融.csv` |
| 回测与压力测试 | `research_v8/experiment.py::evaluate_final` | 100ms延迟、每边1跳；500ms/每边2跳压力场景；均无成交；`output_v8/策略结果.csv` |
| 独立模型及产物复核 | `research_v8/audit_results.py` | {audit['models_reproduced']}份模型及预测复现、输入/源码/产物哈希通过；`output_v8/独立审计.json` |

环境：`/home/pc/miniconda3/envs/quant-research-wsl/bin/python`。本轮3个并行工作进程，每进程4线程。新增代码含中文注释，旧版训练源码、模型与预测未修改。第八版10项测试和第七版21项回归测试均通过。

## 2. 数据形态及预测目标

沿用已检查的SC2608五档快照，按接收时间确定信息可用顺序，不把重复序号直接当重复行情。累计成交量和成交额在原管线中做历史差分，持仓量为状态值；25个常量原始字段和盘后结算字段不作为新增有效因子。断流和异常后的窗口按原有连续片段重置。此次重新验证冻结输入哈希、全部标签及新因子因果前缀，原始字段统计详见根目录`数据研究报告.md`。

预测仍为5、8、10秒双向可成交净收益。决策t发单，入场取t+100ms后首条报价；2秒未到报价则取消。平仓取t+h+100ms后首条报价，h相对决策时刻，实际持仓时间可能因报价间隔而偏离h。取消订单标签为0，未知退出不当作0盈利。

以跳数表示：

`多头净标签 = 退出bid - 入场ask - 2×单边额外滑点 - 往返手续费/每跳价值`

`空头净标签 = 入场bid - 退出ask - 2×单边额外滑点 - 往返手续费/每跳价值`

最小跳动0.1元/桶，合约1000桶，1跳100元；固定一手。此数据日期的历史交易所费用为开40、平今240、平昨40元/手，日内往返280元。账户加收仍未知，因此这些是交易所费用下界，不能称为已确认的账户全部费用。每边1跳是保守滑点假设，不是已实测滑点。通常1～3跳价差下往返成本约5.8～7.8跳。

16日5秒标签中，仅0.0582%的当前可考虑开仓点，事后任一方向能有正净收益；10秒也仅0.3611%。这些是重叠机会统计，既不能累加为策略收益，也不能用未来是否盈利预先筛交易。

## 3. 为什么方向预测对了还亏

{table(actual)}

交易方向-1表示做空，4笔均与冻结信号一致，不同期限为独立策略，不能把它们合并成账户收益。例如18日5秒空单，入场后有利移动1.5跳，但价差1.5跳、滑点2跳、手续费2.8跳，共6.3跳成本，所以净收益为 `(1.5-6.3)×100=-480元`。另一笔8秒空单的有利移动3.5跳发生在入场前，入场后没有剩余优势。

预测相对方向正确不意味着必须交易：两侧预测净收益都为负时，较优一侧仍亏。第七版为研究“比持有少亏”使用-4跳门槛；第八版只搜索0、0.5、1跳非负门槛。无持仓、满足价差、冷却及日内风控后才可下单。测试覆盖合成多空盈利交易与方向正确但净亏交易，实际成交从未使用mid。mid仅用于上述成本归因恒等式。

三分类平衡准确率是各类召回率平均，恒猜一类也可得1/3；超过1/3不等于净交易胜率。第七/八版方向来自“延迟成交后多空净收益差”，与早期从决策时刻mid变化得到的43%～46%口径不同，不能直接比较。重叠正确预测数也不是独立盈利笔数。

## 4. 扩展因子及模型

新增24个3/10/30秒交互因子：成交方向占比、成交与盘口一致性、价格变化/成本、波动/成本、压力×波动/成本、持仓变化/成交量、流量与价格响应差、成交量相对盘口深度。另18个因子为6种当前指标相对1/3/10秒前的变化。历史值只取同片段在目标时刻之前最近观测，历史不足置零；没有把未来报价、标签或整日分位数放入输入。

输入形式为“当前截面+历史汇总/滞后变化”；属于历史信息压缩输入，不是新GRU序列网络。上一版MLP/GRU/TCN已训练，本轮针对其未覆盖的净收益尾部建模做对照。

模型：Ridge、7叶LightGBM的262/304/精选64因子版本、31叶LightGBM、4层CatBoost、ExtraTrees，以及盈利分解模型。盈利分解使用 `P(净收益>0)×盈利条件幅度 + P(净收益≤0)×非盈利条件幅度`，没有通过类别重加权虚增盈利概率。精选64因子仅在训练日以方向/盈利尾部关联和高相关去冗余选择，因子数量是上限，不是全局最佳组合。

固定组合等权平均精选LightGBM、CatBoost、盈利分解模型，每期限一种，共3种。16日网格为净收益门槛0/0.5/1跳×当前价差最多1/3跳；17日选模型。主动策略门控要求16、17日各至少10笔且各日净收益为正，未达到则空仓。18日与后三日均不参与本轮选择，所有7日已在之前研究中看过，仍然只是回溯前推结果，不是全新独立样本外证据。

{table(choices)}

10秒精选64中有4个新因子：

{table(new_selected[['因子','训练内筛选分数']])}

这说明新增因子有训练期关联，不能据此称其稳定有效或最优。完整逐折入模清单见`实际入模因子.csv`。

## 5. 预测与回测结果

{table(comparison)}

RMSE越小越好，变化为正表示退步。只有18日5秒改善约0.018%，其余检查项略差；不替换原第七版预测基线。后三日盈利排序AP分别约0.001414、0.002494、0.004188，对应盈利基准率0.001384、0.002556、0.004366，尚无稳定的稀有机会排序优势。

因子单独消融：相同浅层LightGBM从262扩到304因子，两折平均RMSE在5秒恶化0.0212%、8秒改善0.0094%、10秒改善0.0499%，幅度很小且无显著性证据，不能称为稳定改进。所有保存预测的最大净收益约-1.98跳，当前可交易正预期决策数为0。前推日分数最高1%的样本，实际平均净收益仍约-4.49至-7.18跳；完整尾部诊断见`前推预测尾部诊断.csv`。分位数组为事后描述，未用来设交易门槛。

{table(pd.DataFrame(benchmark_rows))}

三个期限独立评价，不能累计相加。候选与实际门控策略在默认和压力情景均0笔，收益0元、胜率未定义；未指定账户资本和保证金，不输出虚构收益率。空仓相对持有少亏只是风险暴露差异，不能归功于模型预测。当前成本下无法证明主动盈利。

## 6. 数值审计、风险与改进方向

第七版CPU/CUDA预测最大差为{max_error:.9f}跳，约{max_error*100:.6f}元的预测值量级。同设备重复推理完全一致，原同设备复现容差未放宽；跨设备差异单独记录。近乎相等的多空分数有39次方向排序翻转，-6跳门槛有32次穿越，-4及以上各门槛穿越均0次。原保存预测驱动回测，冻结交易逐笔不变。不能将“误差小”表述为所有边界决策完全不受影响。

主要限制：7天数据量不足且反复研究、多重比较与市场状态漂移；稀有净盈利样本极少；五档变化只是委托补充/撤销的快照代理；固定滑点和100ms延迟没有实盘校准；经纪商加收未知；当前获利门槛下没有真实成交样本可估计胜率。

下一步应优先补充未参与研究的更多交易日与账户费率，再预注册延长持有周期（如30/60/120秒）的独立实验，以更大的波动争取覆盖成本。若仍坚持5～10秒，应获取逐笔成交/委托或更可靠的撮合信息，研究事件驱动的罕见大波动筛选；被动挂单须另建排队和撤单模型，不能默认限价单必成交。上述是下一轮方向，本轮没有把期限或手续费改到更容易盈利的口径，也不声称新模型已盈利。

复核命令：

```bash
cd '/mnt/e/量化/华闻期货'
/home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v8/test_v8.py
/home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v8/audit_results.py
```

训练已完成，`experiment.py`默认拒绝覆盖本轮计划，后续新训练应创建独立版本。所有结果保留在`output_v8/`，原版产物保留。
"""
    (exp.ROOT / "第八版研究与审计报告.md").write_text(report, encoding="utf-8")
    (exp.DEST / "策略报告.md").write_text(report, encoding="utf-8")
    print("已生成第八版研究与审计报告及因子消融、尾部诊断、基准比较。", flush=True)


if __name__ == "__main__":
    run()
