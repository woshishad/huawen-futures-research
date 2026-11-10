"""整理数据结构、有限对照的正负结论及复核证据，生成中文报告。"""

from common12 import *
from common11 import OLD
from sc_data_research import read_raw, prepare_stream, chinese_plot_style
import matplotlib.pyplot as plt
import platform


def table(frame):
    """小数保留足够位数，防止稀有事件AP被四舍五入为零。"""
    lines = ["| "+" | ".join(map(str, frame.columns))+" |", "| "+" | ".join(["---"]*len(frame.columns))+" |"]
    for row in frame.itertuples(index=False, name=None):
        values = [f"{v:.6f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| "+" | ".join(values)+" |")
    return "\n".join(lines)


def diagnostics():
    """重新核查基础质量并定位所有正信号；只诊断，不据此重新选型。"""
    raw = read_raw()
    stream = prepare_stream(raw)
    active = stream[stream.session_name != "非连续竞价"]
    counters = active.groupby("session_id")[["trade_volume", "trade_balance"]].diff()
    quality = dict(raw_rows=len(raw),raw_fields=len(raw.columns)-1,dates=sorted(raw.trade_date.unique()),
                   instruments=sorted(raw.instrument_id.unique()),source_nulls={k:int(v) for k,v in raw.isna().sum().items() if v},
                   duplicated_receive=int(stream.duplicate_receive.sum()),noncontinuous=int((stream.session_name == "非连续竞价").sum()),
                   invalid_top=int((~active.top_valid).sum()),invalid_ladder=int(active.ladder_invalid.sum()),
                   valid_feature_rows=int(active.feature_valid.sum()),valid_top_rows=int(active.top_valid.sum()),
                   market_clock_missing=int(stream.market_clock_missing.sum()),counter_backsteps=int((counters < 0).sum().sum()),
                   clock_offset_median_ms=float(active.clock_offset_ms.median()),gaps_over_5s=int((active.groupby("session_id").ts_ns.diff()>5*10**9).sum()))
    dump(OUT/"基础质量复核.json", quality)
    # 入场取消必须核对实际延迟后首条报价，不能根据未来报价提前过滤信号。
    labels = load_labels().set_index("ts_ns")
    books = joblib.load(ROOT/OLD["books_path"])
    rows, missing = [], []
    plan = read(OUT/"plan.json")
    for config in plan["configs"]:
        for view in ("prob", "full"):
            name = f"{config['id']}__{view}"
            for _, _, suffix in FOLDS:
                scores = pd.read_parquet(OUT/"adjusted"/f"{name}_{suffix}.parquet")
                for r in scores[scores[["pred_long", "pred_short"]].max(axis=1)>0].itertuples(index=False):
                    q = books[r.session_id]
                    later = q[q.ts_ns >= int(r.ts_ns)+int(EX.latency*1e9)]
                    lab = labels.loc[int(r.ts_ns)]
                    entry = later.iloc[0] if len(later) else None
                    rows.append(dict(模型=name,阶段=suffix,决策纳秒=int(r.ts_ns),
                                     北京时间=str(pd.Timestamp(int(r.ts_ns),unit="ns",tz="UTC").tz_convert("Asia/Shanghai")),
                                     当前价差跳=float(r.spread),当前允许发单=bool(r.spread<=3+1e-6 and r.close_ns-r.ts_ns>20*10**9),
                                     最高预测净跳=max(r.pred_long,r.pred_short),方向="long" if r.pred_long>=r.pred_short else "short",
                                     延迟后价差跳=float(round((entry.ask_price1-entry.bid_price1)/TICK)) if entry is not None else None,
                                     标签成交状态=lab.entry_state,实际成交=bool(lab.filled)))
                lab = labels.loc[scores.ts_ns]
                ok = eligible(scores).to_numpy() & np.isfinite(lab[["net_long", "net_short"]]).all(axis=1).to_numpy()
                y = lab[["net_long", "net_short"]].to_numpy(float)[ok]
                pred = scores[["pred_long", "pred_short"]].to_numpy(float)[ok]
                opportunity = (y>0).any(axis=1)
                picked = y[np.arange(len(y)), pred.argmax(axis=1)]
                correct = opportunity & (picked>0)
                missing.append(dict(模型=name,阶段=suffix,盈利机会点=int(opportunity.sum()),方向选对=int(correct.sum()),
                                    方向选错=int((opportunity & ~correct).sum()),方向选对但净预测未过零=int((correct & (pred.max(axis=1)<=0)).sum()),
                                    正净信号且实际盈利=int((correct & (pred.max(axis=1)>0)).sum())))
    csv(OUT/"正信号取消定位.csv", pd.DataFrame(rows))
    csv(OUT/"机会漏判分解.csv", pd.DataFrame(missing))
    return quality


def main():
    """报告按冻结早期选择呈现，不把后三日新赢家改成推荐模型。"""
    audit = read(OUT/"audit.json")
    assert audit["status"] == "通过"
    quality = diagnostics()
    plan = read(OUT/"plan.json")
    selection = read(OUT/"frozen_selection.json")
    structure = read(OUT/"结构诊断摘要.json")
    daily = pd.read_csv(OUT/"逐日数据形态.csv")
    density = pd.read_csv(OUT/"盈利样本独立程度.csv")
    metrics = pd.read_csv(OUT/"预测指标.csv")
    tail = pd.read_csv(OUT/"罕见机会与裁剪.csv")
    tail = tail[tail.阶段.isin(DATES[2:4])].groupby("因子")[["全体越界率", "盈利时点越界率"]].mean()
    names = ["v11_cat", "cat_native__prob", "cat_native_unique__prob", "lgb_native_unique__prob",
             "cat_payoff_unique__prob", "lgb_payoff_unique__prob", "v11_tree_gru"]
    titles = ["旧Cat分解", "Cat原生输入", "Cat原生+唯一性", "LGB原生+唯一性", "Cat金额目标", "LGB金额目标", "旧树+GRU"]
    final = metrics[metrics.phase == "final"].set_index("model").loc[names].reset_index()
    final.insert(1, "方案", titles)
    final["金额AP提升倍数"] = final.payoff_ap/final.payoff_base
    rank = pd.DataFrame(selection["rank"])
    display = final[["方案", "event_ap", "payoff_ap", "金额AP提升倍数", "max_net", "event_top_profit_rate", "event_top_mean"]].copy()
    display.columns = ["方案", "盈利事件AP", "金额加权AP", "金额AP/基准", "最高预测净跳", "事件高分1%盈利率", "该组平均净跳"]
    csv(OUT/"主要对照结果.csv", display)
    by_day = metrics[(metrics.phase.isin(DATES[4:])) & metrics.model.isin(["v11_cat", "cat_native__prob", "cat_native_unique__prob", "cat_payoff_unique__prob", "v11_tree_gru"])][["model", "phase", "event_ap", "payoff_ap", "payoff_base", "max_net"]].copy()
    by_day["金额AP提升倍数"] = by_day.payoff_ap/by_day.payoff_base
    csv(OUT/"主要方案逐日对照.csv", by_day)
    elapsed = [read(p)["seconds"] for p in (OUT/"checkpoints").glob("*.json")]
    dump(OUT/"实验摘要.json",dict(completed=True,model_folds=20,configurations=5,calibration_views=10,reference_models=2,
                                model_fold_seconds_sum=sum(elapsed),candidate=selection["candidate"],approved=False,production_policy="cash",
                                original_full_coverage_recipe_unchanged=True,independent_unseen=False,
                                python=platform.python_version(),account_fee_confirmed=FEES.account_confirmed))
    # 横向图便于看清因子名与小数指标，不把AP标成胜率。
    chinese_plot_style()
    focus = tail.loc[["volume_30s", "turnover_per_update_30s", "momentum_30s"]]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    at = np.arange(len(focus))
    axes[0].barh(at-.18,focus.全体越界率*100,height=.34,label="全部可成交时点",color="#276f86")
    axes[0].barh(at+.18,focus.盈利时点越界率*100,height=.34,label="盈利时点",color="#bd5546")
    axes[0].set_yticks(at,focus.index)
    axes[0].set(title="17/18日：训练裁剪边界外的比例",xlabel="百分比；仅说明尾部富集，不证明可预测")
    axes[0].legend()
    axes[1].bar(density.交易日.str[5:],density.盈利方向时点,label="盈利方向样本",color="#276f86")
    axes[1].bar(density.交易日.str[5:],density.机会片段数,label="8秒间隔合并片段",color="#c1a43c")
    axes[1].set(title="连续快照不等于独立机会",ylabel="数量")
    axes[1].legend()
    fig.tight_layout();fig.savefig(OUT/"01_数据结构与尾部信息.png",dpi=160);plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    at = np.arange(len(titles))
    axes[0].barh(at,final.event_ap,color="#276f86")
    axes[0].set_yticks(at,titles)
    axes[0].set(title="后三日：盈利事件AP",xlabel="排序指标，不是胜率")
    axes[1].barh(at,final["金额AP提升倍数"],color="#c1a43c")
    axes[1].axvline(1,color="#777777",linestyle="--")
    axes[1].set_yticks(at,titles)
    axes[1].set(title="金额加权AP / 金额基准",xlabel="虚线为随机排序参考")
    axes[2].barh(at,final.max_net,color="#bd5546")
    axes[2].axvline(0,color="#333333",linestyle="--")
    axes[2].set_yticks(at,titles)
    axes[2].set(title="最高预测净收益",xlabel="净跳数；所有方案均无正净信号")
    for ax in axes:
        ax.invert_yaxis()
    fig.tight_layout();fig.savefig(OUT/"02_排序与交易边际.png",dpi=160);plt.close(fig)
    # 结论包含负结果与统计局限，不让更大的研究搜索规模替代新增证据。
    report = f"""# 第十二版数据结构诊断与改进实验报告

## 1. 本轮结论

已在 `quant-research-wsl` 环境直接完成5组配置、4个前推折，共20个模型折；每组输出概率校准及概率+幅度校准两个固定视图，共10个新视图，对照2个旧模型。训练使用3进程、每进程4线程。没有新增深度网络、重选因子或更换退出目标，避免把多个变化混为一种改善。

**结论：原生输入和唯一性权重对盈利事件排序有小幅改善，但没有改善到可交易水平；本轮不替换已有完整覆盖研究方案。** 17/18日预先规定的金额排序规则选中旧 `v11_cat` 参考，全部候选均未通过主动交易门槛。后三日全部方案零成交、净收益0元、胜率未定义，不能称为盈利策略。

七个交易日已反复研究，均为回溯研发数据；`independent_unseen=false`。本轮按时间前推并不把已看过的数据重新变成独立测试集。

## 2. 数据结构与基础质量

- 合约 SC2608，2026-06-15、16、17、18、22、23、24，原始{quality['raw_rows']:,}行、{quality['raw_fields']}个源字段。
- 本轮重新检查：重复接收时刻{quality['duplicated_receive']}条，非连续竞价{quality['noncontinuous']}条，连续竞价一档无效{quality['invalid_top']}条，累计成交量/额回退{quality['counter_backsteps']}次。
- 连续竞价有效一档{quality['valid_top_rows']:,}条，有效五档特征{quality['valid_feature_rows']:,}条。只坏五档而一档有效的157条可用于退出，不能伪造盘口后生成信号。
- `update_time`有{quality['market_clock_missing']}条缺失；只按当条接收时间辅助判定时段，保留缺失标记，不用未来填补。
- `local_recv_timestamp_ns`是信息可用顺序，保留int64纳秒；行情自然日、交易日、夜盘不是同一概念。时钟偏移中位{quality['clock_offset_median_ms']:.2f}毫秒，因两个时钟并非完全同步，不能当成实测网络延迟。
- `trade_volume`和`trade_balance`是累计值，需要在合法历史片段内差分；`open_interest`是状态量。`seq`可分时段重复，不能当重复快照直接删除。盘后结算字段不进模型。
- 原始委托笔数、总盘口量等25个常量字段不能支持真正的排队长度或撤单建模。五档快照只能构造盘口流量代理，不能恢复逐笔委托事件。
- 06-22只有日盘；其余日期包含夜盘。按日/时段评价很重要，不能默认同分布。

本轮沿用完整历史分支248,555个决策时点和412个名义因子，各折只剔除训练期常量。尚有33,689个短历史时点由第十一版原短分支覆盖；本轮不改该分支。后三日主比较仅有91,152个满足当前资格且标签已知的决策点，不应与上一版全覆盖指标直接相减。

### 结构发现一：有效信息比快照数少

报价间隔中位约0.5秒，约57%～65%的快照买卖一价格都未变；盘口深度仍可能变化，所以不能直接认定这些记录无信息。时段内有{quality['gaps_over_5s']}个超过5秒的间隔，16条输入不能固定叫作8秒历史。

当前固定退出规则下，1,688个盈利方向样本按同一时段、同方向、相邻盈利点间隔不超过8秒合并为407个片段。片段仅为描述性分组，不是严格独立事件数，也不是保证可成交的独立交易数。

{table(density)}

### 结构发现二：盈利稀少，且盈亏不对称

各日盈利方向占实际可成交方向样本约0.12%～0.67%；平均盈利0.90～2.24跳，平均亏损6.50～6.97跳。仅赚0.2跳的样本占盈利样本37%～60%。按全日平均盈亏算的保本盈利概率约76%～88%，仅用于解释幅度不对称，不能当作所有状态统一的交易阈值。

例如，盈利1跳、亏损6跳，即使60%预测正确，期望也只有 `0.6*1-0.4*6=-1.8跳`。因此普通方向准确率、盈利事件AP、交易胜率、净收益必须分别报告。

### 结构发现三：旧预处理可能抹平尾部差异

旧树模型把训练分位0.5%以下和99.5%以上的输入截断。17/18日，`volume_30s`在全部可成交时点越界率约{focus.loc['volume_30s','全体越界率']:.2%}，盈利时点约{focus.loc['volume_30s','盈利时点越界率']:.2%}；`momentum_30s`分别约{focus.loc['momentum_30s','全体越界率']:.2%}、{focus.loc['momentum_30s','盈利时点越界率']:.2%}。

这支持检验保留尾部原值，但不能单凭事后富集推断尾部能被提前识别。下面的对照就是用来检验这个假设。

![数据结构诊断](output_v12/01_数据结构与尾部信息.png)

## 3. 逐步改进、实现路径与结果

|步骤|实现路径|本轮修改与结果|决定|
|---|---|---|---|
|结构研究|`research_v12/study12.py`，`output_v12/逐日数据形态.csv`|检查字段、报价间隔、盈利片段、尾部裁剪、概率与幅度失配|固定因子及退出，先做可解释对照|
|原生树输入|`research_v12/models12.py::scaler`|取消分位裁剪和标准化，保留有限原值；Cat事件AP 0.011005→0.011202，但金额AP下降|只保留研究分支，不替换旧输入|
|唯一性权重|`models12.py::interval_uniqueness/train_weights`|仅在训练期对重叠标签区间按重叠倒数加权，各交易日总权重相同；Cat事件AP升至0.011441，但金额AP低于随机基准|否决直接作为默认改进；长断流区间权重偏高值得再查|
|更换树模型|`models12.py::configs/fit`|同预处理、同权重下改LightGBM，事件AP 0.010521，未超过Cat|本轮不替换|
|金额敏感目标|`models12.py::fit/recombine`|增加按绝对净盈亏加权的分类头及绝对收益回归头；金额AP未超过旧模型|不能只靠改损失函数跨过交易成本|
|幅度校准|`models12.py::calibrate/adjusted`|更早日前推结果估计盈亏幅度偏差，收缩校准比率；改善很小，未增加有效成交|不增加默认校准复杂度|
|前推训练|`research_v12/run12.py`，`output_v12/plan.json`|20/20模型折完成，5配置×2校准视图；计划、输入和检查点哈希已冻结|没有用后三日挑参数或随机切分|
|独立审计|`research_v12/audit12.py`，`output_v12/audit.json`|报价、时间边界、预测、指标、成交及旧产物哈希通过|真实零成交不代替撮合验证|

原生输入同时改变裁剪和缩放；树对单调缩放通常不敏感，但浮点精度和分箱存在影响，因此本轮不能声称完全分离了两者的因果作用。相同树种下，金额目标方案保留原普通盈利概率头，故其事件AP与对应唯一性方案一致；这不是一项独立的概率提升。

## 4. 模型机制与时间边界

普通分解模型：`预计净收益 = 成交概率 * [盈利概率 * 平均盈利 - (1-盈利概率) * 平均亏损]`。盈亏幅度均已扣费，不重复扣费。

金额模型训练分类头时用 `abs(净收益)` 加权。其输出q估计的是 `E[正收益]/E[绝对收益]`，**不是盈利概率**。通过 `预计净收益 = 成交概率 * E[绝对净收益] * (2q-1)` 重建净收益。不能把q=0.6解释为60%胜率。

唯一性权重读取的是当前折内已经完成的历史标签区间，不作为预测特征。区间为决策时刻至较晚的双向实际退出，至少覆盖决策后8秒；按区间平均并发重叠数倒数降低重复，再使各交易日总权重相同。它没有把407片段变成407独立样本，也不提供独立同分布置信保证。

前推训练：15日→16日；15～16日→17日；15～17日→18日；15～18日→22～24日。每折实际训练标签退出以及10秒隔离边界都早于下一折预测起点。校准只使用更早日前推预测，校准标签实际退出同样早于当前评价。最终三日只预测，未在23/24日在线重训或用本日真值校准。

选型先用17/18日的 `金额AP/金额基准`，按两日均值减0.25倍样本标准差排序。净收益门槛0、0.5、1跳只在17日选，18日核验；两日均至少5笔且扣费净收益为正才允许主动交易。`frozen_selection.json`先保存，再计算后三日标签指标。

本轮规则排名前三：{', '.join(rank.model.head(3))}。旧Cat的排名依赖18日较强表现，不能称为稳定最优，更不能据后三日旧树+GRU分数较高就临时换选型规则。原第十一版完整覆盖推荐文件保持不变。

## 5. 预测结果

以下统一为22～24日、同412因子、同决策点、同净收益标签。主表展示仅概率校准视图，全部12视图及分日数据见CSV。

{table(display)}

事件AP衡量盈利样本排序，不是胜率。金额AP按绝对实际净盈亏给样本加权，使用模型净收益排序；基准为正收益金额除以绝对盈亏金额，后三日为{final.payoff_base.iloc[0]:.6f}。其提升倍数也不是收益倍数，低于1说明这种排序在金额权重下未优于随机排序参考。

“事件高分1%”是当前评价区间整体排序后的事后诊断组，**不能用于当天实时选前1%开仓**。本组共有912个时点，未去重为独立交易，包含未成交的零收益标签。其平均净收益仍约负6.4～7.0跳。

![预测与交易差距](output_v12/02_排序与交易边际.png)

逐日数据说明改善不稳定：旧Cat的金额AP/基准在22、23、24日分别约1.59、1.24、0.92。不能把三日合并后略高于1解释为每天有效。

## 6. 信号、策略与真实成交口径

信号只用当前可见特征。多空分别预测净收益，选较大的一侧，仅当它严格高于冻结的非负门槛，且当前价差不超过3跳、距固定收盘超过20秒时发单。禁止看到未来是否成交后再筛样本。

- 1手；入场买卖价分别用ask/bid，平仓反向使用bid/ask，不以mid成交。
- 每边额外1跳滑点，每跳0.1元/桶×1000桶=100元/手。
- 沿用已核验的数据期历史交易所费用：开仓40元、平今240元，往返280元=2.8跳。账户加收未知，属于交易所成本下界，非用户账单；本轮未重新联网核验费率通知，也没有套用6月25日以后的优惠。
- 延迟100ms后首条报价，入场等待超过2秒取消；入场价差超过3跳或双侧一档不足1手取消。
- 净止盈2跳、净止损10跳；观察报价触发后再延迟100ms成交，所以止盈触发也可能最后亏损。未触发则决策后8秒发平仓指令，再等待延迟后报价，不等于持仓严格不超过8秒。
- 一次最多一手，平仓后冷却2秒，每日最多30笔；持仓盯市净亏损达到2000元后停止后续开仓。这不是保证最大损失只有2000元的硬止损。

18日Cat金额目标的两个校准视图各出现同一个当前合法正信号，最高约0.0021跳，即0.21元的预测优势；延迟后价差从1跳变成4跳，订单取消。另一个正预测点当前价差4跳，在发单前已被过滤。两者都不是“预测正确却漏做的盈利成交”。见 `正信号取消定位.csv`。

后三日594个实际盈利机会点中，新模型按预测净收益选方向，选对322～339个，选错255～272个；所有选对点的预测净收益仍不过零。因此确有未捕捉的机会，但不能读取事后真值把它们恢复成可交易信号。未过零可以同时来自模型对幅度和概率估计不足、特征可识别性有限以及合理的成本约束，不能凭这项统计断言应该下调交易门槛。见 `机会漏判分解.csv`。

后三日全部方案没有合法正净信号，实际成交0笔，收益0元；胜率和利润因子未定义。没有再用负门槛强行开仓。当前回测为固定一手人民币损益，不新增未确认资金或保证金假设，不以空仓0元推导有效策略收益率。

旧的持续持有/完全不操作基准保留在 `output_v11/持有与空仓基准.json`；本轮没有改动该基准。本轮所有主策略空仓，与完全不操作相同，不是战胜空仓。

## 7. 验证结果

- {audit['models_reproduced']}份模型预测、{audit['calibrated_views_reproduced']}份校准输出复现；训练行及训练常量筛选重建。
- {audit['uniqueness_brute_checks']}个训练区间用独立暴力积分核验唯一性权重；各交易日总权重相等。
- {audit['label_side_checks']}个多空标签从一档报价独立重算，包含盈利、止损、取消和尾部。
- {audit['metric_and_strategy_checks']}组指标/策略核验；AP使用另一套同分组累计算法复算，早期选型得分复算。
- 实际模型成交为0，另外用固定多空测试信号交叉验证{audit['forced_trades_crosschecked']}笔成交；测试信号不是模型成绩。
- 延迟500ms、每边2跳、往返额外40元均重放报价、退出触发及风控。测试策略触发次数会改变，因此更差执行参数的累计损益不保证单调更差，不能反向选最赚钱的执行假设。模型无交易时这些压力场景也无交易，不构成稳健盈利证据。
- 第九版{audit['old_manifests']['v9']}项、第十版{audit['old_manifests']['v10']}项、第十一版{audit['old_manifests']['v11']}项产物及其引用代码哈希全部通过；旧因子因果性审计沿用且哈希未变，本轮未重训旧模型或重算全因子。

## 8. 根据结果调整下一步计划

1. **不继续无边界扩因子、网络和退出参数。** 新模型金额排序没有优势，只有七日数据，增加自由度容易记住少数行情。此次原生输入、唯一性权重及金额目标保留研究产物，不并入默认策略。
2. **优先做一个预先定义的事件触发专家对照。** 当前约六成快照买卖一未动，但并不等于深度未动。建议用当前可见的一档价格变化或历史流量突变触发专家，其余点用旧模型/空仓；必须保留全决策流评价取消、漏判和覆盖率。事件触发阈值只在历史确定，不能用未来“实际盈利片段”定义门控。此项是后续建议，本轮尚未训练。
3. **重查亏损幅度条件模型和成交失败。** 普通概率排序优于金额排序，说明把盈利方向识别好后，收益幅度、亏损尾部以及成交可行性仍可能成为瓶颈。可预设一个共享表示的双目标树或小网络，让收益均值与下行风险共同约束；不是再增加一堆与现有概率头等价的模型。
4. **用片段/交易日稳定性否决改进。** 新研究可加按时段的剔除敏感性分析和非重叠锚点指标；不能把密集重叠样本的极小标准误当作统计显著。仅两日选型尤其脆弱。
5. **只有门槛前历史证据足够才开仓。** 置信度/盈利概率阈值应服务于净收益和下行风险，不为制造交易而降低门槛。真实账户费用确认前不能下调成本；需要更多新日期才有独立验证条件。

本轮没有发现未来特征、随机切分或mid成交的问题。主要结论是：稀少且聚集的盈利事件、高成本、极不对称盈亏，以及跨日状态变化，仍限制预测信号转化为真实交易收益。以上是当前证据支持的解释，并非已证明存在一种必然盈利的模型。

## 9. 文件与复现

环境：`/home/pc/miniconda3/envs/quant-research-wsl/bin/python`。源码中文注释，新代码/产物分别隔离在 `research_v12/`、`output_v12/`。

```bash
cd '/mnt/e/量化/华闻期货'
/home/pc/miniconda3/envs/quant-research-wsl/bin/python -m unittest discover -s research_v12 -p 'test*.py'
/home/pc/miniconda3/envs/quant-research-wsl/bin/python -u research_v12/run12.py
/home/pc/miniconda3/envs/quant-research-wsl/bin/python -u research_v12/audit12.py
/home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v12/report12.py
```

训练命令已由本轮执行完毕；再次运行时仅在计划和产物哈希一致后复用检查点，不需要为看报告重训。最终清单记录新增脚本和结果哈希。
"""
    (ROOT/"第十二版数据结构诊断与改进实验报告.md").write_text(report, encoding="utf-8")
    print("报告、质量复核、正信号定位及两张图已生成", flush=True)


if __name__ == "__main__":
    main()
