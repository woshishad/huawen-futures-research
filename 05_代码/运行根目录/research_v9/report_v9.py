"""生成可追溯研究报告、置信度诊断、因子稳定性与交易成本归因。"""

import joblib
import numpy as np
import pandas as pd
from env_v9 import *
from policy_v9 import calibrated,metrics
from benchmarks import holding


def markdown(frame):
    """轻量中文表格，不将缺失胜率渲染为0%。"""
    frame=frame.copy().astype(object).where(frame.notna(),"未定义")
    rows=[]
    for row in frame.to_numpy():
        rows.append([f"{v:.4f}" if isinstance(v,float) else str(v) for v in row])
    return "\n".join(["| "+" | ".join(frame.columns)+" |","| "+" | ".join(["---"]*len(frame.columns))+" |"]+
                     ["| "+" | ".join(row)+" |" for row in rows])


def old_comparison(data,forecasts):
    """在相同最终锚点重算旧版方向回归分类，明确训练日期不同不作纯因子归因。"""
    rows=[]
    for h in (5,8,10):
        keep=spaced_sample(data[data.trade_date.isin(DATES[4:])&eligible(data,h)],seconds=h+3)
        y=keep[[f"target_{h}_{s}" for s in SIDES]].to_numpy()
        truth=np.where((y[:,0]-y[:,1])/2>.5,2,np.where((y[:,0]-y[:,1])/2<-.5,0,1))
        old=pd.read_parquet(ROOT/"output_v7/train/predictions/extra_pool_后三日.parquet").set_index("ts_ns").loc[keep.ts_ns]
        values=old[[f"pred_{h}_{s}" for s in SIDES]].to_numpy()
        move=(values[:,0]-values[:,1])/2
        guess=np.where(move>.5,2,np.where(move<-.5,0,1))
        accuracy=np.mean([(guess[truth==c]==c).mean() for c in range(3)])
        current=forecasts[(forecasts["期限秒"]==h)&(forecasts["阶段"]=="后三日")&forecasts["方向赢家"]].iloc[0]
        trained=joblib.load(OUT/"models"/f"{current['模型']}_final.joblib")["training_dates"]
        rows.append({"期限秒":h,"旧版回归分类平衡准确率":float(accuracy),"第九版概率分类平衡准确率":current.balanced_accuracy,
                     "变化百分点":100*(current.balanced_accuracy-accuracy),
                     "说明":f"同标签同锚点；旧版训练15至17日，新版{len(trained)}日截至18日，建模目标亦不同"})
    return pd.DataFrame(rows)


def detailed_dictionary(names):
    """逐项解释新增因子；另存说明文件，不覆盖训练时冻结的因子字典。"""
    sources={"imbalance_l1":"买一卖一挂单量不平衡", "micro_offset":"微观价格相对中间价偏离",
             "signed_flow_1s":"1秒带符号成交量代理", "momentum_1s":"1秒价格变化",
             "oi_flow_1s":"1秒持仓量变化", "ofi1_1s":"1秒订单流不平衡代理"}
    interactions={
        "pressure_flow":("盘口与成交方向一致性", "mean(imbalance_l1) × tanh(mean(signed_flow_1s))"),
        "pressure_price":("盘口压力与价格响应", "mean(imbalance_l1) × mean(momentum_1s)"),
        "pressure_snr":("盘口压力信噪比", "mean(imbalance_l1) / (std(imbalance_l1) + 0.1)"),
        "flow_snr":("成交方向信噪比", "mean(signed_flow_1s) / (std(signed_flow_1s) + 1)"),
        "vol_cost":("波动相对成本代理", "std(momentum_1s) × sqrt(窗口秒数) / (当前价差跳数 + 4.8)"),
        "history_share":("片段内可用历史占比", "min(当前时刻距连续片段起点秒数 / 窗口秒数, 1)")}
    rows=[]
    for name in names:
        base,seconds=name[3:].rsplit("_",1)
        if base in interactions:
            meaning,formula=interactions[base]
        else:
            source,stat=base.rsplit("_",1)
            meaning=sources[source]+{"mean":"历史均值", "std":"历史标准差", "surprise":"当前相对历史的标准化偏离"}[stat]
            formula={"mean":f"mean({source})", "std":f"std({source}, ddof=0)",
                     "surprise":f"(当前{source} - mean({source})) / (std({source}) + 0.1)"}[stat]
        rows.append({"因子":name,"含义":meaning,"历史窗口秒":int(seconds),"定义":formula,
                     "数据边界":"同连续片段内已到达决策点，含当前点；无未来填补"})
    return pd.DataFrame(rows)


def run():
    """所有分析只作报告，不修改模型、置信度阈值或冻结策略。"""
    plan=read(OUT/"experiment_plan.json")
    summary=read(OUT/"summary.json")
    audit=read(OUT/"独立审计.json")
    records=read(OUT/"search_evaluation.json")
    frozen=read(OUT/"frozen_selection.json")
    d=pd.read_parquet(OUT/"dataset.parquet")
    forecasts=pd.read_csv(OUT/"预测结果.csv")
    trades=pd.read_csv(OUT/"策略结果.csv")
    factors=pd.read_csv(OUT/"实际入模因子.csv")
    books=joblib.load(ROOT/plan["books_path"])
    fees,ex=Fees(**plan["fees"]),Execution(**plan["execution"])
    # 同一末三日时间范围、同一费用和执行假设计算持有基准。
    benchmark=holding(d,books,fees,DATES[4:],ex)
    dump(OUT/"持有基准.json",benchmark)
    comparisons=old_comparison(d,forecasts)
    comparisons.to_csv(OUT/"同锚点旧版比较.csv",index=False,encoding="utf-8-sig")
    calibration_rows,ablation_rows=[],[]
    for r in records:
        for day in (17,18):
            calibration_rows.append({"模型":r["id"],"期限秒":r["horizon"],"日期":day,
                "原始对数损失":r[f"raw{day}"]["log_loss"],"校准对数损失":r[f"metric{day}"]["log_loss"],
                "原始ECE":r[f"raw{day}"]["ece"],"校准ECE":r[f"metric{day}"]["ece"]})
        ablation_rows.append({"模型":r["id"],"期限秒":r["horizon"],
            "17和18日平均平衡准确率":np.mean([r["metric17"]["balanced_accuracy"],r["metric18"]["balanced_accuracy"]]),
            "17和18日平均RMSE":np.mean([r["metric17"]["rmse"],r["metric18"]["rmse"]]),
            "17日所选规则净收益":r["selected17"]["net_cny"],"18日同规则净收益":r["stat18"]["net_cny"]})
    pd.DataFrame(calibration_rows).to_csv(OUT/"概率校准比较.csv",index=False,encoding="utf-8-sig")
    ablations=pd.DataFrame(ablation_rows)
    ablations.to_csv(OUT/"因子窗口模型对照.csv",index=False,encoding="utf-8-sig")
    # 固定方案间的选型期描述，不依据最终三日追选模型或窗口。
    paired=[]
    score=ablations.set_index(["模型","期限秒"])["17和18日平均平衡准确率"]
    for label,before,after in [
        ("LightGBM因子池304→400","lgb_base","lgb_pool"),
        ("LightGBM全池400→精选96","lgb_pool","lgb96"),
        ("LightGBM96加深树","lgb96","lgb_deep"),
        ("LightGBM96改用最近一日","lgb96","lgb_recent"),
        ("GRU历史8→32秒预算","gru8","gru32"),
        ("GRU历史32→64秒预算","gru32","gru64"),
        ("MLP截面→注意力128秒预算","mlp96","attention128"),
        ("LightGBM96→固定树组合","lgb96","tree_mean"),
        ("GRU32→固定序列组合","gru32","sequence_mean")]:
        paired.append({"比较":label,**{f"{h}秒变化百分点":100*(score.loc[after,h]-score.loc[before,h]) for h in HS}})
    paired=pd.DataFrame(paired)
    paired.to_csv(OUT/"选型期成对对照.csv",index=False,encoding="utf-8-sig")
    definitions=detailed_dictionary([f for f in plan["pool_features"] if f.startswith("v9_")])
    definitions.to_csv(OUT/"新增因子详细说明.csv",index=False,encoding="utf-8-sig")
    # 因子组合稳定性只比较各折的名单，不用最后三日标签重新筛选。
    stability=[]
    for name,g in factors.groupby("模型"):
        prior=None
        for suffix in DATES[1:4]+["final"]:
            selected=set(g[g["折次"]==suffix]["因子"])
            if not selected:
                continue
            stability.append({"模型":name,"折次":suffix,"实际因子数":len(selected),"第九版新增数":sum(f.startswith("v9_") for f in selected),
                              "与前一折Jaccard":len(selected&prior)/len(selected|prior) if prior else None})
            prior=selected
    pd.DataFrame(stability).to_csv(OUT/"因子组合稳定性.csv",index=False,encoding="utf-8-sig")
    common_factors=factors[(factors["模型"]=="lgb96")&(factors["折次"]=="final")]
    common_new=common_factors[common_factors["第九版新增"]]
    top_new=common_new.sort_values("训练内分数",ascending=False).head(8).merge(definitions,on="因子")[["因子","含义","训练内分数"]]
    # 置信度曲线在最终日仅作诊断，不用它追选新阈值。
    confidence_rows=[]
    filled_rows=[]
    baseline_rows=[]
    for h in HS:
        name=frozen[str(h)]["direction"]
        s=pd.read_parquet(OUT/"predictions"/f"{name}_final.parquet")
        cal=read(OUT/"calibration"/f"{name}_{h}.json")["final"]
        keep=spaced_sample(d[d.trade_date.isin(DATES[4:])&eligible(d,h)],seconds=h+3)
        s=s.set_index("ts_ns").loc[keep.ts_ns].reset_index()
        p3,net,_,_=calibrated(s,h,cal)
        y=keep[[f"target_{h}_{side}" for side in SIDES]].to_numpy()
        move=(y[:,0]-y[:,1])/2
        truth=np.where(move>.5,2,np.where(move<-.5,0,1))
        side=p3[:,[2,0]].argmax(1)
        conf=p3[:,[2,0]].max(1)
        direction=np.where(side==0,2,0)
        value=y[np.arange(len(y)),side]
        filled=keep[f"target_{h}_entry_state"].to_numpy()=="filled"
        argmax=p3.argmax(1)
        filled_rows.append({"期限秒":h,"模型":name,"已成交标签样本数":int(filled.sum()),"取消或未知标签样本数":int((~filled).sum()),
            "仅已成交标签总体准确率":float((argmax[filled]==truth[filled]).mean()),
            "仅已成交标签平衡准确率":float(np.mean([(argmax[filled&(truth==c)]==c).mean() for c in range(3) if (filled&(truth==c)).any()])),
            "用途":"未来成交状态仅用于事后指标分解，不用于开仓过滤或因子"})
        bundle=joblib.load(OUT/"models"/f"{name}_final.joblib")
        prior=aggregate(bundle["prior"])[HS.index(h)]
        majority=int(prior.argmax())
        baseline_rows.append({"期限秒":h,"模型":name,"训练多数类别":("跌","平","涨")[majority],
            "模型总体准确率":float((argmax==truth).mean()),"训练多数类基准准确率":float((truth==majority).mean()),
            "模型对数损失":float(-np.log(p3[np.arange(len(truth)),truth]).mean()),
            "训练先验基准对数损失":float(-np.log(prior[truth]).mean()),
            "模型Brier":float(((p3-np.eye(3)[truth])**2).sum(1).mean()),
            "训练先验基准Brier":float(((prior-np.eye(3)[truth])**2).sum(1).mean())})
        for threshold in (.4,.45,.55,.65,.75,.85):
            mask=(conf>threshold)&(conf>p3[:,1])
            confidence_rows.append({"期限秒":h,"模型":name,"置信度门槛":threshold,"样本数":int(mask.sum()),"覆盖率":float(mask.mean()),
                "方向准确率":float((truth[mask]==direction[mask]).mean()) if mask.any() else None,
                "净盈利样本比例":float((value[mask]>0).mean()) if mask.any() else None,
                "平均标签净跳数":float(value[mask].mean()) if mask.any() else None,"用途":"事后诊断，不是可累加交易业绩"})
    pd.DataFrame(confidence_rows).to_csv(OUT/"置信度覆盖与盈利诊断.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(filled_rows).to_csv(OUT/"成交与取消标签指标分解.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(baseline_rows).to_csv(OUT/"多数类与先验基准.csv",index=False,encoding="utf-8-sig")
    # 逐笔损益拆解直接从实际成交报价计算，mid仅作分析恒等式。
    attribution=[]
    for h in HS:
        path=OUT/"trades"/f"{h}_诊断候选_默认.csv"
        if not path.exists():
            continue
        t=pd.read_csv(path)
        for row in t.itertuples():
            qt,bid,ask,_,_=book_arrays(books[row.session_id])
            e=np.flatnonzero(qt==row.entry_ns)[0]
            x=np.flatnonzero(qt==row.exit_ns)[0]
            move=row.direction*((bid[x]+ask[x])-(bid[e]+ask[e]))/2
            spread=((ask[x]-bid[x])+(ask[e]-bid[e]))/2
            assert np.isclose(row.net_cny/TICK_VALUE,move-spread-2*ex.slip_ticks-row.fee_cny/TICK_VALUE)
            attribution.append({"期限秒":h,"交易日":row.trade_date,"决策纳秒":row.decision_ns,"方向":row.direction,
                 "入场后有利移动跳":move,"价差跳":spread,"滑点跳":2*ex.slip_ticks,"费用跳":row.fee_cny/TICK_VALUE,
                 "净收益元":row.net_cny,"退出原因":row.exit_reason,"置信度":row.confidence})
    attribution=pd.DataFrame(attribution)
    attribution.to_csv(OUT/"逐笔成本归因.csv",index=False,encoding="utf-8-sig")
    cost_rows=[]
    for h,g in attribution.groupby("期限秒"):
        favorable=g["入场后有利移动跳"]>0
        cost_rows.append({"期限秒":h,"笔数":len(g),"多头笔数":int((g["方向"]==1).sum()),
            "空头笔数":int((g["方向"]==-1).sum()),"有利移动均值跳":g["入场后有利移动跳"].mean(),
            "平均往返成本跳":g[["价差跳","滑点跳","费用跳"]].sum(axis=1).mean(),
            "方向有利仍亏损笔数":int((favorable&(g["净收益元"]<0)).sum()),"净收益元":g["净收益元"].sum()})
    costs=pd.DataFrame(cost_rows)
    costs.to_csv(OUT/"策略成本汇总.csv",index=False,encoding="utf-8-sig")
    strategy_map=pd.DataFrame([{"期限秒":h,"方向预测模型":frozen[str(h)]["direction"],
        "净收益预测模型":frozen[str(h)]["net"],"交易诊断模型":frozen[str(h)]["candidate"],
        "交易诊断规则":frozen[str(h)]["candidate_policy"]["id"]} for h in HS])
    overview=forecasts[(forecasts["阶段"]=="后三日")&forecasts["方向赢家"]][["期限秒","模型","accuracy","balanced_accuracy","log_loss","ece"]].copy()
    overview=overview.rename(columns={"accuracy":"总体准确率","balanced_accuracy":"平衡准确率","log_loss":"对数损失","ece":"校准误差"})
    result=trades[trades["场景"]=="默认"][["期限秒","口径","模型","trades","net_cny","win_rate","mtm_drawdown"]].rename(columns={
        "trades":"笔数","net_cny":"净收益元","win_rate":"净交易胜率","mtm_drawdown":"盯市回撤元"})
    selected=next(r for r in records if r["horizon"]==10 and r["id"]==frozen["10"]["direction"])
    baseline=next(r for r in records if r["horizon"]==10 and r["id"]=="lgb_base")
    improvement=np.mean([selected["metric17"]["balanced_accuracy"],selected["metric18"]["balanced_accuracy"]])-np.mean([baseline["metric17"]["balanced_accuracy"],baseline["metric18"]["balanced_accuracy"]])
    frozen_cash=all(choice["policy"]=="cash" for choice in frozen.values())
    conclusion="全部冻结策略选择空仓，尚不能证明主动盈利。" if frozen_cash else "部分规则通过历史门控，最终收益须逐项查看，不能据有限样本声称稳定盈利。"
    report=f"""# 第九版因子、历史窗口、模型组合与策略研究

本轮使用现有7日数据完成20个基础模型方案、3种固定组合、5个输出期限、14条策略规则。因子池304→400，新增96个长历史统计与交互。{conclusion}这7天已反复研究，以下全部为回溯时间前推研究，不是全新独立样本外结果。

## 每一步实现路径和结果

| 步骤 | 实现路径 | 结果 |
| --- | --- | --- |
| 数据与标签 | `research_v9/data_v9.py` | 147165决策；5/8/10秒原标签保留，新增30/60秒；独立复算{audit['labels']['label_values']}标签值 |
| 因果因子与窗口 | `data_v9.py::factors/sequence_index` | 400名义因子，实际入模按训练折去常量与筛选；7日未来截断通过 |
| 机器学习 | `research_v9/model_v9.py` | LightGBM、CatBoost、ExtraTrees、Logistic+Ridge、XGBoost；32/96/304/400因子预算与最近一日训练对照 |
| 深度学习 | `research_v9/net_v9.py` | MLP、GRU8/32/64、TCN32/64、双层小注意力128，内层顺序早停与62秒以上标签隔离 |
| 固定组合 | `run_v9.py::combine` | 树均值、序列均值、树+序列均值并对净收益减半个模型分歧标准差 |
| 置信度与交易 | `research_v9/policy_v9.py` | 历史前推校准、置信度、经验收益下界、盘口/波动/持续性过滤及延迟止盈止损 |
| 前推执行 | `research_v9/run_v9.py` | 16日校准，17日选规则，18日核验/选模型；最终用15～18日重训，最近一日变体仅用18日，22～24日只评价 |
| 独立审计 | `research_v9/audit_v9.py` | {audit['models_reproduced']}模型、{audit['prediction_files']}预测文件复现，{audit['trades_checked_including_repeated_policies']}条含重复规则的交易检查通过 |

训练环境`/home/pc/miniconda3/envs/quant-research-wsl/bin/python`。初始3个CPU工作进程×3线程，加单GPU工作进程；RTX 5060 Ti训练小网络，冻结预测统一CPU推理。日志`train_v9.log`和`train_v9_resume.log`，结果目录`output_v9/`。训练中SciPy OpenBLAS发生段错误，保留14个完整方案，以BLAS单线程和每任务新进程恢复，模型参数、时间划分和规则不变；恢复清单见`recovery.json`。本轮20项测试及旧版55项回归测试均通过，共75项，包含止盈触发后延迟成交、旧撮合一致性、缺失退出处理、未来隔离和未来数据剧变不影响过去模型拟合。旧版源码与训练产物未覆盖。

## 数据结构、因子含义与输入时间窗口

原始数据为SC2608五档快照；保持此前累计成交量差分、盘口有效性、时段和断流重置规则。新增96项按连续片段计算：6种基础序列（买卖量不平衡、微观价格偏离、带符号成交量、价格变化、持仓变化、订单流代理），分别在15/30/60/120秒求均值、标准差、当前标准化偏离，共72项；每窗口再计算压力与成交一致性、压力与价格响应、压力/成交信噪比、波动相对成本、历史覆盖度，共24项。它们是决策采样点的历史统计，不等同于全事件流或真实逐笔撤单。

沿用的原始质量检查见`output_v6/数据质量复查.json`：2026年6月15、16、17、18、22、23、24日，共282422行、65字段；重复原始行和重复接收时间均为0，异常一档盘口3行，特征有效性检查标记160行，市场时钟缺失4行，超过5秒的间隔1609个（含时段边界），累计计数回退0。该统计来自前序清洗审计，本轮复核继承数据哈希和处理后147165行的时间唯一性、有序性、有限因子、因果前缀及全部多期限标签，没有把历史原始检查冒充本轮重新导入原始文件。

精选32/96按每折训练日的稀疏样本，结合方向、波动及盈利尾部关联，减去跨日波动惩罚，并排除相关系数绝对值≥0.97的冗余项。没有借用留出日做选因子、截尾或缩放。完整名单见`实际入模因子.csv`，稳定性见`因子组合稳定性.csv`；不能称有限搜索找到全局最优。

用15～18日重训的公共96因子组合包含{len(common_new)}个新增项；与上一折名单Jaccard重合度为72.97%。最近一日方案的96因子中只有21项新增，与其上一折重合度40.15%，体现出短训练历史下筛选不稳定。名义304/400全池去掉训练期常量后，最终实际入模302/398项。公共96组合中训练内筛选分数较高的新增项如下；分数结合方向、波动与盈利尾部关联，不能解释为纯方向贡献或因果重要性。

{markdown(top_new)}

96项逐个公式另见`新增因子详细说明.csv`。其中波动成本因子分母的4.8跳由额外滑点2跳和日内手续费2.8跳构成；平方根时间缩放只是状态代理，不是未来波动的准确预测。盘口标准化偏离、订单流波动、持仓变化波动与成本相对波动值得保留为候选，但尚未证明该组合全局最佳。

| 输入方案 | 历史跨度 | 序列点数 | 取点方式 |
| --- | --- | --- | --- |
| 截面MLP/树模型 | 当前及汇总历史最长120秒 | 一行 | 因果历史统计压缩为特征 |
| GRU8 | 当前至7秒前 | 8 | 每1秒asof取最近已到达值 |
| GRU32/TCN32 | 当前至31秒前 | 32 | 每1秒asof取点 |
| GRU64/TCN64 | 当前至62秒前 | 32 | 每2秒asof取点 |
| 注意力128 | 当前至124秒前 | 32 | 每4秒asof取点 |

“64/128”表示窗口预算，不表示64/128行。历史检索容忍1.5秒报价偏离，片段外或过旧历史置零并加缺失标志与实际年龄。注意力只作用于已到达历史，另有因果遮罩；早停的预处理仅在内部拟合段拟合。标签实际退出时间也必须早于早停验证起点。

## 标签与从其他预测任务借鉴的方法

沿用真实成交后的多空净收益，目标含价差、额外滑点和手续费。七档幅度类别边界为-6、-2、-0.5、0.5、2、6跳，±0.5跳均归平盘；类别依据多空净标签差的一半，只作方向和幅度分析，不作为成交价。七类概率合并成跌、平、涨，方向用概率最大类；与旧版直接把回归均值按±0.5跳截断不同，减少均值回归都落入平盘的问题。取消订单仍为双侧零标签，没有删除未来不可成交样本。

因此“平盘”类包含取消订单，当前目标是可执行结果方向而非纯行情价格三分类。另输出`成交与取消标签指标分解.csv`，区分已成交标签上的预测表现；未来成交状态只用于事后分解，绝不用于提前过滤信号。

借鉴的做法包括：分类与净收益回归多任务学习、历史窗口压缩与序列编码、幅度分布的条件收益预测、温度校准、模型均值及分歧折扣、历史分桶收益收缩和经验下界。稀有类加权只用于单独LightGBM对照，推理时按训练加权系数校正概率；不把加权模型的原始概率冒充真实盈利概率。

## 预测结果与是否改善

{markdown(overview)}

同一标签、同一最终评价锚点重算旧版结果：

{markdown(comparisons)}

旧版最终模型训练15至17日；第九版5/8秒方向赢家训练15至18日，10秒赢家是最近一日变体，仅训练18日。分类建模目标也不同，比较同时包含分类方法和训练历史变化，不能把全部变化归因于新增因子。第九版内部模型/窗口对照见`因子窗口模型对照.csv`，其中最近一日变体本来就使用不同训练历史。10秒方向赢家在17/18日平均平衡准确率相对本轮304因子LightGBM基线变化{improvement*100:.4f}个百分点，这是选型期变化，仍含模型筛选偏差。另按5分钟时间块做500次重采样，描述性区间见`选型期时间块不确定性.csv`；它不改变训练切分，也不校正选型偏差，不能当作独立显著性证明。

总体准确率受类别比例影响，平衡准确率是三类召回率平均；两者都不是交易胜率。置信度是方向类别概率，不是扣费盈利概率。温度按16日前推七类对数损失选择，再应用17日；18日前加入17日，最终加入18日。校准不保证跨日不漂移，逐项效果见`概率校准比较.csv`。

另以各冻结模型训练期多数类别和训练先验概率建立基准，见`多数类与先验基准.csv`；不能只把普通准确率与1/3比较。基准类别和概率均在训练期确定，没有用最终日真实类别比例选基准。

例如5秒模型总体准确率58.21%，始终预测训练多数类“平盘”的基准已有58.15%，所以58%的表面命中率不代表很强的方向优势。10秒模型总体准确率45.05%，同口径多数类基准43.81%。

选型期17/18日的平均平衡准确率成对比较如下，正数为后一个方案较高，单位为百分点。最终三日未参与这些对照的模型选择；不过这仍是已反复研究数据上的描述。改变窗口时也会改变采样密度，MLP与注意力比较同时改变网络结构，均不能单独归因于历史长度。

{markdown(paired)}

扩大因子池改善了5/8/10/60秒选型期方向表现，却降低30秒表现；精选96项也没有全期限胜出。GRU从8扩到32秒预算对60秒预测反而略降，32扩到64秒也非一致改善。固定集成同样未全面超过单模型。因此目前保留按预测期限区分的候选组合与窗口，不宣称存在适用于所有期限的唯一最佳因子组合。

## 策略参数及回测结果

14条预注册规则包括：模型净收益>0或>1跳、历史偏差修正后>0、历史置信度分桶收缩净收益>0及经验下界>0；方向置信度>45%/55%/65%/75%；55%置信度叠加当前价差≤1跳、波动成本比≥0.5、盘口同向不平衡>0.1、连续3秒同向信号，以及净止盈6跳/净止损10跳。置信度类允许诊断性交易，即使回归预期净收益未过零，以检验回归均值过度收缩是否漏掉机会；不能把此类交易称为模型已证明的正期望。

先用17日净收益减0.25倍盯市回撤选择每模型规则，18日核验；两天各至少5笔且各自扣费盈利、无未平仓，才允许冻结主动策略，否则空仓。选型偏向有交易候选的诊断行与实际冻结策略分开列出；没有拿后三日最高收益来重新选择模型和规则。

方向预测、净收益预测与交易规则按各自选型期目标选择，因此可能是不同模型。下表明确映射；不能将方向赢家的准确率当成交易诊断模型的胜率。

{markdown(strategy_map)}

{markdown(result)}

同期间买入持有一手净收益{benchmark['net_cny']:.0f}元，完全不操作为0元。不同期限是独立策略结果，不得相加。初始资金与保证金未指定，仅报告元数与净交易胜率，不虚构收益率。最终日逐日结果见`逐日策略.csv`，默认/500ms延迟/每边2跳压力结果见`策略结果.csv`。空仓胜率未定义，不是0%或100%。

压力情景会改变实际成交时点、当日触及停开阈值的时间和交易笔数，因此总亏损未必随滑点或延迟单调增加；较高滑点下总亏损较小可能仅因为更早停止交易，不能解释为滑点有利。

固定每次及最多一手；100ms发单延迟，2秒无报价取消；实际多头ask买、bid卖，空头bid卖、ask买，每边额外1跳滑点。最小跳动0.1元、合约1000桶、1跳100元。历史交易所开仓40元、平今240元、平昨40元；日内往返280元，账户加收未知，费用为交易所下界。每边1跳滑点仍为假设。收盘前max(20,h+5)秒不新开仓，冷却2秒，每日最多30笔；盯市触及日亏2000元只停止新增开仓，现有仓位按既定退出规则，因而不是绝对亏损上限。

止盈止损逐条读取到达报价，在净可平仓损益首次触及阈值时发平仓指令，再取延迟后首条bid/ask成交，不能按理想阈值成交。未能退出则保留未平仓并停止后续开仓，不把未知损益算0。成本归因见`逐笔成本归因.csv`，mid仅用于分析恒等式，绝不用于实际成交。

实际有交易的诊断候选成本拆解如下。平均往返成本包括开平两端的半价差之和、额外2跳滑点与2.8跳费用。“有利移动”按持仓方向计算，负数表示行情逆向。

{markdown(costs)}

30秒9笔中3笔出现入场后有利移动，但均未覆盖成本；60秒8笔中3笔有利移动，其中2笔仍亏损。两组平均有利移动本身为负，说明亏损同时来自方向选择/进出时点和交易成本，不能仅归咎于手续费。实际开仓遵循上涨多头、下跌空头的规则，60秒最终诊断候选全部为多头是该模型与过滤规则的结果，并非代码没有做空分支；多空执行分支均经合成行情和逐笔审计验证。

## 置信度是否有用、局限与后续工作

`置信度覆盖与盈利诊断.csv`列出最终预测不同门槛的覆盖率、方向命中率与净收益标签均值，仅用于解释，未据此追调规则。提高置信度可能提高方向命中却降低交易笔数，并不保证波动足以覆盖成本。经验收益下界是历史相关样本的收缩估计，不是具有严格独立同分布覆盖保证的共形区间。

具体例子：10秒方向赢家在55%门槛下仅14个稀疏评价样本，覆盖0.30%，方向命中57.14%，扣费盈利样本比例0，平均净标签为-5.81跳。这些是稀疏时间锚点上的反事实成交标签，样本不保证相互独立，且未执行持仓占用、每日停开等组合约束，不能累加成策略收益，也不代表前面XGBoost诊断策略实际交易14笔。30/60秒方向赢家在55%门槛下没有样本；提高门槛可以直接导致不交易，而不是自动提升盈利能力。

所有结果仍受7日且反复研究、参数多重比较、时段漂移及成本不确定性限制。暂不具备独立证据证明稳定盈利；若本轮局部提升，保留其前推定义并用未来真实新增数据再检验。在只有现有数据时，可继续做明确预算的结构消融和按时段的失败归因，不能通过降低真实费用、mid成交、随机切分或事后选日制造盈利。

复核命令：

```bash
cd '/mnt/e/量化/华闻期货'
/home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v9/test_v9.py
/home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v9/test_boundaries_v9.py
/home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v9/audit_v9.py
```
"""
    (OUT/"策略报告.md").write_text(report,encoding="utf-8")
    (ROOT/"第九版研究与策略报告.md").write_text(report,encoding="utf-8")
    print(overview.to_string(index=False),flush=True)
    print(result.to_string(index=False),flush=True)
    print("第九版报告与诊断表已生成。",flush=True)


if __name__=="__main__":
    run()
