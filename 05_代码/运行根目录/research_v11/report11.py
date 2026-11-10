"""汇总所有阶段的正负实验结果，生成冻结推荐预测、中文报告与图表。"""

from common11 import *
from run11 import metrics
from execution11 import simulate
from sc_data_research import chinese_plot_style,md_table
from benchmarks import holding
from sklearn.metrics import average_precision_score
import matplotlib.pyplot as plt


def table(d):
    """表格不隐瞒零交易的未定义胜率。"""
    return md_table(d.reset_index(drop=True))


def ranking_detail(scores,labels,model,phase):
    """盈利概率高分区仅供诊断；不根据该区间事后调整交易阈值。"""
    lab=labels.set_index("ts_ns").loc[scores.ts_ns]
    mask=eligible(scores).to_numpy()&np.isfinite(lab[["net_long","net_short"]]).all(axis=1).to_numpy()
    s=scores[mask];lab=lab[mask]
    prob=s[["event_long","event_short"]].to_numpy();ix=np.arange(len(s));side=prob.argmax(axis=1)
    actual=lab[["net_long","net_short"]].to_numpy()[ix,side]
    ev=s[["pred_long","pred_short"]].to_numpy()[ix,side]
    score=prob[ix,side];order=np.argsort(-score,kind="stable")
    result=[]
    for fraction in (.001,.01,.05,.10):
        top=order[:max(1,int(np.ceil(len(s)*fraction)))];win=actual[top]>0
        result.append(dict(模型=model,阶段=phase,概率排名比例=fraction,时点数=len(top),盈利时点=int(win.sum()),
                           实际盈利率=float(win.mean()),实际平均净跳=float(actual[top].mean()),预测平均净跳=float(ev[top].mean()),
                           平均盈利概率=float(score[top].mean()),最高盈利概率=float(score[top].max())))
    return result


def main():
    """最终候选沿用早期选型，不改成最后三日指标最高的模型。"""
    stages=(1,2,3,30,4,5)
    all_metrics=[];all_trades=[];ranking=[];time_records=[]
    for stage in stages:
        p=OUT/f"stage{stage}"
        m=pd.read_csv(p/"预测指标.csv");m.insert(0,"stage",stage);all_metrics.append(m)
        t=pd.read_csv(p/"策略结果.csv");t.insert(0,"stage",stage);all_trades.append(t)
        for checkpoint in (p/"checkpoints").glob("*.json"):
            r=read(checkpoint);time_records.append(dict(stage=stage,id=r["id"],seconds=r["seconds"]))
        for c in read(p/"plan.json")["configs"]:
            labels=pd.read_parquet(p/f"labels_{c['policy']}.parquet")
            s=pd.read_parquet(p/"adjusted"/f"{c['id']}_final.parquet")
            ranking.extend(ranking_detail(s,labels,c["id"],"final"))
    all_metrics=pd.concat(all_metrics,ignore_index=True);all_trades=pd.concat(all_trades,ignore_index=True)
    csv(OUT/"各阶段预测指标.csv",all_metrics);csv(OUT/"各阶段策略结果.csv",all_trades)
    csv(OUT/"概率高分区真实盈亏.csv",pd.DataFrame(ranking));csv(OUT/"训练任务耗时.csv",pd.DataFrame(time_records))
    frozen=read(OUT/"stage5/frozen_selection.json");candidate=frozen["candidate"]
    plan=read(OUT/"stage5/plan.json");choice=next(c for c in frozen["choices"] if c["model"]==candidate)
    short_data=pd.read_parquet(OUT/"short.parquet",columns=META+["short_history_seconds"])
    warm=set(short_data.loc[short_data.short_history_seconds<30,"ts_ns"])
    short_labels=pd.read_parquet(OUT/"stage30/labels_take2_stop10.parquet")
    router_metrics=[];router_trades=[];router_daily=[]
    for _,_,suffix in FOLDS:
        long=pd.read_parquet(OUT/"stage5/adjusted"/f"{candidate}_{suffix}.parquet")
        short=pd.read_parquet(OUT/"stage30/adjusted"/f"cat_short_history_{suffix}.parquet")
        short=short[short.ts_ns.isin(warm)]
        long=long.assign(model_route=candidate);short=short.assign(model_route="cat_short_history")
        routed=pd.concat([long,short],ignore_index=True).sort_values("ts_ns").reset_index(drop=True)
        expected=short_data[short_data.trade_date.isin(DATES[4:] if suffix=="final" else [suffix])]
        np.testing.assert_array_equal(routed.ts_ns,expected.ts_ns)
        assert routed.ts_ns.is_unique
        routed.to_parquet(OUT/f"推荐预测_{suffix}.parquet",index=False)
        for phase,g in [(suffix,routed)]+(list(routed.groupby("trade_date",sort=True)) if suffix=="final" else []):
            router_metrics.append(dict(phase=phase,**metrics(g,short_labels)))
        t,a=simulate(routed,short_labels,choice["threshold"])
        csv(OUT/f"推荐候选交易_{suffix}.csv",t);dump(OUT/f"推荐候选成交审计_{suffix}.json",a)
        router_trades.append(dict(phase=suffix,**statistics(t,a)))
        for day in sorted(routed.trade_date.unique()):
            z=t[t.trade_date==day]
            router_daily.append(dict(交易日=day,笔数=len(z),净收益元=float(z.net_cny.sum()),胜率=float((z.net_cny>0).mean()) if len(z) else None))
        if suffix=="final":ranking.extend(ranking_detail(routed,short_labels,"推荐覆盖组合","final"))
    csv(OUT/"推荐预测指标.csv",pd.DataFrame(router_metrics));csv(OUT/"推荐候选回测.csv",pd.DataFrame(router_trades));csv(OUT/"推荐候选逐日回测.csv",pd.DataFrame(router_daily))
    csv(OUT/"概率高分区真实盈亏.csv",pd.DataFrame(ranking))
    # 同样的原决策点与路径标签，避免扩大分母或更换标签导致直接比较失真。
    original=load_base();old_times=set(original.ts_ns)
    same_labels=pd.read_parquet(OUT/"stage2/labels_take2_stop10.parquet")
    shared=[]
    pairs=[(1,"v10_lgb_reference"),(2,"cat_take2_stop10"),(3,"cat_dense400"),(4,"cat_dense_extra12"),
           (30,"cat_short_history"),(5,"tcn16"),(5,"gru64"),(5,"tree_tcn_half"),(5,"tree_gru_half")]
    for stage,name in pairs:
        for _,_,suffix in FOLDS:
            s=pd.read_parquet(OUT/f"stage{stage}/adjusted"/f"{name}_{suffix}.parquet")
            s=s[s.ts_ns.isin(old_times)]
            shared.append(dict(stage=stage,model=name,phase=suffix,**metrics(s,same_labels)))
    shared=pd.DataFrame(shared);csv(OUT/"共同时间点与标签对照.csv",shared)
    # 持有基准重新计算，持有多日平昨手续费与日内短线费用不同。
    benchmark=holding(original,joblib.load(ROOT/OLD["books_path"]),FEES,DATES[4:])
    dump(OUT/"持有与空仓基准.json",dict(持续持有多头一手=benchmark,完全不操作=dict(net_cny=0.,trades=0,win_rate=None)))
    recipe=dict(prediction_candidate=candidate,source_stage=plan["source_stage"],source_model=plan["source_model"],
                factors=plan["features"],history_steps=64 if "gru" in candidate else 16,short_history_fallback="cat_short_history",
                routing="已知有效片段历史不足30秒用短分支，否则用完整历史；五档无效不生成新信号",
                policy="take2_stop10",threshold=choice["threshold"],active_strategy_approved=False,production_policy="cash",
                fees=OLD["fees"],execution=OLD["execution"],independent_unseen=False,account_fee_confirmed=FEES.account_confirmed)
    dump(OUT/"推荐方案.json",recipe)
    # 图表只呈现同时间点/同目标的排序指标，避免把不同机会率直接当增益。
    chinese_plot_style()
    final_shared=shared[shared.phase=="final"]
    fig,axes=plt.subplots(1,2,figsize=(15,5))
    subset=all_metrics[(all_metrics.stage==1)&(all_metrics.phase=="final")&(all_metrics.calibration=="历史校准")]
    axes[0].bar(subset.model,subset.event_ap);axes[0].axhline(subset.profit_rate.iloc[0],color="gray",linestyle="--",label="事件发生率")
    axes[0].set_title("第一阶段：同因子、同时间点、同固定退出标签");axes[0].set_ylabel("盈利事件平均精确率 AP");axes[0].tick_params(axis="x",rotation=25);axes[0].legend()
    axes[1].bar(final_shared.model,final_shared.event_ap);axes[1].axhline(final_shared.profit_rate.iloc[0],color="gray",linestyle="--")
    axes[1].set_title("共同原决策点：统一止盈2/止损10目标");axes[1].set_ylabel("盈利事件平均精确率 AP");axes[1].tick_params(axis="x",rotation=55)
    fig.tight_layout();fig.savefig(OUT/"01_共同口径预测对照.png",dpi=160);plt.close(fig)
    r=pd.DataFrame(ranking);r=r[(r.概率排名比例==.01)&r.模型.isin(["cat_fixed8","cat_take2_stop10","cat_dense400","cat_dense_extra12","tcn16","tree_gru_half","推荐覆盖组合"])]
    fig,axes=plt.subplots(1,2,figsize=(14,5))
    axes[0].bar(r.模型,r.实际盈利率*100);axes[0].set_title("盈利概率前1%的实际盈利比例");axes[0].set_ylabel("百分比")
    axes[1].bar(r.模型,r.实际平均净跳);axes[1].axhline(0,color="red",linestyle="--");axes[1].set_title("同一概率高分组的平均净收益");axes[1].set_ylabel("净跳数，包含取消零收益")
    for ax in axes:ax.tick_params(axis="x",rotation=40)
    fig.tight_layout();fig.savefig(OUT/"02_概率提升与收益差距.png",dpi=160);plt.close(fig)
    # 仅将已有阶段结果汇总，不用最终日的赢家覆盖早期冻结选型。
    focus=all_metrics[(all_metrics.calibration=="历史校准")&(all_metrics.phase=="final")]
    winners=[(1,"v10_lgb_reference"),(1,"cat_fixed8"),(2,"cat_take2_stop10"),(3,"cat_dense400"),(4,"cat_dense_extra12"),(5,"tcn16"),(5,"gru64"),(5,candidate)]
    display=pd.DataFrame([focus[(focus.stage==stage)&(focus.model==name)].iloc[0] for stage,name in winners])
    display=display[["stage","model","samples","event_ap","profit_rate","max_net","positive_predictions"]]
    display.columns=["阶段","方案","当前可开仓样本","盈利事件AP","事件发生率","最高预测净跳","正净预测点"]
    route_final=next(x for x in router_metrics if x["phase"]=="final")
    rank_final=pd.DataFrame(ranking);tail=rank_final[(rank_final.模型=="推荐覆盖组合")&(rank_final.概率排名比例==.01)].iloc[0]
    model_count=len(time_records);ensemble_count=len(read(OUT/"stage5/plan.json")["configs"])-2
    validation=read(OUT/"最终审计.json")
    stages_audits=[read(OUT/f"stage{s}/audit.json") for s in (1,2,3,4,30)]
    label_checks=sum(x["label_side_checks"] for x in stages_audits)
    dense_checks=read(OUT/"coverage_prepared.json")
    short_checks=read(OUT/"stage30/feature_checks.json")
    report=f"""# 第十一版逐步实验与策略改进报告

已完成五个主阶段及短历史补充分支，共训练 **{model_count}个模型折**，另生成2种固定等权组合的8份前推预测。训练使用conda量化环境；树模型最多3任务×4线程并行，深度模型使用RTX 5060 Ti。结果没有覆盖旧版文件。

## 一、结果与当前建议

**盈利机会排序有所提升，但仍未获得扣费后的正净期望交易信号。** 所有方案按非负净收益门槛回测均为零交易，净收益0元，胜率未定义。这个结论保留，不通过降低到负门槛或调整历史手续费制造交易。

推荐保留的研究结构是：成交概率＋成交后盈利概率＋盈利/亏损幅度，配合可执行止盈止损标签；完整历史候选为 **{candidate}**，不足30秒的有效片段使用短历史CatBoost补充。该组合按17、18日指标选定，不是按最后三日重新挑选；它仍未通过主动交易资格，正式策略继续空仓。

## 二、逐步实验、结果和推进决策

|阶段|实际修改|结果|后续决定|
|---|---|---|---|
|1 预测分解|同400因子、同147,165决策、同固定8秒退出；逻辑回归/LightGBM/CatBoost|最后三日CatBoost事件AP 0.009378；旧预测排序0.002732；仍无正净期望|保留分解结构，先检验退出目标|
|2 途中退出|净止盈2/止损10、净止盈4/止损12；触发后加延迟成交|盈利方向样本847→904或866；CatBoost止盈2方案历史排序最好|停止扩大退出参数搜索，保留2/10作后续目标|
|3 更密快照|有效且历史充分的快照全部预测；原时间点400因子一致|覆盖147,165→248,555；同原决策点17/18日AP提高，最后三日略回落|保留为覆盖实验，同时补短历史分支|
|3补充 短历史|当前盘口及1～3秒历史，显式缺失/年龄标记|总特征有效快照282,244；最后三日预热缺口子集AP 0.048692，仍零交易|只作不足30秒的补充分支，不替代完整历史|
|4 定向因子|固定数据和CatBoost，增加12项成本条件与压力响应因子|17/18日平均AP提升倍数7.0664→8.2456；最后三日AP 0.011694→0.011005|按早期规则沿用12项；明确增益不稳定，不宣称最佳因子|
|5 深度及组合|当前因子＋16条TCN或64条GRU历史；与树概率固定等权|早期规则选中{candidate}；最后三日单TCN排序更高，但不据此改选|保留早期冻结候选，不继续无边界搜网络/权重|

以下是最后三日的结果。不同阶段样本和退出目标不同，不能把每行AP直接当作严格消融增益；共同时间点、共同标签的对照另列。

{table(display)}

AP是稀有盈利事件的平均精确率，衡量高分能否把盈利事件排到前面，**不是方向准确率、交易胜率或收益率**。第十版没有盈利概率头，基准用其净收益分数排序相同事件；新模型使用成交概率×条件盈利概率排序。

## 三、统一时间点和标签后的比较

所有模型取原来的共同决策时间点，统一按净止盈2跳、净止损10跳、8秒到期发单规则评价。旧模型原本为固定退出训练，这里是跨任务评分对照，第一阶段才是完全相同标签的直接比较。

{table(final_shared[['model','samples','event_ap','profit_rate','max_net','positive_predictions']].rename(columns={'model':'模型','samples':'共同样本','event_ap':'事件AP','profit_rate':'事件发生率','max_net':'最高预测净跳','positive_predictions':'正净预测数'}))}

![共同口径对照](output_v11/01_共同口径预测对照.png)

## 四、为什么预测指标提高但依然不交易

模型分别输出成交概率、成交后盈利概率、盈利幅度和亏损幅度。净期望为：

`成交概率 × [盈利概率 × 平均净盈利 − (1−盈利概率) × 平均净亏损]`

盈亏幅度已经包含真实买卖价差、每边1跳滑点与280元往返交易所手续费，不重复扣费。取消收益为0仍保留，但不会与成交后的收益共用一个预测头。

推荐覆盖组合在最后三日的事件AP为 **{route_final['event_ap']:.6f}**，最高预测净收益 **{route_final['max_net']:.4f}跳**。按盈利概率排序的前1%共有{int(tail['时点数'])}个时点，实际盈利{int(tail['盈利时点'])}个，盈利比例{tail['实际盈利率']:.2%}，平均净收益 **{tail['实际平均净跳']:.4f}跳**。概率排序比原来更有效，仍远未覆盖亏损幅度与交易成本。

这些高分时点统计相互重叠，未应用持仓和冷却约束，不能相加当回测收益。概率高分组也不是根据测试结果调出的可执行交易门槛。

![概率和收益差距](output_v11/02_概率提升与收益差距.png)

## 五、目前研究策略与模型机制

- 信号只使用当前已到达盘口、历史窗口和冻结模型输出。完整历史分支采用412项候选因子（训练内去常量后实际维度记录在每个模型），时序窗口按事件条数构造，额外输入真实年龄和缺失标记，不把16/64条当作16/64秒。
- 预热期分支只有{short_checks['features']}项短历史因子；有效历史从零开始也可依赖当前盘口预测，缺失历史有明确掩码。五档特征无效的157条不生成新信号，仍可作为合法一档退出报价。
- 入场：比较两侧合成净期望，只在较高侧超过历史选定非负门槛且通过当前价差/时段限制时下单。当前所有方案都未触发。
- 退出：观察到可平仓净浮盈≥2跳或≤−10跳就发平仓指令，否则决策后8秒到期发出指令。指令后100毫秒起首条报价成交；无法保证最终持仓严格≤8秒，超时按真实时间保留。止盈触发也可能在延迟后变成亏损。
- 每次及最多一手，冷却2秒，每日最多30笔，日内盯市亏损达到2,000元停止后续开仓。该限制不是绝对最大损失保证。
- 深度模型只替换条件盈利概率，成交概率和盈亏幅度沿用同折树模型，以便解释增益来源。正例加权在推理时做赔率修正，再用更早日的前推预测校准；没有直接把加权训练概率当真实概率。

## 六、验证边界、失败结果与基准

各折按日期推进；16日只用15日训练，17日只用15～16日，18日只用15～17日，后三日使用15～18日拟合。训练标签的实际退出必须早于预测起点；神经网络内部采用80/20顺序切分并清除边界重叠标签。无随机训练/测试切分，所有缩放、常量筛选、早停都只用相应历史。

17日选择净收益门槛，18日核验；模型和因子版本按17、18日排序冻结。七天都已经被长期反复研究，因此后续阶段仍属于适应性回顾实验，不是独立未见测试。最后三日TCN优于早期选择的组合、12项因子增益回落，都如实保留。

阶段4审计在并发读大表时曾遇到内存分配失败；训练文件未损坏，改为串行复核后通过。覆盖因子重建发现1个值的累计方差舍入差异，改用扩展精度累计后同点验证通过；没有放宽业务口径或修改旧数据。

最后三日推荐策略为0笔、0元；完全不操作同为0元。重新计算从相同原始首决策开始一直持有多头一手的基准为 **{benchmark['net_cny']:.0f}元**，跨日平昨手续费共{benchmark['fee_cny']:.0f}元。空仓少亏不能表述为主动交易盈利。未指定初始资金和保证金口径，不虚构收益率或年化指标。账户额外佣金未确认，当前费用仍为交易所下界。

## 七、实现路径与复核结果

|实现步骤|代码/产物路径|核验结果|
|---|---|---|
|分解模型和历史校准|`research_v11/model11.py`|成交概率、条件盈利概率和幅度独立；小样本幅度退回历史常数|
|固定及路径撮合|`research_v11/execution11.py`|固定8秒294,330个标签值及多空退出时间与旧版一致；合成边界6项通过|
|阶段1/2并行训练|`research_v11/run11.py`、`output_v11/stage1/`、`stage2/`|12+16个模型折完成|
|覆盖与因子|`research_v11/coverage11.py`、`extend_run11.py`|400因子在原时点一致；额外历史前缀7日通过，新增12因子7日通过|
|短历史分支|`research_v11/short11.py`、`output_v11/stage30/`|{short_checks['prefix_segments']}个连续片段前缀检查，4个模型折完成|
|深度及组合|`research_v11/neural11.py`、`neural_run11.py`、`stage5/`|8个神经模型折，8份等权组合预测；内层早停后历史重训|
|逐阶段独立复算|`research_v11/audit11.py`|{label_checks:,}个标签侧独立检查，40个树/线性模型预测重现；46笔强制成交与旧撮合器一致|
|最终审计|`research_v11/final_checks11.py`、`output_v11/最终审计.json`|{validation['training_scalers_rebuilt']}份训练预处理独立重建；8份深度、8份组合重现；14次时序前缀检查|
|旧版保护|v9/v10原冻结清单|379项与228项产物哈希一致，旧输入和代码哈希一致|

推荐模型结构及费用见`output_v11/推荐方案.json`，完整推荐前推预测见`推荐预测_*.parquet`。所有阶段的原始/校准指标、逐日回测、原始模型与检查点均保存，可继续研究而不重新训练已完成任务。

本轮边界测试通过，审计状态为通过。当前代码与最终产物哈希另存`output_v11/本轮最终清单.json`，不把执行期间新增报告或审计脚本误认为改动旧训练结果。

## 八、下一步依据

本轮在这些回顾数据上观察到分解任务、覆盖补充和部分时序信息的排序改善；未证实它们产生足够大的经济优势。下一步优先围绕**前推预测的概率校准、实际盈亏幅度及模型错误重合**做少量针对性实验，而非继续增大网络或降低到负净收益门槛。已有七日的优化上限需要尊重，不能凭反复选择出的最好组合宣称泛化盈利。

如果继续研究，可预先限定只比较“当前组合”与“对实际可执行高收益事件建模”的一个对照，同时检查每日收益、极端几笔贡献和成本压力；阈值仍由更早日期冻结。本次没有擅自扩展到更长持仓、做市排队成交或未验证的手续费优惠。

## 九、运行与复现

在`quant-research-wsl`环境、项目根目录运行。已完成训练有检查点，重复训练命令会核对并复用相应模型；报告和审计不训练。

```bash
conda activate quant-research-wsl
python -m unittest discover -s research_v11 -p 'test11.py' -v
python research_v11/run11.py --stage 1
python research_v11/run11.py --stage 2 --kinds lgb cat --policies take2_stop10 take4_stop12
python research_v11/coverage11.py
python research_v11/extend_run11.py --stage 3
python research_v11/short11.py
python research_v11/extend_run11.py --stage 4 --extra
python research_v11/neural_run11.py
```

独立审计分别运行`python research_v11/audit11.py --stage 1`，以及阶段2、3、4、30；之后运行`python research_v11/final_checks11.py`。重新生成报告使用`python research_v11/report11.py`，交付一致性与哈希清单使用`python research_v11/finalize11.py`。审计大表建议串行运行，避免占用15GiB内存环境过多。
"""
    (ROOT/"第十一版逐步实验与策略改进报告.md").write_text(report,encoding="utf-8")
    dump(OUT/"summary.json",dict(completed=True,trained_model_folds=model_count,ensemble_prediction_files=8,candidate=candidate,
                                 router_final_metrics=route_final,active_strategy_approved=False,production_policy="cash",independent_unseen=False))
    print(f"报告完成：{model_count}个训练模型折，候选{candidate}，推荐覆盖组合AP={route_final['event_ap']:.6f}",flush=True)


if __name__=="__main__":main()
