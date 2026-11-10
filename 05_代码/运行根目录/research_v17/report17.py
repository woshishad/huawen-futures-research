"""Readable opportunity profiles, counterexamples and actual diagnostic outcomes."""

from common17 import *
from sc_data_research import chinese_plot_style
import matplotlib.pyplot as plt


def md(frame):
    columns=list(frame.columns)
    lines=["| "+" | ".join(columns)+" |","| "+" | ".join(["---"]*len(columns))+" |"]
    for row in frame.itertuples(index=False,name=None):
        cells=[]
        for x in row:
            cells.append("未定义" if pd.isna(x) else f"{x:.4f}" if isinstance(x,float) else str(x))
        lines.append("| "+" | ".join(cells)+" |")
    return "\n".join(lines)


def outputs(d,values):
    rows=d[d.opportunity_long|d.opportunity_short].copy()
    columns=["ts_ns","trade_date","session_id","entry_ns","best_net_long","best_net_short","opportunity_long","opportunity_short"]
    exported=rows[columns].reset_index(drop=True)
    exported["北京时间"]=pd.to_datetime(exported.ts_ns,unit="ns",utc=True).dt.tz_convert("Asia/Shanghai").astype(str)
    exported=pd.concat([exported,pd.DataFrame(values[rows.factor_row],columns=FEATURES)],axis=1)
    exported.to_parquet(OUT/"盈利时点全部438因子.parquet",index=False)
    exported["ts_ns"]=exported.ts_ns.astype(str)
    exported["entry_ns"]=exported.entry_ns.astype("Int64").astype(str)
    csv(OUT/"盈利时点全部438因子.csv",exported)
    meanings=describe_factors()
    csv(OUT/"438因子说明.csv",pd.DataFrame([dict(因子=f,含义=meanings.get(f,f)) for f in FEATURES]))


def plots(d):
    chinese_plot_style()
    check=pd.read_csv(OUT/"候选因子匹配效应复核.csv").query("phase=='check'")
    past=pd.read_csv(OUT/"仅事件前对照敏感性.csv").query("phase=='check'")
    compare=check.merge(past[["side","factor","past_only_effect"]],on=["side","factor"])
    fig,axes=plt.subplots(1,2,figsize=(16,7),constrained_layout=True)
    for ax,side in zip(axes,SIDES):
        g=compare[compare.side==side]
        y=np.arange(len(g))
        ax.barh(y-.16,g.matched_effect,height=.3,color="#327da8",label="前后匹配")
        ax.barh(y+.16,g.past_only_effect,height=.3,color="#bc6639",label="仅事件前匹配")
        ax.set_yticks(y,g.factor,fontsize=9)
        ax.axvline(0,color="#444444",linewidth=1)
        ax.set_xlim(-.5,.5)
        ax.set_title("多头机会" if side=="long" else "空头机会")
        ax.set_xlabel("匹配秩差：正值代表盈利片段该因子更高，负值更低")
        ax.legend(loc="lower left")
    fig.suptitle("后三日因子差异的对照敏感性：多数波动/位置差异减弱",fontsize=14)
    fig.savefig(OUT/"01_因子画像与对照敏感性.png",dpi=160)
    plt.close(fig)
    books=joblib.load(ROOT/OLD["books_path"])
    fig,axes=plt.subplots(2,3,figsize=(15,7),constrained_layout=True)
    examples=[]
    for i,side in enumerate(SIDES):
        for j,day in enumerate(CHECK):
            # First episode in each later day, no selecting the largest hindsight profit.
            row=d[d.trade_date.eq(day)&d[f"episode_first_{side}"]].iloc[0]
            q=books[row.session_id]
            q=q[(q.ts_ns>=row.ts_ns-30_000_000_000)&(q.ts_ns<=row.ts_ns+8_000_000_000)]
            x=(q.ts_ns-row.ts_ns)/1e9
            ax=axes[i,j]
            ax.step(x,q.bid_price1,where="post",label="bid",color="#327da8")
            ax.step(x,q.ask_price1,where="post",label="ask",color="#bc6639")
            ax.axvline(0,color="#444444",linestyle="--")
            ax.axvspan(0,8,color="#88ad88",alpha=.15)
            ax.set_title(f"{day} {'多' if side=='long' else '空'}：事后最佳净{row[f'best_net_{side}']:.1f}跳")
            ax.set_xlabel("相对决策时间（秒）")
            ax.set_ylabel("元/桶")
            examples.append(dict(date=day,side=side,decision_ns=str(int(row.ts_ns)),
                                 北京时间=str(pd.to_datetime(row.ts_ns,unit="ns",utc=True).tz_convert("Asia/Shanghai")),
                                 best_net_ticks=float(row[f"best_net_{side}"]),best_exit_ns=str(int(row[f"best_exit_ns_{side}"]))))
    axes[0,0].legend()
    fig.suptitle("每个后续交易日的首个多/空盈利片段：阴影为未来8秒，仅作事后诊断",fontsize=14)
    fig.savefig(OUT/"02_盈利机会盘口实例.png",dpi=160)
    plt.close(fig)
    csv(OUT/"图示机会索引.csv",pd.DataFrame(examples))


def main():
    assert read(OUT/"audit.json")["status"]=="通过"
    d,values=load()
    outputs(d,values)
    plots(d)
    prepared=read(OUT/"prepared.json")
    opportunities=pd.read_csv(OUT/"逐日机会与覆盖.csv")
    selected=pd.read_csv(OUT/"候选因子说明.csv")
    enrichment=pd.read_csv(OUT/"因子条件逐日富集.csv")
    later=enrichment[enrichment.phase=="check"]
    trades=pd.read_csv(OUT/"因子条件诊断回测.csv")
    effects=pd.read_csv(OUT/"候选因子匹配效应复核.csv")
    past=pd.read_csv(OUT/"仅事件前对照敏感性.csv")
    allpast=pd.read_csv(OUT/"全部因子仅事件前画像.csv")
    audit=read(OUT/"audit.json")
    chosen_rules=["long_01","long_03","long_07","short_08","short_13"]
    table=later[later.rule.isin(chosen_rules)][["rule","selected","captured","baseline","opportunity_rate","lift","recall","mean_existing_policy_net"]].copy()
    labels={"long_01":"多：120秒平均动量较低","long_03":"多：大幅低于当日VWAP","long_07":"多：180秒趋势/成本较低","short_08":"空：较高于当日VWAP","short_13":"空：120秒平均动量较高"}
    table["rule"]=table.rule.map(labels)
    table=table.rename(columns={"rule":"发现期冻结条件","selected":"符合时点","captured":"包含机会点","baseline":"基准机会率","opportunity_rate":"条件机会率","lift":"富集倍数","recall":"机会召回","mean_existing_policy_net":"原退出政策平均净跳"})
    for col in ("基准机会率","条件机会率","机会召回"):
        table[col]=table[col].map(lambda x:f"{x:.2%}")
    feature_names=[("long","v9_momentum_1s_mean_120"),("long","v13_trend_cost_180"),
                   ("short","v9_momentum_1s_mean_120"),("short","day_vwap_offset"),
                   ("long","v9_momentum_1s_std_120")]
    comparison=[]
    for side,factor in feature_names:
        a=effects[(effects.side==side)&(effects.factor==factor)&(effects.phase=="check")].iloc[0]
        p=past[(past.side==side)&(past.factor==factor)]
        comparison.append(dict(方向="多" if side=="long" else "空",因子=factor,
            后三日前后匹配差异=a.matched_effect,前四天仅事件前差异=float(p.loc[p.phase=="discovery","past_only_effect"].iloc[0]),
            后三天仅事件前差异=float(p.loc[p.phase=="check","past_only_effect"].iloc[0])))
    text=f"""# v17：八秒净盈利机会的因子画像

2026-09-18。对全部438个现有因子完成多空分别画像，前四天选择16个去相关候选，后三天复核；同时做匹配对照、仅事件前对照、18条固定条件的诊断回测和独立盘口核验。正式研究决策仍为空仓，未来最佳退出价只用于机会标签。

## 结论

**盈利机会确实有可描述的事前特征，但目前只找到弱的机会富集线索，尚未找到能直接盈利的特殊因子。**

相对更值得继续检验的是“此前持续走弱时出现的做多反弹机会”。过去120秒的一秒价格变动均值偏低，以及过去180秒趋势相对成本偏负，在后来日期和仅事件前对照中仍保留同向差异。空头的相反动量画像也存在，但本轮固定阈值没有提高其后三日机会率。

VWAP偏离在全市场阈值筛选中能富集机会，却在仅事件前局部对照中明显减弱，暂适合作为市场状态描述，不能当作精准入场触发。许多“历史波动较低”“接近高低点”的强差异依赖对照点选法，应降级，不可宣传为稳定规律。

## 机会定义与范围

沿用已清洗的SC2608七个交易日：2026-06-15、16、17、18、22、23、24，全部已参与既往研发。既有基础检查发现原始282,422条记录、无重复接收时间、4条市场时钟缺失、18条非连续竞价、3条一档无效、累计计数无回退，质量标记可以重叠。当前使用282,401条有效一档报价中的因子完整子集，本轮核对输入哈希、对齐时间戳与价差，并独立重算机会与执行；原始质量明细见[基础质量复核](../../04_实验结果/v12/基础质量复核.json)。原题要求3～5日，当前是扩展到7日的研究。

主口径为**决策后严格8秒内**曾出现扣费后的正净退出报价；同时保存“实际入场后8秒”的敏感性结果。入场取100ms延迟后首条报价，2秒超时，当前与入场价差不超过3跳，距固定收盘超过20秒；多ask开/bid平，空bid开/ask平，每边额外1跳。每跳100元，开仓40元、平今240元，往返280元。手续费沿用历史交易所下界，本轮没有联网重新核费，账户加收仍未确认。

```text
多头事后机会 = max(窗口内退出bid - 延迟入场ask - 两边滑点 - 手续费折算) > 0
空头事后机会 = max(延迟入场bid - 窗口内退出ask - 两边滑点 - 手续费折算) > 0
```

这是“事后曾存在盈利报价”，不是已经能预知或必然成交的盈利交易。最佳退出报价只用来定义研究标签、展示机会，不进入因子或实际回测。策略不能用未来是否入场成功作事前筛选。

原题的5～10秒规定预测标签期限，并未明确要求每笔交易必须在该期限内完成。这里严格8秒是本轮机会定义；实际诊断策略在决策后8秒到期发平仓指令，叠加延迟后成交可能超过8秒，报告分别保留两种含义。

共有{prepared['rows']:,}个开仓前已知合格、438因子完整时点；其中{prepared['unknown_labels']}个无法判定完整退出窗口，画像指标中单列未知，实际规则回测仍保留这些决策点。已确认机会共有 **{prepared['profit_unique']:,}个独特时点**，多头{prepared['profit_long']:,}、空头{prepared['profit_short']:,}，3个时点两侧先后都有盈利报价。

相邻同方向盈利点间隔不超过8秒合并成片段：多头{int(opportunities[opportunities.side=='long'].profit_episodes.sum())}段、空头{int(opportunities[opportunities.side=='short'].profit_episodes.sum())}段。它们仍不是严格独立样本或可独立实现的交易数。

当前域比v16的完整120秒共同域更宽：这里使用所有已有438因子完整的时点，没有强制完整120秒序列，因此样本数和机会数不能直接与v16相减解释成模型改进。缺少完整因子的原始快照未纳入本轮画像，覆盖边界明确保留。

## 如何比较盈利点与普通点

1. 全量画像：分别计算每个因子在多/空盈利点与非盈利点的四分位数、秩AUC，以及各日差异；仅作描述。
2. 去重画像：每个盈利片段只取第一个时点，不选未来净收益最大的起点。
3. 匹配对照：同日、同时段、正负300秒以内、当前价差相同、过去10秒波动同一分位档；每个片段最多3个非盈利对照，对照相隔至少8秒，并离任何同侧盈利点超过8秒。波动分位边界只用前四天拟合。
4. 候选选择：仅前四天画像，匹配差异绝对值至少0.08、至少20个片段、至少3/4日方向一致；按强度与跨日稳定性排序，发现期Spearman相关绝对值不超过0.9，每侧最多8项。阈值仅取前四天90%或10%分位。
5. 后三日复核：对已经冻结的因子和阈值评价机会率、召回率、实际退出收益；没有按后三日调阈值。两条排名靠前条件的交集也预先列入对照，不能看结果后任意拼条件。
6. 补充仅事件前对照：看到初步结果后专门排查事件后波动抬升的影响。它属于事后敏感性，不改变已经冻结的16项和阈值，结果全部保留。

匹配秩差定义为“盈利片段因子大于对照的比例减小于对照的比例”，先在片段内平均，再跨片段平均，取值[-1,1]。它不是准确率、回测收益、因果效应或出现机会的概率。

## 哪些因子仍值得关注

{md(pd.DataFrame(comparison))}

- `v9_momentum_1s_mean_120`：过去120秒内，每个已见时点的一秒价格变动跳数的平均值。做多侧偏低的画像在两种对照中方向一致；它刻画此前走弱，不代表已经观察到触底或反转。
- `v13_trend_cost_180`：过去180秒净价格变动跳数/当前成本代理。做多机会前更偏负；仅事件前差异在前四天较弱、后三天较大，不能说每个时期都同样稳定。
- `day_vwap_offset`：当前中间价相对截至当前累计VWAP的偏离，单位为跳。中间价这里只用于因子，不是成交价。低于VWAP的多头条件、高于VWAP的空头条件，在全市场后续日期有富集，但局部事件前区分力不足。
- 长历史动量/盘口流的标准差：前后匹配时普遍更低；仅事件前对照后，多头多项消失或反向。不能据此采用“越平静越应开仓”的规则。

补充的全部438因子仅事件前画像，还提示多头的 `v9_imbalance_l1_surprise_30/60`（当前一档不平衡相对自身过去30/60秒的标准化偏离）偏低，前四天与后三天方向一致。这是后验新线索，**未纳入原冻结阈值回测，也未验证独立盈利**。可能描述下跌过程中的卖盘压力变化，不足以证明卖压衰竭。

仅事件前对照也有自己的偏差：`session_progress`必然在较晚的事件时点更高，预热占比也可能随时间机械上升。因此这些时间/预热因子的高差异不作为经济信号。两种对照都不是随机实验，需要结合跨日和执行收益判断。

![因子画像与对照敏感性](../../04_实验结果/v17_盈利机会画像/01_因子画像与对照敏感性.png)

## 冻结条件在后三天是否富集机会

{md(table)}

例如做空VWAP偏离较高条件包含26个机会点/1146个符合时点，机会率约2.27%，是基准约0.53%的4.31倍。**4.31倍不是4.31倍收益，也不是高胜率：仍有约97.7%的符合时点不属于这种盈利机会。** 做多较低120秒平均动量条件包含87/10058个机会点，约0.86%，富集2.13倍。

这些机会点相互重叠，不能按数量解释成独立交易。表中的“原退出政策平均净跳”是把符合条件时点逐个作为假想开仓点所得标签均值，未经过单持仓、冷却与日亏限制，不是策略回测平均每笔收益。每个条件逐日表现及片段召回见 `因子条件逐日富集.csv`；结果会受到罕见行情、当日VWAP偏移和市场状态改变的影响。所有438因子均搜索过，多重比较和反复研发风险不能由少量时间块置信区间消除。

## 转成规则后怎样

本轮将16个单因子条件和两个固定交集共18条规则，逐个在后三日执行既有 `take2_stop10` 退出、8秒到期发单、真实bid/ask和成本模型，保留最多一手、冷却2秒、每日30笔及日亏停开。规则仅输出方向指令，不伪装成模型预测净收益为正。

**18条诊断规则全部亏损**，且扣手续费前也亏损。不同规则之间存在重叠，不能把它们的交易和收益合并成一个账户。本轮没有按盈利窗口的最高/最低报价平仓，也没有用未来机会标签过滤下单。主标签的事后最佳退出和本次固定实际退出政策不同，差异正是从“存在机会”到“兑现机会”的距离；亏损只否定这组规则/政策组合，不证明不存在其他可执行退出。

{md(trades[trades.rule.isin(chosen_rules)][['rule','trades','gross_cny','fee_cny','net_cny','win_rate']].rename(columns={'rule':'条件编号','trades':'笔数','gross_cny':'扣手续费前元','fee_cny':'手续费元','net_cny':'净损益元','win_rate':'胜率'}))}

## 具体时间点与因子明细

`盈利时点中文明细.csv`列出全部2336个时点的北京时间、方向、延迟入场、事后最佳退出、净跳数；`盈利时点全部438因子.csv/parquet`把每个时点当时可见的438因子逐列展开，可直接检查具体异常。多空是否为机会须读取对应布尔列：某侧事后最大净收益为正但入场被取消时，不能算该侧可入场机会。

下面每个后续日期各取首个多/空片段，不挑最赚钱片段。绿色范围仅供事后观察未来8秒。

![盈利机会盘口实例](../../04_实验结果/v17_盈利机会画像/02_盈利机会盘口实例.png)

## 可以据此做什么

下一项有依据的有限假设，是把“此前走弱/偏离VWAP”作为状态条件，再判断当前短时盘口压力、价格响应是否提供反弹时机；空头必须单独检验，不强行假定镜像有效。可以考虑未来另建实验，用当前1～3秒动量、盘口压力相对历史的变化与不再继续下跌的已见价格响应组合；这些是**待检验条件**，本轮没有证明组合成立。

新的研究应优先使用未参与研发的日期。现有七日都已看过，前四天/后三天的分离仅控制本轮数值筛选，不能恢复独立未见测试身份。特征含义和交易制度也有限制：五档快照不能恢复逐笔撤单/真实排队，历史交易所费用不等于账户账单。

## 验证与文件

独立重算{audit['quote_points']}个行情时点（覆盖全部盈利点及分时段非盈利样本）、{audit['matched_pairs']}组匹配、{audit['factor_checks']}组候选因子AUC/匹配效应/发现期阈值；对18条规则共{audit['rule_trades']}笔诊断成交作独立盘口复演。不同规则的成交并非独立交易。旧v16的{audit['old_v16_files']}项冻结产物哈希一致。

代码在 `05_代码/运行根目录/research_v17/`；结果在 `04_实验结果/v17_盈利机会画像/`；日志在 `06_运行日志/v17/`。CPU两进程并行计算因子秩与匹配，本轮没有训练新模型，GPU不是此类统计诊断的必要条件。

复现顺序：`prepare17.py` → `profile17.py` → `check17.py` → `robust17.py` → `audit17.py` → `report17.py`，另有 `test17.py` 和 `finalize17.py`。使用既有量化Conda Python，在 `05_代码/运行根目录` 执行，设置 `PYTHONDONTWRITEBYTECODE=1`，旧版本文件保持只读。
"""
    (DOC/"第十七版八秒盈利机会因子画像报告.md").write_text(text,encoding="utf-8")
    dump(OUT/"summary.json",dict(completed=True,features=438,opportunity_unique=prepared["profit_unique"],
         opportunity_long=prepared["profit_long"],opportunity_short=prepared["profit_short"],
         selected_factors=len(selected),diagnostic_rules=len(trades),profitable_rules=int((trades.net_cny>0).sum()),
         independent_unseen=False,production_policy="cash",audit=audit,
         candidate_caveat="matched associations sensitive to control timing; rare enrichment not profitability"))
    print(DOC/"第十七版八秒盈利机会因子画像报告.md",flush=True)


if __name__=="__main__":
    main()
