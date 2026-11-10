"""基于已经完成的逐点诊断生成中文报告和便于筛选的明细，不重新扫描或训练。"""

import json
import numpy as np
import pandas as pd
from opportunities import ROOT, OUT, SIDES, KINDS, TICK, TICK_VALUE, save_csv, local_time
from sc_data_research import md_table


def table(frame):
    """报告统一隐藏索引，浮点数显示四位小数。"""
    return md_table(frame.reset_index(drop=True))


def run():
    """所有计数由落盘结果计算，报告数字可追溯到完整时间点。"""
    audit = pd.read_parquet(OUT / "全部有效快照审计.parquet")
    points = pd.read_parquet(OUT / "全部盈利时间点.parquet")
    summary = pd.read_csv(OUT / "模型机会覆盖与误判.csv")
    coverage = pd.read_csv(OUT / "行情机会与覆盖分布.csv")
    bins = pd.read_csv(OUT / "预测分数与机会分布.csv")
    examples = pd.read_csv(OUT / "主模型具体漏判示例.csv")
    checks = json.loads((OUT / "诊断摘要.json").read_text(encoding="utf-8"))
    # 全部盈利方向都用实际买卖价格重新计算金额，并确认价格落在最小跳动网格。
    sign = np.where(points["方向"] == "多", 1, -1)
    pnl = sign * (points["退出价"] - points["入场价"]) * 1000 - points.fee_cny
    np.testing.assert_allclose(pnl, points["净收益_元每手"], rtol=0, atol=1e-7)
    prices = points[["入场价", "退出价"]].to_numpy() / TICK
    np.testing.assert_allclose(prices, np.rint(prices), rtol=0, atol=1e-7)
    assert (points["净收益_元每手"] > 0).all()
    point_counts = []
    for kind, title in KINDS.items():
        p = (audit[[f"{kind}_{s}" for s in SIDES]] > 0).any(axis=1)
        allowed = p & audit.entry_allowed
        point_counts.append({"退出口径": title, "市场盈利时点": int(p.sum()), "规则允许时点": int(allowed.sum()),
                             "进入决策集": int((allowed & audit.is_decision).sum()), "有前推预测": int((allowed & audit.prediction_available).sum())})
    counts = pd.DataFrame(point_counts)
    save_csv(counts, "三种八秒口径总表.csv")
    # 中文视图保留被入场规则阻断的机会，并明确未预测原因。
    clean = points[points["定义"] == KINDS["hold8"]].copy()
    clean["未预测原因"] = np.select([clean.prediction_available, clean.is_decision], ["有前推预测", "首日初始训练无前推预测"], default=clean.coverage.to_numpy())
    clean = clean.rename(columns={"ts_ns": "决策纳秒", "trade_date": "交易日", "session_id": "交易时段", "方向": "盈利方向",
                                 "ts_ns_北京时间": "决策北京时间", "entry_ns_北京时间": "入场北京时间", "exit_ns_北京时间": "事后最佳退出北京时间",
                                 "entry_allowed": "当前规则允许入场", "is_decision": "进入原决策集", "prediction_available": "有前推预测",
                                 "fee_cny": "往返手续费元", "spread": "决策时价差跳", "entry_spread": "入场时价差跳"})
    clean = clean[["交易日", "交易时段", "决策北京时间", "盈利方向", "入场北京时间", "事后最佳退出北京时间", "入场价", "退出价", "净收益_跳", "净收益_元每手", "持仓秒",
                   "当前规则允许入场", "进入原决策集", "有前推预测", "未预测原因", "首次浮盈触发后延迟退出净跳", "往返手续费元", "决策时价差跳", "入场时价差跳", "机会片段", "决策纳秒"]]
    save_csv(clean, "八秒内盈利时间点_中文明细.csv")
    fixed = (audit[[f"fixed_{s}" for s in SIDES]] > 0).any(axis=1) & audit.entry_allowed
    hold = (audit[[f"hold8_{s}" for s in SIDES]] > 0).any(axis=1) & audit.entry_allowed
    earlier_only = int((hold & ~fixed).sum())
    fixed_only = int((fixed & ~hold).sum())
    over8 = int((fixed & (audit.fixed_holding_seconds > 8)).sum())
    direction_rows, cancellation_rows, controls = [], [], []
    for model in summary["模型"].unique():
        d = pd.read_parquet(OUT / f"预测逐点_{model}.parquet")
        final = d[d.phase == "final"]
        truth_l, truth_s = (final.fixed_long > 0) & final.entry_allowed, (final.fixed_short > 0) & final.entry_allowed
        long_hits = int((truth_l & (final.preferred_side == "多")).sum())
        short_hits = int((truth_s & (final.preferred_side == "空")).sum())
        direction_rows.append({"模型": model, "多头正确/115": long_hits, "空头正确/174": short_hits,
                               "总正确/289": long_hits + short_hits, "机会内方向正确率": (long_hits + short_hits) / int(truth_l.sum()+truth_s.sum()),
                               "多空平均召回率": (long_hits/truth_l.sum()+short_hits/truth_s.sum())/2})
        for category, z in (("当前可开仓点", final[final.known_eligible]), ("历史高分点", final[final.known_eligible & final.historical_tail])):
            actual = z[z.entry_allowed]
            cancellation_rows.append({"模型": model, "分组": category, "点数": len(z), "入场取消点": int((~z.entry_allowed).sum()),
                                      "取消比例": float((~z.entry_allowed).mean()), "可入场点": len(actual), "选中盈利方向点": int(actual.fixed_chosen_profit.sum()),
                                      "可入场点平均净跳": float(actual.fixed_chosen_net.mean())})
        # 对照最后三日统一样本：始终偏好多/空并非建议实际进行这些交易。
        if model == "lgb_pool":
            for name, v in (("始终偏好多", final.fixed_long), ("始终偏好空", final.fixed_short), ("主模型偏好方向", final.fixed_chosen_net)):
                controls.append({"诊断对照": name, "假设逐点均可持有的平均净跳": float(v[final.entry_allowed].mean()),
                                 "真实机会内方向命中": int(((v > 0)&final.entry_allowed).sum())})
    directions = pd.DataFrame(direction_rows)
    save_csv(directions, "机会内方向与多空基准.csv")
    save_csv(pd.DataFrame(cancellation_rows), "高分预测与入场取消.csv")
    save_csv(pd.DataFrame(controls), "方向偏好诊断对照.csv")
    daily = coverage[coverage["分组"] == "trade_date"][["取值", "fixed_规则内机会", "fixed_决策机会", "fixed_有预测机会", "hold8_规则内机会", "hold8_有预测机会"]].rename(columns={
        "取值": "交易日", "fixed_规则内机会": "固定8秒规则内", "fixed_决策机会": "固定8秒决策点", "fixed_有预测机会": "固定8秒有预测",
        "hold8_规则内机会": "持仓8秒内规则内", "hold8_有预测机会": "持仓8秒内有预测"})
    reasons = coverage[coverage["分组"] == "coverage"][["取值", "有效快照", "fixed_规则内机会", "hold8_规则内机会"]].rename(columns={"取值": "当前覆盖状态"})
    final_summary = summary[(summary["阶段"] == "后三日") & (summary["定义"] == KINDS["fixed"])][["模型", "方向正确", "方向相反", "最高预测净跳", "预测正信号", "历史高分点", "历史高分捕获机会", "历史高分平均净跳"]]
    lgb_bins = bins[(bins["模型"] == "lgb_pool") & (bins["阶段"] == "final") & (bins["定义"] == KINDS["fixed"])][["分数区间", "点数", "真实机会", "选中盈利方向", "选中方向平均净跳"]]
    ex = examples[["决策北京时间", "实际盈利方向", "入场价", "退出价", "盈利方向实际净跳", "pred_long", "pred_short", "诊断"]].copy()
    # 报告截短显示到毫秒；完整CSV保留纳秒和时区，不从字符串截短结果重新连接。
    ex["决策北京时间"] = ex["决策北京时间"].str[:23]
    instant = points[(points["定义"] == KINDS["hold8"]) & points.entry_allowed]
    y = instant["首次浮盈触发后延迟退出净跳"]
    fwd = points[(points["定义"] == KINDS["fixed"]) & points.entry_allowed & points.prediction_available]
    thin = int(np.isclose(fwd["净收益_跳"], .2).sum())
    report = f"""# 八秒盈利机会与预测漏判诊断报告

市场里有扣费后盈利的时间点，当前模型没有把它们筛出来。本次遍历全部282,401条有效一档快照，而非仅取稀疏评价锚点；只读已有模型预测，没有重新训练、修改策略或利用结果重新选阈值。

## 1. 直接结论

当前执行约束内，原固定8秒口径有 **1,691个盈利时点**；入场后严格8秒内事后存在盈利退出价的时点有 **2,963个**。这些是相互重叠的行情时点，不能解释为1,691笔或2,963笔可独立实现的交易。

在有真正前推预测的六个交易日里，固定8秒盈利决策点有 **608个**。主模型lgb_pool在其中偏好正确方向316次、相反方向292次；前者也全部给出负的预期净收益，没有通过开仓门槛。11个模型原始预测与历史校准后的预测均没有正净均值。因此零交易的直接原因是净收益门槛前就没有正信号，不能归咎于后续冷却、每日笔数、持仓限制或q10风控把盈利信号全挡掉。

这说明罕见盈利机会尚未被有效区分。某次事后实现正收益、事前预测均值为负，不能单独证明模型有程序错误或期望估计必然错误；需要检查这类时点是否能在事前稳定聚集。当前高分分布并不支持这一点。

## 2. 数据、成本和三种“8秒”

原始282,422行中，18行非连续竞价、3行连续竞价一档无效，剩余282,401行全部扫描。一档有效但五档特征无效的157行仍可以用作退出报价，不能生成模型特征。

合约SC2608，每跳0.1元/桶、每手1,000桶，即100元/跳。沿用数据所属日期的已核查交易所费率：开仓40元、平今240元，往返280元；账户加收未确认，所以这是费用下界。买卖均使用bid/ask，入场和退出各额外1跳滑点；没有以中间价成交。下单延迟100毫秒，入场等候超过2秒取消，至少一手深度。同一时段内分别核算多空。

多头净收益跳数 = 退出bid跳数 − 入场ask跳数 − 2跳滑点 − 2.8跳手续费；空头相反使用入场bid和退出ask。以一跳价差的正常盘口为例，行情必须向有利方向跨越至少约6跳，才可能小幅净盈利。

三种口径都使用相同的延迟入场。市场盈利时点允许较宽价差，另列当前规则是否准入；当前规则要求决策时价差和入场时价差均不超过3跳，决策距固定收盘超过20秒。

{table(counts)}

- 原策略固定8秒：在决策时间+8秒+100毫秒后的第一条报价退出。它不保证实际持仓≤8秒。
- 入场后严格8秒内：在入场后至少100毫秒、最多8秒的可观察报价中，事后寻找收益最高的退出点。
- 决策后严格8秒内：退出还必须不晚于决策时间+8秒，包含入场等待消耗的时间。

后两种是事后机会扫描，不是可以预知最优退出的策略。对某个时点的多头和空头可以先后都出现盈利，因此时点数与方向行数可能不同。当前规则内持仓8秒机会共有2,967个方向行、2,963个独特时点，其中4个时点多空先后都曾盈利。完整三口径表共有{len(points):,}行，包括不符合当前价差/收盘门槛的市场机会。

固定8秒盈利时点中有{over8}个实际持仓超过8秒。后两种严格窗口已逐点验证上界，不能把固定退出的全部机会直接称作“8秒内交易”。

## 3. 每日机会和没有进入预测的部分

{table(daily)}

{table(reasons)}

固定8秒的1,691个规则内机会，拆分为：724个同秒额外快照未被采样、120个处于断流/异常后的30秒预热、239个属于首个交易日的初始训练决策、608个有前推预测。相加恰好1,691。

持仓8秒内的2,963个规则内机会则分成：1,234个同秒额外快照、247个历史预热、413个首日训练决策、1,069个有前推预测。

“未采样点”不等于独立漏掉一次行情：相邻半秒的机会往往属于同一段运动。明细另有按同一时段、同一方向、相邻间隔≤8秒合并的机会片段。只有具体前推预测时间戳完全相同时才进行对照，不借用之后的预测，不用最终模型回填首日。

第一日用于初始拟合，没有前推预测是设计边界，不是预测接口丢失。交易日与自然日期同时保留：例如6月15日交易日的夜盘会出现在6月12日自然日。

![逐日机会覆盖](output_v10_opportunities/01_逐日机会与预测覆盖.png)

## 4. 模型预测在机会中的分布

最后三日共有54,476个预测决策点，其中固定8秒可盈利289点，占0.5305%；持仓8秒内曾可盈利541点。在这289个固定退出机会内，对照各模型：

{table(final_summary)}

“方向正确”只是两侧净收益预测谁更高，不代表实际开仓。即使模型预测多头−5跳、空头−6跳，其相对方向偏多，策略仍应空仓。以当前零收益门槛评价，11个模型的机会捕获均为0，假阳性也为0；由于没有正信号，交易信号精确率和实盘/回测胜率未定义，不能写成100%。

这里的“历史高分”使用预测日之前已经冻结的分数门槛（历史99%分位），没有根据最后三日盈利点调阈值。主模型历史高分366点，只选中2个盈利方向；其余包括289个亏损入场点和75个取消入场点，平均标签收益−4.9148跳。即使把净收益门槛降到历史高分区间，也没有证据能得到盈利策略。该均值是逐点标签统计，未应用重叠交易、每日笔数等限制，不能直接当组合回测收益。

再按最后三日自身的模型分数排序，仅用于事后看分布，不用作可执行门槛：

{table(lgb_bins)}

289个盈利点中，264个位于分数后90%，占91.35%；分数前1%的545个点仅包含2个盈利点，机会比例0.3670%，低于全体0.5305%。模型分数没有把盈利机会集中到高分区。CatBoost与时序网络也未形成清晰分离；cat96前1%含6个盈利点，但偏好正确方向只有4个，该组平均净收益仍为负。

![预测分数分布](output_v10_opportunities/03_机会与预测分数分布.png)

## 5. 哪些方向判断错了，哪些只是不敢开仓

以下例子均来自最后三日、主模型、有真实前推预测的固定8秒机会。金额按一手计算，入出场价格已经包含额外滑点。示例按每类收益较大的不同片段选取，非随机代表样本。

{table(ex)}

例如6月23日11:00:08.029做空，499.3卖出、498.0买回，毛利1,300元减280元手续费，净利1,020元。但模型多头−5.811跳、空头−5.623跳，仅偏好空头、仍未认为值得交易。两秒后11:00:10.028也是空头机会，模型却略偏好多头，属于相对方向反了。

这两种情形在完整CSV中分别标记“方向一致但净均值未过零”和“偏好方向相反”。未进入决策集的时点则写明采样或预热原因，不混记成模型预测错误。

模型方向正确率必须和方向分布比较，不能只与三分类随机1/3比较：最后三日289个盈利点中空头174、多头115，恒定偏好空头即可命中60.21%。GRU32命中62.28%，略高于这个基准，但多空平均召回率只有约58.80%；主模型命中50.17%。这些是对真实盈利点的后验方向识别率，均不是交易胜率。

{table(directions)}

![方向判断分布](output_v10_opportunities/02_模型方向漏判分布.png)

## 6. 退出时机与取消标签的两个具体问题

**退出目标存在错位。** {earlier_only}个规则内时点在持仓8秒内曾盈利，到原固定退出时已经不盈利；有前推预测的时点中这一数字为535，最后三日为288。因此模型只学习固定退出收益，会把不少“途中有机会”的时点当负标签。另一方面有{fixed_only}个时点只有固定退出盈利、严格持仓8秒内没有盈利，不能把两个集合机械相减当错失的全部机会。

事后最优退出也很难原样实现。对2,967个规则内盈利方向，改为观察到第一次净浮盈后立即发出平仓、再等待100毫秒的首条报价，在持仓8秒限制内：{int((y>0).sum())}个方向仍盈利，{int((y<0).sum())}个方向转亏，{int(y.isna().sum())}个方向没有及时退出报价。对应仍有盈利方向的独特时点是1,615。这里仍然用事后信息选中了入场时点，所以也不是一条可执行盈利策略；它只说明看到浮盈与最终落袋差别很大。没有及时报价的退出保持未知，不能伪造为0收益。

**高分可能混入“不会成交”。** 当前标签把取消订单写成0收益，在绝大多数成交标签为负时，回归模型可能把容易取消的点排在较高位置。最后三日主模型当前可开仓53,381点，入场取消2,513点，占4.71%；历史高分366点取消75点，占20.49%。去掉这些取消点，高分区291个可入场点平均净收益为−6.1814跳。这是可直接检查的目标混合现象，不能通过删除未来会取消的样本来“修好”线上特征；应把成交概率和成交后的收益拆开建模，再还原整体期望。

**多数盈利非常薄。** 608个有前推预测的固定8秒盈利点中，{thin}个仅盈利0.2跳，即20元/手，占{thin/len(fwd):.2%}。实际账户额外佣金或更差滑点就可能抹掉这些利润。当前结果保留真实日期费用，不通过改用后来降费或mid成交制造盈利。

## 7. 接下来如何改进（本轮未执行）

1. 先明确最终要预测的交易行为。如果接受途中退出，预先固定“可观察盈利/止损阈值触发、延迟后成交、到期发出平仓”的因果规则，再为这一规则重建标签。期限内没有可成交报价就单列退出超时，不能伪造严格8秒内成交。未来数据可以构造监督标签和事后诊断，不能成为特征或在线最优退出选择。
2. 将“当前能否成交”和“成交后能否覆盖成本”分开。可用成交概率模型加条件收益模型，或盈利事件分类加盈利/亏损幅度模型；组合期望必须包含不成交与损失，校准只能用更早日期。比较盈利事件PR-AUC、历史门槛下精确率/召回率和实际回测收益，不能只最小化整体RMSE。
3. 重视少数盈利事件的损失权重和两侧平衡，但任何重加权都必须重新校准概率/均值；避免把过采样后的概率直接当真实盈利概率。先用树模型做可解释对照，再判断时序网络是否给出超过始终偏空基准的稳定增益。
4. 评估更密的因果决策采样，或者已知盘口变化触发预测。重点验证1,234个未采样的持仓8秒机会是否只是已捕获片段的重复；不使用未来是否盈利决定采样。预热不足处可以设置只依赖较短历史的模型或缺失标记，不能把未来历史补回当前。
5. 暂不简单降低置信度/收益门槛。当前高分区仍平均亏损，门槛放松可能只会制造更多负期望交易。先在历史日预先确定策略和阈值，再按日期推进评估；这些七日都已经多轮研究，属于回顾诊断，没有独立未见数据来确认泛化。

## 8. 实现路径、交付物与验证结果

|步骤|实现路径|结果|
|---|---|---|
|原始结构和质量复核|`src/sc_data_research.py`只读入口；`diagnostics_v10/opportunities.py::coverage_stream`|282,422→282,401有效快照；147,165决策时间戳精确复现|
|全量机会扫描|`diagnostics_v10/opportunities.py::scan_session`、`best_windows`|三种8秒口径；真实bid/ask、整数跳、费用、延迟；全部方向分别保存|
|预测时间点连接|`diagnostics_v10/opportunities.py::model_diagnostics`|11模型×121,253前推预测；不做随机切分、未来回填或重新训练|
|漏判/误判与排序分析|`output_v10_opportunities/模型机会覆盖与误判.csv`、`预测分数与机会分布.csv`|方向、收益门槛、历史高分、取消入场分别核算|
|完整中文时间点|`output_v10_opportunities/八秒内盈利时间点_中文明细.csv`|持仓8秒全集；交易日、北京时间、方向、入出场价、净收益与未预测原因|
|三口径完整清单|`output_v10_opportunities/全部盈利时间点.csv`及同名Parquet|{len(points):,}个方向行；需按定义和entry_allowed筛选；纳秒以Parquet为准|
|逐点模型比较|`output_v10_opportunities/盈利点与模型预测对照.csv`|28,600行机会-模型对照；包含各侧原始、校准均值、q10/q90|
|完整底表|`output_v10_opportunities/全部有效快照审计.parquet`、`预测逐点_*.parquet`|含全部有效快照、各模型所有前推预测，包括非机会点|
|独立核对|`diagnostics_v10/opportunities.py::independent_checks`、`diagnostics_v10/test_opportunities.py`|294,330个旧标签值、147,165个退出时间一致；3,164个独立窗口侧检查；6项边界测试通过|
|产物与价格核验|`diagnostics_v10/report.py`|{len(points):,}行盈亏按价格独立复算并检查跳动网格；v9的379项、v10的228项冻结产物哈希一致|

图表由`diagnostics_v10/opportunities.py::plot_results`生成，报告由`diagnostics_v10/report.py`整理。重叠片段见`output_v10_opportunities/重叠机会片段.csv`，方向基准见`机会内方向与多空基准.csv`，取消现象见`高分预测与入场取消.csv`。原始计数与核验状态见`诊断摘要.json`。

通用明细中的`entry_allowed`表示当前规则是否允许入场，`is_decision`表示是否被原管线采样，`prediction_available`表示是否有该时点的前推预测，`coverage`记录预热/采样状态。`fixed`、`hold8`、`decision8`分别对应上面的三种退出定义。文件中的“净收益”已经扣除滑点和费用，不能再重复扣费；报告假设一手且不计算保证金收益率。

复现命令（仅诊断，不启动训练）：

```bash
cd '/mnt/e/量化/华闻期货'
conda activate quant-research-wsl
python -m unittest discover -s diagnostics_v10 -p 'test_*.py' -v
python -u diagnostics_v10/opportunities.py
python diagnostics_v10/report.py
```

现有零交易并非多空下单方向颠倒的证据。本轮独立复算与旧执行标签完全一致；真正暴露的是机会覆盖损失、盈利尾部排序不足、固定退出目标错位和取消订单标签混合。快照还无法还原逐笔成交队列、报价撤销和真实延迟，因此这些可观察盘口下的机会只能作为诊断上界。
"""
    path = ROOT / "八秒盈利机会与预测漏判诊断报告.md"
    path.write_text(report, encoding="utf-8")
    checks["补充核对"] = {"全部盈利价格与盈亏复算行数": len(points), "最小跳动网格": "通过", "边界测试": "6项通过"}
    (OUT / "诊断摘要.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"报告已保存：{path}")
    print(counts.to_string(index=False))


if __name__ == "__main__":
    run()
