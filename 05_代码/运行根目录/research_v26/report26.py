"""Render measured tuning, prediction and unchanged-policy results."""
from common26 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    selected = read(OUT/'model_selection.json')
    early = pd.read_csv(OUT/'early_scores.csv')
    ranking_table = pd.read_csv(OUT/'parameter_ranking.csv')
    scores = pd.read_csv(OUT/'direction_scores.csv')
    strategies = pd.read_csv(OUT/'strategy_results.csv')
    stress = pd.read_csv(OUT/'stress_results.csv')
    resources = pd.read_csv(OUT/'resources.csv')
    frozen = read(OUT/'frozen_selection.json')
    audit = read(OUT/'audit.json')
    complete = read(OUT/'complete.json')
    all_final = scores[scores.scope.eq('final')].set_index('model')
    primary = selected['roles']['accuracy']['id']
    baseline = all_final.loc['base_n250']
    candidate = all_final.loc[primary]
    delta = (candidate.accuracy-baseline.accuracy)*100
    labels = {r['id']:[] for r in selected['roles'].values()}
    for role,r in selected['roles'].items():
        labels[r['id']].append(role)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig, axes = plt.subplots(1,2,figsize=(13,5),layout='constrained')
    for c, g in ranking_table.groupby('config'):
        g = g.sort_values('rounds')
        axes[0].plot(g.rounds,100*g.mean_accuracy,marker='o',label=c)
        axes[1].plot(g.rounds,g.mean_logloss,marker='o',label=c)
    axes[0].set(xlabel='Trees',ylabel='Mean forward accuracy (%)',title='June 17/18: direction accuracy')
    axes[1].set(xlabel='Trees',ylabel='Mean forward LogLoss',title='June 17/18: probability quality')
    axes[0].legend(ncol=2,fontsize=8)
    fig.savefig(OUT/'tuning_curves.png',dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(13,5),layout='constrained')
    for mid,g in scores[scores.scope.ne('final')].groupby('model'):
        axes[0].plot(g.scope,100*g.accuracy,marker='o',label=mid)
    axes[0].set(ylabel='Accuracy (%)',title='Frozen models: June 22-24')
    axes[0].legend(fontsize=8)
    mids = list(all_final.index)
    colors = ['#3478a1','#b74d45','#478b68']
    for j,v in enumerate(VARIANTS):
        vals = [strategies[strategies.model.eq(m)&strategies.variant.eq(v)].net_cny.iloc[0] for m in mids]
        axes[1].bar(np.arange(len(mids))+(j-1)*.24,vals,width=.24,label=v,color=colors[j])
    axes[1].set_xticks(np.arange(len(mids)),mids,rotation=15,ha='right')
    axes[1].axhline(0,color='#555555',lw=.7)
    axes[1].set(ylabel='Net CNY',title='Same net signal and 60-second policy')
    axes[1].legend(fontsize=8)
    fig.savefig(OUT/'direction_and_strategy.png',dpi=160)
    plt.close(fig)
    front = ranking_table.sort_values(['mean_accuracy','mean_logloss'],ascending=[False,True]).head(12)
    top_lines = '\n'.join(f'|{r.config}|{r.rounds}|{r.mean_accuracy:.2%}|{r.mean_balanced_accuracy:.2%}|{r.mean_logloss:.5f}|' for r in front.itertuples())
    score_lines = '\n'.join(f"|{mid} ({', '.join(labels[mid])})|{r.accuracy:.2%}|{r.balanced_accuracy:.2%}|{r.logloss:.5f}|{r.directional_calls}|{r.directional_accuracy:.2%}|" for mid,r in all_final.iterrows())
    daily_lines = '\n'.join(f'|{r.model}|{r.scope}|{r.samples}|{r.accuracy:.2%}|{r.logloss:.5f}|' for r in scores[scores.scope.ne('final')].itertuples())
    strategy_lines = '\n'.join(f'|{r.model}|{r.variant}|{r.trades}|{r.net_cny:+,.0f}|{r.mtm_drawdown:,.0f}|' for r in strategies.itertuples())
    stress_lines = '\n'.join(f'|{r.model}|{r.variant}|{r.stress}|{r.trades}|{r.net_cny:+,.0f}|' for r in stress[stress.model.eq(primary)].itertuples())
    sources = pd.read_csv(OUT/'early_strategy.csv')
    early_lines = '\n'.join(f'|{r.model}|{r.variant}|{r.trades}|{r.net_cny:+,.0f}|' for r in sources.itertuples())
    table_config = '\n'.join(f'|{name}|{PARAMS["learning_rate"] if not overrides else overrides.get("learning_rate",PARAMS["learning_rate"])}|{overrides.get("depth",4)}|{overrides.get("l2_leaf_reg",30)}|{overrides.get("border_count",32)}|' for name,overrides in CONFIGS.items())
    text = f'''# 第二十六版：CatBoost方向模型调参与增加轮数

日期：2026-09-18。仅替换v21方向CatBoost；原收益融合、完整60秒GRU输出、振幅模型、方向概率0.5门槛和退出政策保持原定义。未把旧CatBoost净收益模型误当本轮方向模型。

## 结果

前两折按平均方向准确率选中 `{primary}`。后三日准确率由原模型的 **{baseline.accuracy:.2%}** 变为 **{candidate.accuracy:.2%}**，变化 **{delta:+.3f}个百分点**。前日LogLoss最优的500轮对照为41.58%，只加轮数至3000则降为40.03%。前两项仍是原3笔+560元，3000轮变为6笔-1480元，未产生新的盈利改善。完整结果为本轮固定参数后的历史评价，全部七日此前已反复研究，`independent_unseen=false`，不是全新独立测试。

## 七天如何分配

|阶段|训练|验证/评价|用途|
|---|---|---|---|
|第一折|06-15、16|06-17|计算40组参数/轮数的方向得分|
|第二折|06-15、16、17|06-18|再次前推；两日得分等权选参数|
|冻结后|06-15至18|06-22、23、24|仅评价预先选中的模型及固定对照|

每会话每1秒桶选首个合格且标签可测的训练样本，各训练日权重平衡。不得随机切分；训练样本的8秒标签确认时刻必须早于下一折起点，决策后10秒也必须早于该起点。后续输入可使用预测时已知的历史行情，没有把未来特征加入输入。17/18日用于调参，不再声称它们的最优分数是无偏测试成绩。

主选模规则：17/18日平均准确率最高；并列按平均LogLoss更低、轮数更少和名称排序。另保留平均LogLoss最低模型作为概率质量对照。模型选择文件写入后才训练最后一折；没有看后三日再换参数。6月18日策略资格是同日模型调参之后的描述性检查，不能当独立策略验证；完整经济结果需看后三日及新增日期。

## 输入与标签

方向模型每次输入当前 **440维**：原438个因果因子加过去8秒振幅及RV，包含60/120/180秒等历史统计。这轮没有把方向树改为完整历史张量输入。原收益融合层继续复用完整60秒每条快照438因子的GRU预测，因此策略整体仍有长历史信息。

标签完全沿用v21：取不晚于t+8秒的最后中间价与当前中间价比较，变化>=1跳为上涨、<=-1跳为下跌、其余横盘。中间价只用于特征/标签；交易用真实方向的bid/ask。标签的未来有效性只影响训练与预测指标，不作为开仓过滤。

后三日预测指标共同域为{int(baseline.samples):,}个可测合格点；预测覆盖与策略域沿用v21，不能把未来标签完整性用于筛选交易。基础原始数据质量沿用v12证据，本轮检查时间唯一递增、因子有限、标签对齐和未来边界，详见[data_quality.json](../../04_实验结果/v26_CatBoost方向调参/data_quality.json)。

## 训练参数与轮数

每条路径训练到3000轮，评价预先指定的250、500、1000、2000、3000轮。8条路径共40种配置，两折共80条验证记录；不是把最终测试集传给early stopping。每折验证集只记录损失，`use_best_model=False`，训练不按最后三日提前停止。

|路径|学习率|深度|L2|分箱数|
|---|---:|---:|---:|---:|
{table_config}

固定rsm=0.5、随机种子20260918、MultiClass损失、不类别重采样。CPU并发3个模型、每个6线程；保留CPU实现避免更换GPU算法及不兼容的rsm导致比较混入其他因素。先验证长模型前缀与独立短模型一致，最终再次逐概率复现原250轮基线。

前期排名前12项（全部40项见[parameter_ranking.csv](../../04_实验结果/v26_CatBoost方向调参/parameter_ranking.csv)）：

|路径|轮数|平均准确率|平均平衡准确率|平均LogLoss|
|---|---:|---:|---:|---:|
{top_lines}

![前推调参曲线](../../04_实验结果/v26_CatBoost方向调参/tuning_curves.png)

## 冻结模型的后三日得分

accuracy为前日准确率选模，logloss为前日概率损失选模，baseline为原250轮，rounds_only为只增加至3000轮。相同配置合并一次评价，不当作独立成功。

|模型及角色|准确率|平衡准确率|LogLoss|上涨/下跌概率>0.5点数|这些点的方向准确率|
|---|---:|---:|---:|---:|---:|
{score_lines}

后三日训练多数类基准为{baseline.majority_accuracy:.2%}。主模型仅多判对36个重叠样本；500轮对照多判对70个，不足以证明稳定提升。1000轮方向概率>0.5的命中率从58.30%下降到54.55%，LogLoss也略恶化；500轮为58.81%，但22日准确率同样低于原模型，不能称逐日全面改善。混淆矩阵、多空precision/recall保存在direction_scores.csv；probability_bins.csv检查概率区间实际命中率。这些是重叠快照统计，不是独立交易胜率，也没有据此重选0.5门槛。

|模型|日期|可测点|准确率|LogLoss|
|---|---|---:|---:|---:|
{daily_lines}

paired_blocks.csv保存与基线按5分钟块配对的准确率变化，仅作稳定性描述；三个评价日不足以得出稳健的日级统计显著性。

## 接回原策略

原54列规则融合收益较高一侧>0，且新方向模型同侧概率>0.5；过去振幅与预测振幅是并列分支，门槛仍为点差+2跳滑点+2.8跳手续费+1跳缓冲。模型8秒标签不要求8秒平仓。持仓达到净+2跳止盈、净-10跳止损，否则决策后60秒退出，临近休市提前截断。

多ask开/bid平，空bid开/ask平，开平各额外1跳；指令延迟100ms后首条有效报价撮合。每跳100元/手；开40元、平今240元，往返280元，账户加收未知。最大价差3跳、单手单仓、冷却2秒、每日最多30笔、盯市亏损2000元后停开。信号和报价价格以合法跳动处理；不使用mid成交或未来最优价。

|方向模型|过滤分支|交易数|扣费净损益/元|盯市最大回撤/元|
|---|---|---:|---:|---:|
{strategy_lines}

原基线3笔+560元、过去振幅2笔+440元、预测振幅2笔+340元逐笔复现。两种depth6模型的基准成交时刻、方向、成交价和收益均与原模型完全相同，见same_trade_comparison.csv；这不是发现新的3笔盈利。entry_direction_diagnostics.csv记录原收益候选处的方向概率和是否通过，而不是只检查全域准确率。过滤会改变持仓、冷却和日亏停开路径，完整策略成交不保证是原交易的子集。daily_strategy.csv、side_strategy.csv分别保存逐日与多空结果。

![方向得分与策略收益](../../04_实验结果/v26_CatBoost方向调参/direction_and_strategy.png)

前期6月18日结果：

|模型|分支|笔数|净损益/元|
|---|---|---:|---:|
{early_lines}

主模型direction分支的前日资格检查为 `{frozen['early_pass']}`，{frozen['early_trades']}笔、{frozen['early_net']:+,.0f}元；正式策略仍为cash，不将最后三日较好的分支追认为前日选中。

## 成本与风险

主模型动态成本压力：

|模型|分支|压力|交易数|净损益/元|
|---|---|---|---:|---:|
{stress_lines}

完整模型压力见stress_results.csv；固定同样成交只增加成本见fixed_fill_costs.csv。动态压力会改变止盈止损时点及交易集合，不能用个别加成本后收益提高来证明稳健。止损触发不是最大损失保证。

增加轮数不保证泛化提高，低学习率需要和总轮数共同验证。标签区分1跳涨跌，而交易需覆盖约5.8至7.8跳成本代理，整体准确率不必对应稀疏收益信号处的收益；原融合净收益外推和预测振幅误差也不会被本轮方向调参自动修复。下一步应在新交易日检验已冻结模型的概率校准、信号条件下方向命中及真实成本，避免在现有后三日追加搜索制造更高分数。

## 核验与资源

4项测试验证训练前缀复用、拒绝最终日期参与选模、准确率/LogLoss选模分离、未来目标扰动不改变训练样本及特征。独立重建{audit['prediction_points']:,}个模型概率点、{audit['scalar_labels']}个标签点，复演{audit['strategy_replays']}次策略、{audit['trade_records']}条跨方案成交；重复交易不算独立样本。旧{audit['protected_files']:,}项文件哈希保持不变。

共{complete['training_paths']}条训练路径，累计任务时长{resources.seconds.sum():.1f}秒，任务会并发；训练/评估总墙钟{complete['wall_seconds']:.1f}秒。单进程峰值RSS最大{resources.peak_rss_gib.max():.2f}GiB，不等于全部进程同时峰值。各路径参数、权重、检查点预测、损失曲线、成交、审计和日志均独立保存。

[结果入口](../../04_实验结果/v26_CatBoost方向调参/README.md) · [冻结计划](../../04_实验结果/v26_CatBoost方向调参/plan.json) · [前日选模](../../04_实验结果/v26_CatBoost方向调参/model_selection.json) · [独立核验](../../04_实验结果/v26_CatBoost方向调参/audit.json)
'''
    (DOC/'第二十六版CatBoost方向调参与轮数验证报告.md').write_text(text,encoding='utf-8')
    summary = dict(selected=primary, baseline_accuracy=float(baseline.accuracy), selected_accuracy=float(candidate.accuracy),
                   delta_percentage_points=float(delta), early_pass=frozen['early_pass'], independent_unseen=False)
    dump(OUT/'summary.json',summary)
    print(summary,flush=True)


if __name__=='__main__':
    main()
