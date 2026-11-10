"""Readable experiment report, all-results workbook and standalone plots."""
from common41 import *
from metrics41 import decisions
from strategy41 import POLICIES
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from openpyxl.styles import Font,PatternFill,Alignment
from openpyxl import load_workbook

CN={'model':'模型','family':'模型类型','phase':'验证阶段','day':'日期','target':'预测目标',
    'mean_side_AP':'多空平均AP','mean_side_base_rate':'多空平均机会基准比例','either_AP':'任一方向AP',
    'mean_side_brier':'多空平均概率误差','max_predicted_net_cny':'最高校准预测净盈利_元',
    'max_conservative_net_cost_ratio':'最高双预测净盈利成本比','magnitude_signals':'通过两倍成本的信号点',
    'positive_net_signals_before_two_cost_gate':'收紧前双预测正净盈利信号点',
    'tested_strategies':'基础策略组合数','active_strategies':'有成交组合数','positive_strategies':'盈利组合数',
    'early_selected_id':'提前选定策略','selected_trades':'选定策略成交数','selected_net_cny':'选定策略净损益_元',
    'selected_max_drawdown':'选定策略最大回撤_元','selected_win_rate':'选定策略胜率',
    'descriptive_best_net_cny':'事后表内最高净损益_不作选择',
    'total':'全部点数','valid':'有效点数','unknown':'未知点数','old_any_positive':'原净盈利机会点',
    'long_positive':'两倍成本多头机会点','short_positive':'两倍成本空头机会点',
    'either_positive':'两倍成本任一方向机会点','either_rate':'任一方向机会比例',
    'mean_required_net_cny':'平均所需净盈利_元','trades':'成交笔数','net_cny':'净损益_元',
    'gross_cny':'报价毛损益_元','fee_cny':'手续费_元','slippage_cny':'滑点_元',
    'mtm_drawdown':'盯市最大回撤_元','win_rate':'成交胜率','hold':'退出策略','spacing':'发单间隔_秒',
    'mode':'入场方式','threshold':'概率门槛','stress':'压力场景','cap':'最大手数',
    'unresolved_positions':'未完整平仓手数','all_signals':'全部信号点','scored_signals':'可评分信号点',
    'true_positive':'选中真实机会点','precision':'精确率','recall':'召回率','unknown_signals':'标签未知信号点'}


def main():
    audit=read(OUT/'audit.json');assert audit['passed']
    test_log=(LOG/'tests.log').read_text()
    assert 'Ran 6 tests' in test_log and '\nOK' in test_log
    labels=pd.read_csv(OUT/'label_rates.csv')
    scores=pd.concat([pd.read_csv(OUT/'checkpoints'/f'{m}_{p}_scores.csv') for m in [*CONFIGS,'blend'] for p in PHASES],ignore_index=True)
    csv(OUT/'prediction_scores.csv',scores)
    early=pd.read_csv(OUT/'strategies_early.csv');final=pd.read_csv(OUT/'strategies_final.csv')
    selected=read(OUT/'strategy_selection.json');base=final[final.stress.eq('base')]
    reps=base[base.id.isin(selected['representatives'])].copy()
    csv(OUT/'early_selected_final.csv',reps)
    rows=[];funnel=[]
    for model in [*CONFIGS,'blend']:
        p=pd.read_parquet(OUT/'predictions'/f'{model}_final.parquet')
        y=scores[scores.model.eq(model)&scores.phase.eq('final')&scores.day.eq('all')]
        directed=y[y.target.isin(BINARY[:2])]
        req=2*cost_cny(p)
        predicted=p[TARGETS[:2]].to_numpy()*p.notional_cny.to_numpy()[:,None]/10000
        raw=p[['raw_'+c for c in TARGETS[:2]]].to_numpy()*p.notional_cny.to_numpy()[:,None]/10000
        magnitude=((predicted>=req[:,None])&(raw>=req[:,None])).any(1)
        positive=((predicted>0)&(raw>0)).any(1)
        net_sel,_,_=decisions(p,'net',0.)
        chosen=reps[reps.model.eq(model)].iloc[0]
        on=base[base.model.eq(model)]
        row=dict(model=model,family=CONFIGS[model]['kind'] if model in CONFIGS else 'blend',
            mean_side_AP=float(directed.average_precision.mean()),
            mean_side_base_rate=float(directed.base_rate.mean()),
            either_AP=float(y[y.target.eq(BINARY[2])].average_precision.iloc[0]),
            mean_side_brier=float(directed.brier.mean()),
            max_predicted_net_cny=float(predicted.max()),
            max_conservative_net_cost_ratio=float((np.minimum(raw,predicted)/cost_cny(p)[:,None]).max()),
            positive_net_signals_before_two_cost_gate=int(positive.sum()),
            magnitude_signals=int(magnitude.sum()),tested_strategies=len(on),
            active_strategies=int(on.trades.gt(0).sum()),
            positive_strategies=int((on.net_cny.gt(0)&on.unresolved_positions.eq(0)).sum()),
            early_selected_id=chosen.id,selected_trades=int(chosen.trades),selected_net_cny=float(chosen.net_cny),
            selected_max_drawdown=float(chosen.mtm_drawdown),selected_win_rate=chosen.win_rate,
            descriptive_best_net_cny=float(on[on.unresolved_positions.eq(0)].net_cny.max()))
        rows.append(row)
        for name,mask in [('all_predictions',np.ones(len(p),bool)),('magnitude_ge_2cost',magnitude),
                          ('positive_net_before_two_cost_gate',positive),
                          ('also_spread_and_session',net_sel&p.spread.le(EX.max_spread).to_numpy()&((p.close_ns-p.ts_ns).to_numpy()>70*NS))]:
            funnel.append(dict(model=model,stage=name,points=int(mask.sum())))
    models=pd.DataFrame(rows);csv(OUT/'model_summary.csv',models);csv(OUT/'signal_funnel.csv',pd.DataFrame(funnel))
    training=pd.DataFrame([{k:v for k,v in read(OUT/'checkpoints'/f'{m}_{p}.json').items() if k!='files'} for m in CONFIGS for p in PHASES])
    csv(OUT/'training_summary.csv',training)
    # Record actual strategy entries with both predictions and the contemporaneous
    # cost threshold so the user can inspect any supposed two-cost entry.
    ledgers=[];daily=[]
    for r in pd.concat([early,final],ignore_index=True).itertuples(index=False):
        d=pd.read_csv(OUT/'runs'/f'{r.tag}_daily.csv');d.insert(0,'tag',r.tag);daily.append(d)
        if r.trades:
            t=pd.read_parquet(OUT/'runs'/f'{r.tag}.parquet');t.insert(0,'tag',r.tag);ledgers.append(t)
    ledger=pd.concat(ledgers,ignore_index=True) if ledgers else pd.DataFrame(columns=['tag','net_cny'])
    days=pd.concat(daily,ignore_index=True)
    csv(OUT/'all_trades.csv',ledger);csv(OUT/'daily_results.csv',days)
    recognition=pd.read_csv(OUT/'selected_final.csv')
    prior=[]
    for version,path in [('v39',V39),('v40',V40)]:
        sf=path/'strategies_final.csv'
        if sf.exists():
            f=pd.read_csv(sf)
            if len(f):
                f=f[f.stress.eq('base')]
                prior.append(dict(version=version,source=str(sf.relative_to(WORKSPACE)),strategies=len(f),
                    active=int(f.trades.gt(0).sum()),positive=int(f.net_cny.gt(0).sum()),
                    descriptive_best_net=float(f.net_cny.max()),status='historical saved results, different target/gate; not rerun in this experiment'))
    prior=pd.DataFrame(prior);csv(OUT/'historical_context.csv',prior)
    policies=pd.DataFrame([dict(policy=name,**value) for name,value in POLICIES.items()])
    workbook=OUT/'两倍成本门槛_全部模型与策略测试.xlsx'
    sheets={'实验说明':pd.DataFrame([
        dict(项目='入场门槛',说明='原始及校准后预测的10秒内最大净收益均 >= 2*(当前价差金额+手续费20+双边滑点100)'),
        dict(项目='选择规则',说明='17/18日选择模型融合与策略；22/23/24只评价。全部七日已参与研究。'),
        dict(项目='范围',说明='23配置69模型包，另加融合；8种退出、3档发单间隔、3种入场方式；不等同历版所有参数排列全部重跑。'),
        dict(项目='字段含义',说明='mean_side_AP为两侧PR排序平均；descriptive_best仅事后全表最大值，不是提前选定收益。'),
        dict(项目='机会与兑现',说明='最大净收益是未来路径报价空间；实际收益按信号、延迟、盘口量与退出规则回放。'),
        dict(项目='零交易',说明='不满足两倍成本门槛则空仓，不视为盈利策略。')]),
        '标签与机会数':labels,'全部模型汇总':models,'提前选定策略':reps,
        '模型全部评分':scores,'模型识别明细':recognition,'信号漏斗':pd.DataFrame(funnel),
        '前两折全部策略':early,'后三日全部策略':final,'逐日结果':days,'逐手成交':ledger,
        '策略规则':policies,'训练记录':training,'历史结果出处':prior}
    with pd.ExcelWriter(workbook,engine='openpyxl') as writer:
        for name,frame in sheets.items():
            export=frame.copy()
            for col in export.columns:
                if col.endswith('_ns'):export[col]=export[col].astype('string')
            export=export.rename(columns=CN)
            export.to_excel(writer,sheet_name=name,index=False);ws=writer.sheets[name]
            ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
            for c in ws[1]:
                c.font=Font(bold=True,color='FFFFFF');c.fill=PatternFill('solid',fgColor='286879');c.alignment=Alignment(wrap_text=True)
            for col in ws.columns:
                letter=col[0].column_letter
                ws.column_dimensions[letter].width=min(54,max(14,max(len(str(c.value or '')) for c in col[:80])+2))
    loaded=load_workbook(workbook,read_only=True,data_only=True)
    counts={k:loaded[k].max_row-1 for k in sheets}
    assert all(counts[k]==len(v) for k,v in sheets.items());loaded.close()
    dump(OUT/'workbook_check.json',dict(passed=True,rows=counts,sha256=digest(workbook)))
    plot=models.sort_values('mean_side_AP')
    fig,ax=plt.subplots(figsize=(10,8),layout='constrained')
    ax.barh(plot.model,plot.mean_side_AP,color='#287d8e')
    ax.axvline(plot.mean_side_base_rate.iloc[0],color='#c46849',ls='--',label='Mean side positive rate')
    ax.set(xlabel='Mean long/short average precision',title='Net >= 2 x all-in cost: final-period ranking')
    ax.legend();fig.savefig(OUT/'plots/model_average_precision.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,8),layout='constrained')
    plot=models.sort_values('max_conservative_net_cost_ratio')
    ax.barh(plot.model,plot.max_conservative_net_cost_ratio,color='#287d8e')
    ax.axvline(2,color='#c46849',ls='--',label='Required ratio = 2')
    ax.set(xlabel='Maximum min(raw, calibrated) predicted net / known cost',title='Do forecasts clear the required magnitude?')
    ax.legend();fig.savefig(OUT/'plots/predicted_net_cost_ratio.png',dpi=150);plt.close(fig)
    pop=labels[labels.day.eq('final')].iloc[0]
    display=models[['model','mean_side_AP','magnitude_signals','active_strategies','selected_trades','selected_net_cny']].rename(columns=CN)
    active=base[base.trades.gt(0)&base.unresolved_positions.eq(0)]
    diag=base[base.id.eq(selected['diagnostic'])]
    diagtext='前两折没有至少10笔且已完整平仓的诊断候选。' if diag.empty else f"前两折提前选定的诊断策略为 `{diag.id.iloc[0]}`，后三日{int(diag.trades.iloc[0])}笔、净损益{diag.net_cny.iloc[0]:,.0f}元。"
    report=f'''# v41 两倍成本门槛：模型与策略完整测试

本轮已新训练{audit['models']}个模型包，完成{audit['strategies']:,}次账户回放并通过审计。严格门槛下，后三日{len(models)}组预测中{int(models.magnitude_signals.gt(0).sum())}组出现达标信号；{len(base):,}个基础策略组合中{len(active)}个有完整成交、{int(active.net_cny.gt(0).sum())}个净盈利。提前选择的正式策略为`{selected['official']}`。{diagtext}

## “赚两倍成本”的实际定义

采用更严格的解释：扣完买卖价差、手续费及滑点之后，预测净盈利至少等于已知总成本的两倍。已知总成本 = 当前价差×100元/跳 + 开仓20元 + 平仓0元 + 开平各半跳共100元。价差1/2/3跳时成本分别220/320/420元，预测净盈利门槛分别440/640/840元。

净盈利本身已经按多头ask开bid平、空头bid开ask平，并扣固定120元计算；比较两倍成本是入场利润要求，不从净收益中再扣一次价差。当前价差是发单时可知的成本估计，不能提前知道未来平仓价差。

标签仍观察当前发起的开仓到决策后10秒内的未来路径，达到要求标1；多空分别训练。确认未成交记0，路径缺失或无法观察平仓量保持未知。**所有策略都要求原始预测和校准后预测同时达到两倍成本。** 概率或方向过滤只会进一步收紧。

最后三日{int(pop.valid):,}个有效点中，原“净收益>0”有{int(pop.old_any_positive):,}点（{pop.old_any_positive/pop.valid:.2%}）；新“两倍全部成本”有{int(pop.either_positive):,}点（{pop.either_rate:.2%}）。其中做多{int(pop.long_positive)}点、做空{int(pop.short_positive)}点。这些是高度重叠的行情点，不是独立交易数。

## 覆盖范围

CatBoost当前438/扩展515/训练内筛选96因子，LightGBM浅/深树，XGBoost、ExtraTrees及线性Ridge/Logistic，共8个CPU配置。GPU含原八档0/5/10/15/20/30/45/60秒GRU、60秒低学习率GRU、60秒TCN，新增120秒GRU、60/120秒LSTM、60秒注意力网络与当前MLP，共15个配置；另对提前选定的树和网络做等权融合。全部使用同一批因果特征与决策点。完整历史窗口保留每条快照。

本轮复测了主要历史模型族和退出方法，没有把v01～v40每个旧参数、300秒历史或旧费用条件全部穷举。300秒会改变共同样本域，本轮最长采用已有共同域可支持的120秒。

8种退出：固定10秒、10秒内两倍成本止盈/500元止损、60秒两倍成本止盈/500元止损、固定60秒、60秒500/400元止盈止损、同条件加反向确认、120秒800/500元及持仓价值退出、120秒移动止盈（浮盈400元启动、回撤300元退出、止损600元）。每种比较0/30/120秒发单间隔，以及纯金额门槛、金额+机会概率、金额+方向信号三种入场。每手独立记账，多空可并存，总持仓和待成交合计最多10手、每天最多20手。

每个模型在前两折选定一个代表策略，最后三日另测每边1跳滑点、500ms延迟和最多1手。滑点加大时入场的两倍成本门槛也同步提高；这属于整套政策压力测试，不是固定成交逐笔扣费。

## 模型与提前选择的策略

AP衡量机会排序能力，不能等同于胜率。下表交易及收益来自前两折提前选定的代表策略，不用后三日结果重新选赢家；零交易的0元不能称为主动盈利。

{display.to_markdown(index=False,floatfmt='.5f')}

模型预测了10秒内可达净收益空间；实际策略退出仍只使用当时可见报价与预测，平仓有100ms延迟并受盘口量约束。60/120秒持仓是退出政策对照，没有把10秒目标说成60/120秒盈利预测。

## 时间隔离、审计和局限

15～16日训练预测17日，15～17日训练预测18日，15～18日训练预测22～24日。每折训练内最后20%按时间用于早停与校准，特征标准化和筛选只使用拟合段。多任务仍保留10秒方向、60秒振幅/RV及10秒持仓增量，因此隔离使用所有目标最晚结束时间，再加10秒，且拟合与校准历史窗口留120秒隔离。未来标签是否有效只影响训练评分，不筛掉实时预测点。

6项行为测试通过，其中包含8种退出规则的64组随机双执行器对照。另从原始报价核对{audit['raw_quote_label_checks']:,}条方向标签，全部{audit['prediction_rows']:,}行基础模型预测已验证覆盖与范围，重载模型复算{audit['reproduced_predictions']:,}行；核查全部{audit['strategies']:,}条回放记录、{audit['trades_checked']:,}条跨策略成交，逐笔验证原始/校准预测门槛及费用、延迟、共享盘口量。含信号的{audit['nonempty_intent_replays']}条策略由独立事件执行器重放，其余{audit['verified_zero_intent_replays']}条确认无入场意图；实际零交易意味着本轮没有可供验证的真实样本成交。输入历史产物哈希未变。

两倍成本标签的正样本只有约0.7%，高准确率可能仅来自全预测无机会；应看精确率、召回率、PR排序和最终净损益。全部七日已反复参与研究，时间前推不意味着新增独立未见验证，更不构成实盘盈利证明。

## 完整证据

- [全部模型与策略Excel](../../04_实验结果/v41_两倍成本机会模型与策略/两倍成本门槛_全部模型与策略测试.xlsx)
- [全部模型汇总](../../04_实验结果/v41_两倍成本机会模型与策略/model_summary.csv)
- [后三日全部策略](../../04_实验结果/v41_两倍成本机会模型与策略/strategies_final.csv)
- [逐手成交](../../04_实验结果/v41_两倍成本机会模型与策略/all_trades.csv)
- [独立审计](../../04_实验结果/v41_两倍成本机会模型与策略/audit.json)
- [代码入口](../../05_代码/运行根目录/research_v41/README.md)
'''
    (DOC/'两倍成本门槛模型与策略测试报告.md').write_text(report,encoding='utf-8')
    (OUT/'README.md').write_text('''# v41 两倍成本机会模型与策略

[完整报告](../../02_研究文档/v41/两倍成本门槛模型与策略测试报告.md) · [全部结果Excel](两倍成本门槛_全部模型与策略测试.xlsx) · [全部模型汇总](model_summary.csv) · [独立审计](audit.json)

所有策略均要求原始与校准后预测的净收益空间 >= 2 × 当前已知全部成本。净收益已扣价差及固定120元，不重复扣费。

`model_summary.csv`和`early_selected_final.csv`展示提前选定的结果；`strategies_early/final.csv`保留所有组合，包括零交易。`runs/`为逐策略成交与日结果；`predictions/`、`models/`保留新训练产物；`model_plan.json`、`selection.json`、`strategy_selection.json`记录依次冻结过程。所有日期均为已研究样本。
''',encoding='utf-8')
    dump(OUT/'delivery.json',dict(complete=True,models=audit['models'],replays=audit['strategies'],
        official=selected['official'],diagnostic=selected['diagnostic'],active_final_strategies=len(active),
        positive_final_strategies=int(active.net_cny.gt(0).sum()),
        workbook_sha256=digest(workbook),audit_sha256=digest(OUT/'audit.json')))
    print(models.to_string(index=False),flush=True)
    print('REPORT_DONE',workbook,flush=True)


if __name__=='__main__':main()
