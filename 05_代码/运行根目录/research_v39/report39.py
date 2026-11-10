"""Explain10s recognition with exact counts, daily coverage and executable limits."""
from common39 import *
from evaluate39 import prediction
from metrics39 import decisions,anchor_mask
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def table(frame):return frame.to_markdown(index=False,floatfmt='.4f')

def main():
 meta,labels,full,x=load();selection=read(OUT/'selection.json');audit=read(OUT/'audit.json')
 early=pd.read_csv(OUT/'recognition_early.csv');final=pd.read_csv(OUT/'recognition_final.csv');selected=pd.read_csv(OUT/'selected_final.csv')
 scores=pd.concat([pd.read_csv(OUT/'checkpoints'/f'{m}_{p}_scores.csv') for m in [*CONFIGS,'blend'] for p in PHASES],ignore_index=True)
 csv(OUT/'prediction_scores.csv',scores)
 summary=selected[selected.domain.eq('all_points')&selected.day.eq('all')].copy()
 sparse=selected[selected.domain.eq('anchors13s')&selected.day.eq('all')].copy()
 chosen=summary[summary.role.eq('directed_f1')].iloc[0];conservative=summary[summary.role.eq('directed_f05')].iloc[0]
 event=summary[summary.role.eq('event_f1')].iloc[0]
 threshold_example=final[final.model.eq(conservative.model)&final['mode'].eq('directed')&final.domain.eq('all_points')&final.day.eq('all')&final.threshold.le(.4)]
 labelsummary=pd.read_csv(OUT/'label_coverage.csv');pop=labelsummary[labelsummary.day.eq('final')&labelsummary.target.eq('opp10_either')].iloc[0]
 display=['role','model','threshold','true_opportunities','scored_signals','true_positive','false_positive','precision','recall','unknown_signals']
 trades=pd.concat([pd.read_csv(OUT/f'strategies_{p}.csv') for p in ['early','final']],ignore_index=True)
 stratselect=read(OUT/'strategy_selection.json');strategy_final=trades[trades.phase.eq('final')&trades.stress.eq('base')]
 diag=strategy_final[strategy_final.id.eq(stratselect['diagnostic'])]
 # Persist row evidence for frozen choices; do not infer opportunities on missing labels.
 test=np.flatnonzero(meta.trade_date.isin(FOLDS['final'][1]));truth=labels.iloc[test].reset_index(drop=True)
 known=truth[BINARY[:2]].notna().all(axis=1);baselines=[]
 for side in ['long','short']:
  hits=int(truth.loc[known,f'opp10_{side}'].sum())
  baselines.append(dict(rule=f'always_{side}',signals=int(known.sum()),hits=hits,
      precision=hits/int(known.sum()),recall=hits/int(pop.positive)))
 baselines=pd.DataFrame(baselines);csv(OUT/'always_side_baselines.csv',baselines)
 evidence=[];sides=[]
 for role,r in selection['roles'].items():
  if r is None:continue
  p=prediction(r['model'],'final');on,side,conf=decisions(p,r['mode'],r['threshold'])
  pair=truth[BINARY[:2]].to_numpy();known=np.isfinite(pair).all(1);either=np.nan_to_num(pair).max(1)>0
  correct=np.nan_to_num(pair[np.arange(len(pair)),side])>0
  e=p[['ts_ns','trade_date','session_id']].copy();e.insert(0,'role',role)
  e['score']=conf;e['selected']=on;e['predicted_side']=np.where(side==0,'long','short')
  e['label_known']=known;e['true_either_opportunity']=np.where(known,either,np.nan)
  e['selected_side_profitable']=np.where(known,correct,np.nan)
  e['recognized']=np.where(known,on&(either if r['mode']=='event' else correct),np.nan)
  e['actual_selected_net_cny']=np.where(side==0,truth.net10_long_bps,truth.net10_short_bps)*p.notional_cny/10000
  evidence.append(e)
  if r['mode']!='event':
   for j,name in enumerate(['long','short']):
    g=known&on&(side==j);n=int(g.sum());true=int((known&(pair[:,j]>0)).sum());tp=int((g&(pair[:,j]>0)).sum())
    sides.append(dict(role=role,side=name,true_opportunities=true,signals=n,hits=tp,precision=tp/max(n,1),recall=tp/max(true,1)))
 evidence=pd.concat(evidence,ignore_index=True);evidence.to_parquet(OUT/'recognized_point_evidence.parquet',index=False)
 sideframe=pd.DataFrame(sides);csv(OUT/'side_recognition.csv',sideframe)
 # Compare eight- and ten-second direction models on their own labels, and on a
 # common labeled domain; neither is a guaranteed economic hit-rate.
 compare=[]
 oldy=pd.read_parquet(V38/'labels.parquet').iloc[test].reset_index(drop=True)
 for m in CONFIGS:
  oldp=pd.read_parquet(V38/'predictions'/f'{m}_final.parquet');newp=prediction(m,'final')
  common=(oldy.direction>=0)&(truth.direction10>=0)
  olda=oldp[['p_down','p_flat','p_up']].to_numpy().argmax(1);newa=newp[PROBS].to_numpy().argmax(1)
  compare.append(dict(model=m,paired_direction_samples=int(common.sum()),accuracy8_common=float((olda[common]==oldy.direction[common]).mean()),
    accuracy10_common=float((newa[common]==truth.direction10[common]).mean()),
    changed_direction_labels=int((oldy.direction[common]!=truth.direction10[common]).sum()),
    interpretation='Different target horizons and added binary tasks; not a same-label accuracy gain'))
 compare=pd.DataFrame(compare);csv(OUT/'eight_to_ten_comparison.csv',compare)
 train=pd.DataFrame([{k:v for k,v in read(OUT/'checkpoints'/f'{m}_{p}.json').items() if k!='files'} for m in CONFIGS for p in PHASES])
 csv(OUT/'training_summary.csv',train)
 # Precision/recall threshold curves are diagnostic, never retrospective top-k trading.
 fig,axes=plt.subplots(1,2,figsize=(11.8,4.3),layout='constrained')
 for ax,role,mode in [(axes[0],'directed_f1','directed'),(axes[1],'event_f1','event')]:
  r=selection['roles'][role];g=final[final.model.eq(r['model'])&final['mode'].eq(mode)&final.domain.eq('all_points')&final.day.eq('all')].sort_values('recall')
  ax.plot(g.recall*100,g.precision*100,'o-',color='#287d8e',label=r['model'])
  point=summary[summary.role.eq(role)].iloc[0];ax.scatter([point.recall*100],[point.precision*100],s=90,color='#bd554f',label='Frozen early threshold',zorder=4)
  ax.set(xlabel='Recall of real profitable points (%)',ylabel='Precision among scored signals (%)',title='Correct side required' if mode=='directed' else 'Timing only, side not required')
  ax.grid(alpha=.2);ax.legend()
 fig.savefig(OUT/'plots/recognition_precision_recall.png',dpi=160);plt.close(fig)
 dayrows=selected[selected.role.eq('directed_f1')&selected.domain.eq('all_points')&selected.day.ne('all')]
 fig,ax=plt.subplots(figsize=(9,4),layout='constrained');pos=np.arange(len(dayrows))
 ax.bar(pos-.18,dayrows.true_opportunities,width=.36,label='All real opportunities',color='#a8c6cd')
 ax.bar(pos+.18,dayrows.true_positive,width=.36,label='Recognized with correct side',color='#2b6e80')
 ax.set_xticks(pos,dayrows.day);ax.set(ylabel='Overlapping prediction points',title='Frozen10s detector: daily opportunity coverage');ax.legend()
 fig.savefig(OUT/'plots/daily_recognition.png',dpi=160);plt.close(fig)
 resources=[]
 for phase in ['early','final']:
  q=pd.read_csv(LOG/f'resources_{phase}.csv');a=q.gpu.str.split(',',expand=True).astype(float)
  resources.append(dict(phase=phase,cpu_mean=q.cpu_percent.mean(),cpu_peak=q.cpu_percent.max(),gpu_mean=a[0].mean(),gpu_peak=a[0].max(),gpu_memory_peak_mib=a[1].max(),available_ram_min_gb=q.available_gb.min()))
 resources=pd.DataFrame(resources)
 daily=[];ledger=[]
 for r in trades.itertuples(index=False):
  d=pd.read_csv(OUT/'runs'/f'{r.tag}_daily.csv');d.insert(0,'tag',r.tag);daily.append(d)
  t=pd.read_parquet(OUT/'runs'/f'{r.tag}.parquet');t.insert(0,'tag',r.tag);ledger.append(t)
 daily=pd.concat(daily,ignore_index=True);ledger=pd.concat(ledger,ignore_index=True)
 csv(OUT/'daily_trading.csv',daily);ledger.to_parquet(OUT/'trade_ledger.parquet',index=False)
 sheets={'冻结方案识别率':summary,'每日识别率':selected[selected.domain.eq('all_points')&selected.day.ne('all')],
  '去重锚点识别率':sparse,'多空分别识别率':sideframe,'全部早期识别结果':early,'全部最终识别结果':final,
  '标签覆盖':labelsummary,'全部模型预测指标':scores,'模型训练':train,'八秒十秒对照':compare,
  '策略回测':trades,'每日开仓':daily,'逐手账本':ledger,'已选时点证据':evidence[evidence.selected],
  '始终单向基准':baselines,'CPU_GPU使用':resources,'独立核验':pd.DataFrame([audit])}
 excel=OUT/'十秒标签_盈利机会识别与回测.xlsx'
 from openpyxl.styles import Alignment,Font,PatternFill
 with pd.ExcelWriter(excel,engine='openpyxl') as writer:
  for name,frame in sheets.items():
   f=frame.copy()
   for c in f:
    if c.endswith('_ns'):f[c]=f[c].map(lambda v:str(int(v)) if pd.notna(v) else None)
   f.to_excel(writer,sheet_name=name,index=False);ws=writer.sheets[name];ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
   for cell in ws[1]:cell.font=Font(bold=True,color='FFFFFF');cell.fill=PatternFill('solid',fgColor='286879');cell.alignment=Alignment(wrap_text=True)
   for column in ws.columns:ws.column_dimensions[column[0].column_letter].width=min(46,max(13,max(len(str(c.value or '')) for c in list(column)[:80])+2))
 from openpyxl import load_workbook
 book=load_workbook(excel,read_only=True,data_only=True)
 for name,frame in sheets.items():assert book[name].max_row==len(frame)+1
 book.close()
 report=f'''# v39 统一十秒预测标签：14%盈利机会能识别多少

本轮45个模型包全部重新训练，CPU两个六线程进程与RTX5060Ti并行；对照438/515/筛选96因子、CatBoost/LightGBM/GRU/TCN、0/5/10/15/20/30/45/60秒完整历史窗口及早期选定的等权融合。所有旧八秒输出均已在新版本改为十秒，旧版冻结产物保留，不覆盖或伪称已经按十秒训练。

## 直接回答

后三日共有{int(pop.total):,}个合格决策点，其中{int(pop.valid):,}个有完整双侧十秒经济标签。真实至少一个方向盈利的点为**{int(pop.positive):,}个，占{pop.positive_rate:.2%}**，与此前14.27%的统计逐点一致。其余缺失标签点仍产生预测，也进入回测，但不会被统计为假阳性或真阴性。

按17/18日提前选定的方向加机会识别方案`{chosen.model}`，门槛{chosen.threshold:g}：在上述真实机会中，**选对盈利方向并识别出{int(chosen.true_positive):,}个，召回率{chosen.recall:.2%}**。它共发出{int(chosen.scored_signals):,}个有标签的信号，精确率**{chosen.precision:.2%}**，误报{int(chosen.false_positive):,}个；另有{int(chosen.unknown_signals):,}个信号标签未知，单列不评分。

这组方案实际上选中了{chosen.scored_signals/pop.valid:.2%}的有效时点，仍接近广泛开仓，不能仅凭召回率超过一半就判断筛选有效。完全不训练、每个时点都猜多或都猜空的描述基准如下；同时列出两侧，不用最终结果选择其中一侧。它们也不是可执行的无限仓位策略。

{table(baselines)}

更重视精确率的早期F0.5选择：`{conservative.model}`，门槛{conservative.threshold:g}，识别{int(conservative.true_positive):,}个，召回{conservative.recall:.2%}，精确率{conservative.precision:.2%}。这不是从最终日期里倒选出的最优结果。

只问“这个时点之后是否任一侧盈利”、不要求模型选对方向时，早期选定事件检测器识别{int(event.true_positive):,}个，召回{event.recall:.2%}、精确率{event.precision:.2%}。**该数字不能当作实际多空交易胜率**。两个方向均需分别识别：

{table(sideframe)}

## 标签究竟改了什么

|用途|v38旧预测目标|本轮目标|
|---|---|---|
|方向|8秒后涨/平/跌|10秒后涨/平/跌，±1跳分界|
|开仓经济性|8秒多空净收益率|10秒多空可执行净收益率|
|持仓继续价值|再持有8秒相对现在平仓|再持有10秒相对现在平仓|
|方向是否兑现|持有至少8秒后检查|持有至少10秒后检查|
|盈利机会分类|没有独立完整三头分类|10秒做多盈利概率、做空盈利概率、任一侧盈利概率|
|一分钟空间|60秒振幅/RV|继续60秒，因其不是八秒目标|

本轮的14.27%指**固定在决策后10秒提交平仓，再按100ms延迟和可成交报价执行**的净盈利机会。它不是10秒路径上的最高价机会，也不是高频重复点之间相互独立的交易数。可成交价格始终多ask开bid平，空bid开ask平；每手开20、平0、开平各半跳，往返固定120元，加真实报价价差。价格单位来自SC一跳0.1元/桶、一手1000桶，一跳100元。没有改成往返合计半跳70元。

经济标签以决策点已知中价乘1000作为分母，存储bps。方向、收益、持仓继续价值、60秒空间分别使用有效掩码。十秒经济标签沿用上次研究的端点与报价缺口规则，未为提高机会率更换分母；额外保留60秒标签所需的时间隔离。

## 怎样算识别成功

召回率＝模型选择了盈利方向的真实机会点数 ÷ 全部6,785个真实机会点。精确率＝上述识别成功点数 ÷ 有标签的模型信号数。机会检测只预测“会不会出现机会”，另行评分；不能把选错方向但碰巧遇到机会算成功。

模型可以因阈值低而提高召回率，同时产生很多误报。因此不能只报“抓到了多少个”。随机选边的单点盈利率约是14.27%的一半，而预测“全部不盈利”的分类准确率可达85.73%，这种准确率对抓盈利机会没有帮助。本轮重点报precision/recall、F1、F0.5和PR-AUC/AP。

{table(summary[display])}

预先列入实验的阈值，在同一个偏精确率模型上的结果如下。这是阈值敏感性说明，不把最终表现更好的某行追认为正式选择。提高阈值会显著减少信号和召回，精确率也未必单调提高：

{table(threshold_example[['threshold','scored_signals','true_positive','false_positive','precision','recall']])}

![精确率召回率](../../04_实验结果/v39_十秒统一标签/plots/recognition_precision_recall.png)

逐日表现：

{table(selected[selected.domain.eq('all_points')&selected.day.ne('all')][['role','day','true_opportunities','scored_signals','true_positive','precision','recall','unknown_signals']])}

![逐日机会覆盖](../../04_实验结果/v39_十秒统一标签/plots/daily_recognition.png)

## 降低重复时点影响

按每个交易时段的首个候选点开始，此后每隔至少13秒取一个锚点，全部在查看未来标签之前确定。同一组冻结模型和阈值的结果如下；没有重新挑阈值。这些锚点避免十秒标签重叠，但行情仍有相关性，不能宣称统计独立。

{table(sparse[display])}

## 训练、校准与选模

前两折为15/16日拟合评17日、15至17日拟合评18日；两折选择后，再用15至18日训练评22至24日。每折历史后20%仅用于早停及校准，与拟合段隔开120秒及标签结束后10秒，校准后不全量重训。因子筛选、标准化、目标缩放和日权重只使用更早训练段；96因子用拟合段机会模型重要性和相关性筛选。

树模型保持上一轮的低学习率、多轮预算，CPU并行；GPU网络使用完整因子快照，新增三头盈利分类损失，与方向和六个回归任务联合训练，缺失标签不参与对应任务损失。二分类保持自然频率，不把人为平衡后的分数直接解释为盈利概率；用历史校准段对logit做逻辑回归校准，负斜率则退回常数概率。方向温度校准，收益加历史平均残差校准，原始与校准预测都保存。

每模型阈值固定搜索0.05至0.9；模型和阈值只用早期按F1/F0.5分别选择，且每折至少20个有效信号。只有两折精确率均达到50%且各有20个以上信号，才提供precision50选择；本轮该选择为`{selection['roles']['precision50']}`。选择融合的树和网络仅依据早期双侧AP。最终全模型曲线仅作说明，不用于更换冻结选择。

八秒与十秒模型的同覆盖对照另存Excel。因为目标变了，分类发生率、机会率和任务损失也改变，不能把两个不同目标的准确率差叫作同一个任务上的提升。八秒历史因子名称属于输入统计，不属于预测目标，无需删除。

## 真实回测

十秒标签不会强制所有长持仓策略十秒平仓：本轮另保留固定十秒作为标签兑现对照、60秒价格止盈止损以及120秒滚动方向/继续价值管理。10秒继续价值为相对立即平仓的增量，已付开仓费不重复扣除。多空加待开仓合计最多十手，每笔独立；日已成交加待开仓上限20，开仓间隔30/120秒。共享一档成交量、先平后开、100ms延迟；结束前70秒不新开、提前10秒清仓。

每天20手的目标和6,785个重叠机会点的召回率是不同尺度。回测信号不按未来标签是否完整进行筛选，也不根据全天未来得分取Top20。包括单边一跳滑点、500ms延迟、一手持仓上限压力测试。正式策略：**{stratselect['official']}**。早期诊断选择最终基准：

{table(diag[['id','trades','net_cny','mtm_drawdown','min_daily_entries','max_daily_entries']])}

全部基准回测：

{table(strategy_final[['id','trades','net_cny','mtm_drawdown','min_daily_entries','max_daily_entries']])}

开仓预测为正净收益的方案若不成交，会明确报告零交易；不会把空仓零收益称为盈利。识别统计中的假阳性可能亏得比真阳性赚得多，因此召回率提高本身不证明策略净盈利。

## 核验与产物

全部预测标签与上次14%机会研究逐点核对；本轮独立单手标签/方向/继续价值核验{audit['labels']}项，45模型包重算{audit['prediction_rows']:,}个预测点，GPU按原精度和批次全量重算、树每包64点。固定最终识别方案用独立逐行计数复算，{audit['ledgers']}份账户账本、{audit['independent_accounts']}组独立事件回放和净值重建通过，未平仓{audit['unresolved_runs']}。初稿CSV读取/冻结和统计定义在成功拟合之前纠正，初稿原件保留于pretraining_correction；未改动旧v38产物。

七个交易日都曾反复研发，22至24日是时间在后评价，不是全新独立测试。当前数据的结论需要新增交易日验证。实际CPU/GPU资源采样见Excel，不声称显卡全程满载。

- [完整Excel](../../04_实验结果/v39_十秒统一标签/十秒标签_盈利机会识别与回测.xlsx)
- [逐点识别证据](../../04_实验结果/v39_十秒统一标签/recognized_point_evidence.parquet)
- [冻结模型与阈值](../../04_实验结果/v39_十秒统一标签/selection.json)
- [核验结果](../../04_实验结果/v39_十秒统一标签/audit.json)
'''
 (DOC/'第三十九版十秒标签与盈利机会识别.md').write_text(report,encoding='utf-8')
 (OUT/'README.md').write_text('# v39 十秒统一标签\n\n[完整报告](../../02_研究文档/v39/第三十九版十秒标签与盈利机会识别.md) · [Excel](十秒标签_盈利机会识别与回测.xlsx)\n\n旧八秒方向、收益和继续价值全部在本版改成十秒并重训；原八秒版本保留。标签机会定义为固定十秒可执行净盈利，不是事后最高收益。\n\n`selected_final.csv`为冻结阈值识别率，`recognition_final.csv`为全部阈值诊断，`recognized_point_evidence.parquet`保留命中/误报和未知标签逐点证据。`runs/`、`curves/`保存账户回测。`plan.json`、`selection.json`、`strategy_selection.json`为分阶段冻结。`pretraining_correction/`保存成功拟合前的初稿修正证据。\n',encoding='utf-8')
 # DataFrame records can contain NaN for roles without a frozen choice;
 # normalize those optional fields before the strict JSON writer.
 def json_records(frame):
  return json.loads(frame.to_json(orient='records'))
 result=dict(models=len(CONFIGS)*3,true_opportunities=int(pop.positive),valid_points=int(pop.valid),
             recognition=json_records(summary),official=stratselect['official'],diagnostic=json_records(diag),backtests=len(trades))
 dump(OUT/'summary.json',result);print('REPORT',json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
