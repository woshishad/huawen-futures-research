from common30 import *
from report27 import font,paragraph,heading,table,add_footer
from docx import Document
from docx.shared import Cm,Pt
from docx.oxml.ns import qn
from openpyxl import load_workbook
from openpyxl.styles import Font,PatternFill
import shutil
NAME='期货预测与交易研究_ABCD面试报告'

def main():
 selection=read(OUT/'frozen_selection.json');choices=selection['choices']
 results=pd.read_csv(OUT/'strategy_final.csv');early=pd.read_csv(OUT/'strategy_early.csv')
 for frame in [results,early]:frame['slippage_cny']=frame.trades*np.where(frame.stress.eq('extra_half_tick'),200.,100.)
 scores=pd.read_csv(OUT/'prediction_scores.csv');final_scores=scores[scores.phase=='final']
 holding=pd.read_csv(OUT/'holding_strategy_final.csv');holding_early=pd.read_csv(OUT/'holding_strategy_2026-06-18.csv')
 for frame in [holding,holding_early]:frame['slippage_cny']=frame.trades*np.where(frame.stress.eq('extra_half_tick'),200.,100.)
 hchoice=read(OUT/'holding_selection.json');audit=read(OUT/'audit.json')
 selected={b:results[(results.id==r['id'])&(results.stress=='base')].iloc[0] for b,r in choices.items()}
 old=pd.read_csv(V29/'strategy_results_final.csv');old=old[(old.model=='d5_lr030_n700')&(old.variant=='direction')&(old.policy=='fixed60')&(old.stress=='base')].iloc[0]
 b=holding[(holding.source=='legacy')&(holding.stress=='base')].iloc[0]
 aggregate=final_scores.groupby('model',as_index=False).agg(mean_rmse=('rmse','mean'),mean_AP=('AP','mean'),mean_constant_rmse=('constant_rmse','mean'),features=('features','first'))
 early_score=scores[scores.phase.isin(EARLY)].groupby('model',as_index=False).agg(early_rmse=('rmse','mean'),early_AP=('AP','mean'))
 aggregate=aggregate.merge(early_score,on='model');csv(OUT/'model_comparison.csv',aggregate)
 drows=[]
 for m in SPECS:
  r=results[(results.model==m)&(results.branch=='C')&(results.horizon==60)&(results.threshold==0)&(results.stress=='base')].iloc[0]
  drows.append(dict(model=m,features=int(aggregate.set_index('model').loc[m,'features']),trades=int(r.trades),net_cny=r.net_cny,mtm_drawdown=r.mtm_drawdown))
 dtable=pd.DataFrame(drows).merge(aggregate,on=['model','features']);csv(OUT/'D_factor_comparison.csv',dtable)
 doc=Document();sec=doc.sections[0];sec.page_width=Cm(21);sec.page_height=Cm(29.7)
 sec.top_margin=Cm(1.3);sec.bottom_margin=Cm(1.3);sec.left_margin=Cm(1.55);sec.right_margin=Cm(1.55)
 sec.header_distance=Cm(.5);sec.footer_distance=Cm(.5)
 doc.styles['Normal'].font.name='Microsoft YaHei';doc.styles['Normal'].font.size=Pt(10)
 doc.styles['Normal']._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'Microsoft YaHei')
 doc.core_properties.title='SC2608短周期预测与交易研究';doc.core_properties.author=''
 def p(text,bold=False):
  out=paragraph(doc,text,10,bold,after=3);out.paragraph_format.line_spacing=Pt(14)
 paragraph(doc,'SC2608短周期预测与交易研究',16,True,'19574B',3)
 paragraph(doc,'面试研究报告｜新成本训练、联合开仓与持仓价值平仓｜2026年9月18日',9,False,'666666',5)
 p(f"后续三日：A新成本收益模型{selected['A'].net_cny:+,.0f}元，C联合开仓{selected['C'].net_cny:+,.0f}元；B持仓价值退出未触发，原对照仍为5笔+2,000元。本轮完成45次拟合及D因子对照，仍未证实稳定交易优势。",True)
 heading(doc,'1. 数据、验证与成本口径')
 p('数据为6月15、16、17、18、22、23、24日SC2608五档快照，共282,422条、65个原始字段。先检查异常盘口、重复时间、断流与累计成交量回退；跨休市或异常重置历史。当前训练比较使用180,512个具备60／120秒历史且满足报价条件的时点。')
 p('按日推进：15～16日训练→17日验证，15～17日训练→18日验证；选参后15～18日重训→22～24日评价。训练标签实际结束时间必须早于下一折，另留10秒隔离。七日均已被反复研究，后三日仅为后续时段评价，不能冒称全新独立测试。')
 p('题设成本：每手开20元、平0元，开平每次各0.5跳滑点；1跳=0.1元/桶×1,000桶=100元。往返手续费20元＋滑点100元，bid/ask价差另计。采用100ms延迟后的可用报价成交；半跳以现金扣费处理。这是本次指定场景，不当作历史交易所费率。')
 heading(doc,'2. 探索路径：从8秒识别到独立持仓')
 p('研究盘口失衡、微价格、动量、成交与持仓流、OFI、波动、VWAP及趋势等438项因果因子；尝试硬规则、LightGBM、XGBoost、ExtraTrees、CatBoost以及GRU／LSTM，再将模型分数与规则融合。旧成本下8秒盈利机会稀少，因此扩展为短预测筛开仓、之后1～2分钟持续观察与止盈止损。')
 p('成本改变后重新生成8／30／60／120秒可执行策略标签，并修正36项含旧成本的因子。新8秒单侧盈利标签仅约3.7%～3.9%，60秒约23.6%～25.1%；这是逐点假设交易的标签比例，存在重叠，不能解释为真实交易胜率。新成本下已有盈利的8秒策略，不能再笼统写“8秒都不盈利”。')
 heading(doc,'3. 历史盈利对照及其模型选择')
 p('保留“收益融合＋8秒方向确认＋价格退出”作历史对照。收益模块为旧成本训练的冻结分数；本轮A另建新成本模型，两者分别报告。方向树此前已试深度3～8、学习率0.010～0.040、500～1000轮，共252组，按17／18日预测评分选参。')
 table(doc,['模块','选择与作用','新成本标签／价格标签得分'],[
  ['收益CatBoost','438因子；原100轮、深度4，概率与损益头','8秒盈利AP 0.07147'],
  ['60秒GRU','逐快照438因子；投影32、隐层32','8秒盈利AP 0.07018'],
  ['收益规则融合','两类模型＋规则共54列；Ridge α=100','AP 0.08182；RMSE 4.0228跳'],
  ['8秒方向CatBoost','准确率选优：深度5／学习率0.03／700轮','准确率41.419%；LogLoss 1.07170'],
  ['方向备选','LogLoss选优：深度6／0.015／900轮','准确率41.571%；LogLoss 1.07053'],
 ],[3.0,7.2,7.7])
 p('对照开仓：收益融合选多空较高且为正的一侧，再要求该方向概率>0.5。退出：可执行净浮盈+200元止盈、−1,000元止损，最长60秒；单手单仓、价差≤3跳、冷却2秒、日亏2,000元停开。方向准确率、盈利AP与实际交易收益是不同指标。')
 doc.add_page_break()
 heading(doc,'4. A／C新成本开仓：先选方案，再看后三日')
 p('A预测多空8／30／60／120秒价格保护策略的净收益，另训练盈利概率头评分；C再叠加8秒方向概率>0.5。净收益门槛预设0／1跳。比较500轮深度3、700轮深度5、1000轮深度7及因子对照，后三日不调门槛；112种新开仓组合均未取得正收益，零交易也不算盈利。')
 rows=[['历史盈利对照','冻结融合＋700轮方向',int(old.trades),f'{old.net_cny:+,.0f}',f'{old.mtm_drawdown:,.0f}']]
 for branch in ['A','C']:
  r=choices[branch];v=selected[branch]
  label='去盘口组后271因子' if r['model']=='no_book_d5_n700' else '全438因子'
  rows.append([branch+'前期选定',f"{label}；深度5／0.03／700轮\n{r['horizon']}秒／门槛{r['threshold']}跳",int(v.trades),f'{v.net_cny:+,.0f}',f'{v.mtm_drawdown:,.0f}'])
 rows.append(['B持仓价值平仓','固定历史入场信号，完整重放',int(b.trades),f'{b.net_cny:+,.0f}',f'{b.mtm_drawdown:,.0f}'])
 table(doc,['方案','选定配置','笔数','净收益/元','最大盯市回撤/元'],rows,[2.65,7.25,1.2,2.8,4.0])
 for branch in ['A','C']:
  r=choices[branch];g=final_scores[(final_scores.model==r['model'])&final_scores.target.str.startswith(f"h{r['horizon']}_")]
  p(f"{branch}前两折合计{r['early_trades']}笔、净收益{r['early_net']:+,.0f}元；后三日该持仓目标的多空平均RMSE {g.rmse.mean():.3f}跳、盈利AP {g.AP.mean():.3f}（标签盈利率{g.positive_rate.mean():.1%}）。{'前期收益未为正，仅作诊断候选。' if not r['early_pass'] else '参数已在后续评价前固定。'}")
 heading(doc,'5. B专门学习平仓：继续持有是否值得')
 p('在历史可成交的假设开仓上生成76,593条持仓状态，以64项市场因子＋方向、持仓时长、净浮盈、峰值、回撤、剩余时间、开仓价差为输入，700轮树预测“再持有5／10／30秒，相比现在延迟平仓的增量收益”。开仓费已发生，两条选择相同的平仓费用相互抵消；价格止损和60秒上限始终保留。')
 p(f"18日比较8组退出设置，选中三种持有期限的预测增量都低于−1跳、已持仓至少2秒时退出。该日相对原退出增益为{hchoice['early_exit_effect']:+,.0f}元，未通过改善检验。后三日固定原5次开仓，净收益{b.paired_net:+,.0f}元，退出本身影响{b.exit_effect:+,.0f}元；完整策略{int(b.trades)}笔、{b.net_cny:+,.0f}元，重新入场影响{b.reentry_effect:+,.0f}元，实际模型退出{int(b.model_exits)}次。")
 bs=pd.read_csv(OUT/'checkpoints/holding_final_metrics.csv').set_index('horizon').loc['delta30']
 cb=holding[(holding.source=='C')&(holding.stress=='base')].iloc[0]
 p(f"30秒持仓增量RMSE {bs.rmse:.3f}跳，零增量基线{bs.zero_rmse:.3f}跳。C接入本实验统一的60秒保护后为{cb.net_cny:+,.0f}元，但持仓模型退出增益仍为{cb.exit_effect:+,.0f}元；少亏来自期限变化，不能归功于预测平仓。")
 heading(doc,'6. D因子精简与结论边界')
 full=aggregate.set_index('model').loc['full_d5_n700'];small=aggregate.set_index('model').loc['top64_d5_n700'];medium=aggregate.set_index('model').loc['top128_d5_n700']
 p(f"仅在训练期按重要性、去相关及因子类别选择128／64项，另测去盘口167项、去资金流140项。后三日八目标平均RMSE：438项{full.mean_rmse:.3f}、128项{medium.mean_rmse:.3f}、64项{small.mean_rmse:.3f}跳，均差于常数基线{full.mean_constant_rmse:.3f}跳。同为C／60秒／0跳门槛，全因子−2,340元，去盘口−1,720元；有少亏效果，仍未盈利。全部因子和模型评分见Excel。")
 p('A／C后续开仓均集中做多并亏损；B在原对照中未触发，不能算退出改善。原60秒盈利对照仍作研究候选，单项压力为500ms延迟+1,080元、每边1跳滑点+900元、开费40元+1,900元。原5笔全为做空、仅分布两日；多种盈利配置可能复制同一成交，不能称唯一或稳定盈利。下一步应优先检验跨日校准与未研究日期。')
 p(f"核验：8项行为测试；{audit['policy_label_checks']}个政策标签、{audit['continuation_target_checks']}个持仓收益差标量复算；{audit['selected_strategy_replays']}次选定策略独立重放。开20平0、每边半跳贯穿训练与回测。")
 add_footer(sec);doc.save(DELIVERY/f'{NAME}.docx')
 # Preserve every previous score sheet; add new evidence at the front.
 prior=WORKSPACE/'01_研究总览/面试研究报告_新成本/全部模型评分与新成本回测.xlsx'
 target=DELIVERY/'全部实验评分与ABCD回测.xlsx';shutil.copy2(prior,target);wb=load_workbook(target)
 score_b=pd.concat([pd.read_csv(p) for p in (OUT/'checkpoints').glob('holding_*_metrics.csv')],ignore_index=True)
 tables={
  'v30阅读说明':pd.DataFrame([
   ['成本','开20平0；开平各0.5跳；120元往返固定成本，bid/ask价差另计。'],
   ['训练范围','42个新收益/盈利概率树＋3个持仓价值树=45次拟合；全部500-1000轮。旧方向/GRU作为冻结对照，未重训。'],
   ['选择','17/18日选择A/C、18日选择B，22-24日后续评价；七日均反复研究，非独立未见。'],
   ['评分','RMSE单位跳，AP为盈利排序分数，不是收益或胜率；每行对应模型、方向、期限、日期折。'],
   ['B对照','A/C信号接入B时统一60秒价格保护，同各自固定60秒对照比较；不混用A/C原先不同持仓上限收益。'],
   ['历史工作表','保留v29及更早结果及原成本口径；不得与本轮合并累计收益。'],
  ],columns=['项目','说明']),
  'v30前期冻结选择':pd.DataFrame(choices.values()),'v30全部预测评分':scores,'v30模型汇总':aggregate,
  'v30前两折策略':early,'v30前期策略排名':pd.read_csv(OUT/'early_ranking.csv'),
  'v30后三日策略压力':results,'v30逐日收益':pd.read_csv(OUT/'daily_final.csv'),
  'v30平仓模型评分':score_b,'v30平仓前期选择':holding_early,'v30平仓后续压力':holding,
  'v30固定开仓平仓归因':pd.read_csv(OUT/'holding_pairs_final.csv'),
  'v30因子对照':dtable,'v30因子分类':pd.read_csv(OUT/'factor_groups.csv'),
  'v30最终训练重要性':pd.read_csv(OUT/'importance_final.csv'),
  'v30选取128因子':pd.DataFrame(dict(name=read(OUT/'checkpoints/features_final.json')['names'])),
  'v30训练参数':pd.DataFrame([dict(model=k,**v) for k,v in SPECS.items()]),
  'v30核验':pd.DataFrame([dict(item=k,value=str(v)) for k,v in audit.items()]),
 }
 for title,frame in reversed(list(tables.items())):
  ws=wb.create_sheet(title,0);ws.append(list(frame.columns))
  for values in frame.itertuples(index=False,name=None):
   ws.append([None if pd.isna(v) else str(int(v)) if isinstance(v,(int,np.integer)) and abs(v)>10**15 else v for v in values])
  ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
  for c in ws[1]:c.font=Font(bold=True,color='FFFFFF');c.fill=PatternFill('solid',fgColor='19574B')
  for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=min(65,max(13,max(len(str(c.value or '')) for c in list(col)[:80])+2))
 wb.save(target);check=load_workbook(target,read_only=True)
 for title,frame in tables.items():assert check[title].max_row==len(frame)+1
 dump(OUT/'workbook_check.json',dict(sheets=len(check.sheetnames),new_tables=len(tables),prior_hash=digest(prior)));check.close()
 summary=dict(new_model_fits=45,choices=choices,selected_final={k:dict(trades=int(v.trades),net=float(v.net_cny),dd=float(v.mtm_drawdown)) for k,v in selected.items()},
  B_baseline=dict(trades=int(b.trades),net=float(b.net_cny),exit_effect=float(b.exit_effect),reentry_effect=float(b.reentry_effect),model_exits=int(b.model_exits)),
  independent_unseen=False,production_policy='cash')
 dump(OUT/'summary.json',summary)
 text='\n'.join(p.text for p in doc.paragraphs if p.text)
 (DOC/'第三十版ABCD研究报告.md').write_text('# SC2608 ABCD研究报告\n\n'+text+'\n\n详细数据见评分附件与实验结果目录。\n',encoding='utf-8')
 print(summary,flush=True)

if __name__=='__main__':main()
