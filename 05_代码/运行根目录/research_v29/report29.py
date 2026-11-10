"""Two-page report under the newly specified costs, with archived score provenance."""
from common29 import *
from report27 import font,paragraph,heading,table,add_footer
from docx import Document
from docx.shared import Cm,Pt
from docx.oxml.ns import qn
from openpyxl import load_workbook
from openpyxl.styles import Font,PatternFill
import shutil

NAME='期货短周期预测与交易研究_新成本面试报告'


def row(results,mid,policy='fixed60',variant='direction',stress='base'):
    return results[(results.model==mid)&(results.policy==policy)&(results.variant==variant)&(results.stress==stress)].iloc[0]


def report(results,scores,components,selection):
    mid='d5_lr030_n700';primary=row(results,mid);old=row(results,'base_n250')
    chosen=next(r for r in selection['candidates'] if r['model']==mid)
    selected=row(results,mid,chosen['policy'])
    doc=Document();sec=doc.sections[0]
    sec.page_width=Cm(21);sec.page_height=Cm(29.7)
    sec.top_margin=Cm(1.45);sec.bottom_margin=Cm(1.45);sec.left_margin=Cm(1.6);sec.right_margin=Cm(1.6)
    sec.header_distance=Cm(.6);sec.footer_distance=Cm(.65)
    normal=doc.styles['Normal'];normal.font.name='Microsoft YaHei';normal.font.size=Pt(10.5)
    normal._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'Microsoft YaHei')
    doc.core_properties.title='SC2608短周期预测与交易研究：新成本口径'
    paragraph(doc,'SC2608短周期预测与交易研究',17,True,'19574B',3)
    paragraph(doc,'面试研究报告 | 新成本口径：每次半跳滑点，开20元、平0元 | 2026年9月18日',9,False,'666666',7)
    paragraph(doc,f'核心结论：按新成本重新撮合后，深度5、学习率0.03、700轮的方向模型配收益融合及最长60秒退出，后三日{int(primary.trades)}笔净赚{primary.net_cny:,.0f}元。预测反向平仓未增加收益；结果仍是七个已研究交易日上的历史回测。',10.5,True)
    heading(doc,'1. 数据、因子与验证方法')
    paragraph(doc,'SC2608原油期货，282,422条五档快照、65字段，覆盖6月15、16、17、18、22、23、24日。检查重复时刻、异常报价、盘口有效性及累计量回退；休市与断流重置历史窗口。')
    paragraph(doc,'由基础盘口扩展至438项因果因子：价差、深度/失衡、微价格偏离、动量、成交与持仓流、OFI、历史波动、VWAP和趋势状态。前期差异、跨日一致性及去相关用于筛选画像条件；硬规则单独未盈利，再将相关线索与模型分数组成54列融合输入。方向树加过去8秒振幅/RV，共440列。')
    paragraph(doc,'严格按日推进：15～16日训练→17日验证；15～17日训练→18日验证；两折选参后用15～18日重训→评价22～24日。标签完成后再留10秒隔离，禁止随机切分。全部七日已反复用于研发，后三日不称全新独立测试。')
    heading(doc,'2. 成本调整及预测模型边界')
    paragraph(doc,'按本次题设：开仓20元/手、所有平仓0元/手；每次成交额外0.5跳滑点，开平合计1跳=100元/手，往返固定成本共120元，另承受真实买卖价差。采用100ms延迟后的下一可用报价，多ask开/bid平、空bid开/ask平。报价保留合法整跳，半跳滑点单列金额扣除。')
    paragraph(doc,'先前口径为开40、平240、开平各1跳，共480元；固定同一成交可少付360元，但净止盈止损也会改变退出时刻，故完整重放而非只扣费用差额。本轮沿用已训练模型：方向标签不含费用、评分不变；收益模型仍由旧成本标签训练，正分仅作冻结入场门槛，不能解释为新成本下校准后的预期净收益。')
    heading(doc,'3. 研究过的模型与保留组件')
    paragraph(doc,'比较过LightGBM、XGBoost、ExtraTrees、CatBoost及60～300秒GRU/LSTM。更长历史和更深网络未稳定改善经济表现；本轮保持预测不变，隔离检验成本与退出的影响。',9.7)
    comp=components.set_index('model')
    table(doc,['组件','输入与选择','新口径评价得分'],[
        ['收益CatBoost','当前438因子；100轮/深度4/学习率0.05',f"盈利AP {comp.loc['cat','event_ap']:.4f}；RMSE {comp.loc['cat','net_rmse']:.3f}跳"],
        ['完整60秒GRU','历史每条438因子；投影32/隐层32',f"盈利AP {comp.loc['gru','event_ap']:.4f}；RMSE {comp.loc['gru','net_rmse']:.3f}跳"],
        ['规则收益融合','两基模型分数及规则，共54列；Ridge α=100',f"盈利AP {comp.loc['stack_rules','event_ap']:.4f}；RMSE {comp.loc['stack_rules','net_rmse']:.3f}跳"],
        ['8秒方向CatBoost','440因子；深度5/学习率0.03/700轮',f"准确率{scores.loc[mid,'accuracy']:.2%}；LogLoss {scores.loc[mid,'logloss']:.4f}"],
        ['8秒振幅树（可选）','440因子；250轮/深度4/学习率0.04','MAE 1.0247跳（价格标签不变）'],
    ],[3.0,8.6,6.2])
    paragraph(doc,'收益AP/RMSE按68,113点的新成本8秒退出标签重新评价，模型未重训；方向按50,083个可测点评价。AP衡量稀有事件排序，不是胜率；不同任务不能混为总分排名。全部历轮分数、选择与成本标记见Excel附件。',8.5,False,'555555',0)
    doc.add_page_break()
    heading(doc,'4. 学习率、树深与轮数精调')
    paragraph(doc,'学习率0.010～0.040、步长0.005，树深3～8，轮数500/600/700/800/900/1000，共252组、504条前推评分。只按17/18日准确率或LogLoss选模型；新成本不改变价格方向标签，本轮直接复用精调结果。')
    names=[('原方向对照','base_n250','4 / 0.040 / 250'),('前日准确率选优',mid,'5 / 0.030 / 700'),
        ('前日LogLoss选优','d6_lr015_n900','6 / 0.015 / 900'),('此前500轮对照','depth6_n500','6 / 0.020 / 500')]
    table(doc,['方向模型','深度 / 学习率 / 轮数','准确率 / LogLoss','60秒策略净收益'],[
        [label,param,f"{scores.loc[m,'accuracy']:.2%} / {scores.loc[m,'logloss']:.4f}",f"{int(row(results,m).trades)}笔 / {row(results,m).net_cny:+,.0f}元"]
        for label,m,param in names],[3.25,5.0,5.1,4.45])
    paragraph(doc,'原250轮同3次开仓：只在旧成交上更换成本可得+1,640元；按新净止盈重新撮合后为+1,440元。700轮模型原5笔亏1,000元，新成本固定成交为+800元，重放为+2,000元，显示成本和退出时机共同影响收益。新口径已有多种正收益组合，不再声称只有一个盈利模型。',9.7)
    heading(doc,'5. 策略信号：短预测、独立持仓')
    paragraph(doc,'入场：冻结收益融合分别输出多空分数，选较高且>0的一侧；多头再要求P(未来8秒上涨)>0.5，空头要求P(下跌)>0.5。方向标签为8秒中间价变化达到±1跳。可选振幅门槛已改为当前价差+1跳滑点+0.2跳费用+1跳缓冲；不使用未来真实标签筛开仓。')
    paragraph(doc,'平仓：按可执行净浮盈达到+200元止盈、-1,000元止损，触发后再延迟撮合；否则最长60秒退出，另比较120秒。单手单仓、价差≤3跳、冷却2秒、日亏2,000元后停开。新成本下原方向对照8秒退出已有4笔+820元，因此不能沿用“8秒策略都不盈利”；其60秒策略为3笔+1,440元。',9.7)
    heading(doc,'6. 滚动预测也用于平仓的实测')
    paragraph(doc,'持空若新预测P(上涨)>0.5则平，持多则看P(下跌)>0.5；另测反向持续2秒、有利方向继续持有配120秒移动止盈。价格止损仍保留。固定原开仓和完整策略分别复演，避免把重新入场收益误算成退出改善。',9.7)
    reverse=row(results,mid,'reverse60');trail=row(results,mid,'trail120')
    paragraph(doc,f'700轮模型：原60秒{int(primary.trades)}笔+{primary.net_cny:,.0f}元，即时反向{int(reverse.trades)}笔+{reverse.net_cny:,.0f}元；固定原5次开仓只改平仓为+1,600元，退出本身少赚400元。移动止盈为{int(trail.trades)}笔{trail.net_cny:+,.0f}元。原250轮模型也从+1,440降至+1,420元，当前反向信号仍未带来增量。',9.7)
    heading(doc,'7. 保留候选与结论边界')
    stress=[row(results,mid,chosen['policy'],stress=x).net_cny for x in ['latency500','extra_half_tick','extra_fee20']]
    paragraph(doc,f"18日按预设规则选择的700轮退出候选为120秒＋反向持续2秒，当日净赚{chosen['early_net']:,.0f}元；后三日5笔净赚{selected.net_cny:,.0f}元、最大盯市回撤{selected.mtm_drawdown:,.0f}元。其反向确认未触发，基准交易与60秒退出相同，不能算退出模型成功。单项压力：500ms延迟{stress[0]:+,.0f}元、每边1跳滑点{stress[1]:+,.0f}元、开仓40元{stress[2]:+,.0f}元。",9.7)
    paragraph(doc,'收益集中于22/24日且全部做空，样本量不足以支持实盘稳定盈利。下一步在新成本下重建训练标签和成本相关因子，训练“继续持有相对立即平仓的增量净收益”，再用未研究交易日验证；开仓费用已发生，不在持仓决策中重复扣除。',9.7)
    add_footer(sec);doc.save(DELIVERY/f'{NAME}.docx')


def spreadsheet(results,components):
    old=WORKSPACE/'01_研究总览/面试研究报告/全部实验模型评分与选择.xlsx'
    target=DELIVERY/'全部模型评分与新成本回测.xlsx';shutil.copy2(old,target)
    wb=load_workbook(target)
    tables={
        '新成本阅读说明':pd.DataFrame([
            ['当前成本','本次题设每手开20元、平0元；每次0.5跳滑点，往返滑点100元；bid/ask价差另计。'],
            ['本轮范围','复用已有预测，完整重放54方案及压力，共270次；不宣称已按新成本重训收益模型。'],
            ['新评分','收益AP与RMSE已按新成本8秒政策标签重新计算；方向/振幅价格标签不变。'],
            ['旧表说明','原65张历史工作表保留原成本和原模型选择，仅研究轨迹；旧策略收益不得混作新成本结果。'],
            ['结果解释','不再只有一个盈利组合；按前日规则保留候选，不按后三日利润倒选参数。'],
            ['半跳记账','原生整跳bid/ask为报价成交，开平分别扣50元滑点；effective价格仅成本等效表达。'],
        ],columns=['项目','说明']),
        '新成本策略与压力':results,
        '新成本前日验证':pd.read_csv(OUT/'strategy_results_2026-06-18.csv'),
        '新成本原模型评分':components,
        '新成本退出选择':pd.DataFrame(read(OUT/'frozen_selection.json')['candidates']),
        '旧新成本分解':pd.read_csv(OUT/'旧新成本分解.csv'),
        '新成本固定开仓配对':pd.read_csv(OUT/'paired/summary.csv'),
        '新成本逐日结果':pd.read_csv(OUT/'daily_results_final.csv'),
        '700轮候选逐笔':pd.read_csv(OUT/'trades/stack_rules_d5_lr030_n700_direction_confirm120_final_base.csv',dtype={'prediction_ns':'string','confirmation_start_ns':'string'}),
    }
    for title,frame in reversed(list(tables.items())):
        ws=wb.create_sheet(title,0);ws.append(list(frame.columns))
        for values in frame.itertuples(index=False,name=None):
            ws.append([None if pd.isna(x) else str(int(x)) if isinstance(x,(int,np.integer)) and abs(x)>10**15 else x for x in values])
        ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
        for cell in ws[1]:cell.font=Font(bold=True,color='FFFFFF');cell.fill=PatternFill('solid',fgColor='19574B')
        for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=min(65,max(15,max(len(str(c.value or '')) for c in list(col)[:70])+2))
    wb.save(target)
    check=load_workbook(target,read_only=True,data_only=True)
    for name,frame in tables.items():assert check[name].max_row==len(frame)+1
    dump(OUT/'评分附件核验.json',dict(file=str(target.relative_to(WORKSPACE)),sheets=len(check.sheetnames),new_tables=len(tables),
        old_workbook=str(old.relative_to(WORKSPACE)),old_workbook_hash=digest(old),newly_trained_models=0))
    check.close()


def main():
    freeze();results=pd.read_csv(OUT/'strategy_results_final.csv')
    scores=pd.read_csv(V27/'direction_scores_final.csv').query("scope=='final'").set_index('model')
    components=pd.read_csv(OUT/'新成本标签下原模型评分.csv');selection=read(OUT/'frozen_selection.json')
    report(results,scores,components,selection);spreadsheet(results,components)
    lines=['# v29 半跳滑点、开20平0成本重放','',
        '本次按用户更改的题设成本运行：开仓20元/手、平仓0元/手，开平各0.5跳（50元）滑点；往返费用20元、滑点100元，真实bid/ask价差另计。不是对历史交易所费率的重新认定。','',
        '## 范围和方法','',
        '复用v27的5种方向模型、v16 CatBoost/GRU、v18规则融合预测。方向学习率/深度/轮数仍按17/18日选择；新成本不改变方向标签。收益模型和成本相关输入仍是旧成本训练产物，本轮将它们保留为冻结入场分数，不平移为新成本预测，不宣称已完成新成本模型重训。',
        '54种策略设置：5种方向模型×7种退出、5种方向模型×2种振幅过滤，以及Cat/GRU/原规则融合各8/60/120秒；18日54次基准、后三日216次基准及压力，共270次。提前在18日选择退出，再评价后三日。',
        '退出计算、盯市回撤、风控、再入场均按新成本重新执行。半跳滑点作为现金扣费，原生成交报价保持整跳；等效成交价允许半跳仅用于成本解释。净收益=报价毛损益−开费−平费−开滑点−平滑点。','',
        '## 后三日方向策略','',
        '|模型|退出|交易笔数|预测触发平仓|净收益元|最大盯市回撤元|','|---|---|---:|---:|---:|---:|']
    for r in results.query("stress=='base' and variant=='direction'").itertuples(index=False):
        lines.append(f'|{r.model}|{r.policy}|{r.trades}|{r.model_exits}|{r.net_cny:+,.0f}|{r.mtm_drawdown:,.0f}|')
    lines+=['','## 主要结论','',
        '原250轮60秒策略为3笔+1,440元；700轮方向准确率选优模型为5笔+2,000元，LogLoss选优900轮仍为3笔+1,440元。参数选择未重做，方向得分不变；收益差异来自成本改变后提前止盈、减少止损和重入路径变化。',
        '原250轮的8秒退出已为4笔+820元、700轮为6笔+880元，所以旧成本下“8秒退出普遍亏损”的结论不能原封不动写入新版报告。新8秒政策标签在68,113候选点的两侧样本中盈利率约4.39%，这是逐点政策标签，非组合交易胜率，也不同于事后最佳净空间。',
        '即时反向平仓仍未优于价格退出：700轮完整策略从5笔+2,000变为6笔+1,580元；固定原5次开仓只改平仓为+1,600元，退出影响−400元，再入场影响−20元。原250轮对应+1,440→+1,420，固定原3次开仓则+1,040元。',
        '18日给700轮模型选中的退出是confirm120（120秒上限＋反向持续2秒），当日+440元；后三日5笔+2,000元且未发生预测反向确认，和fixed60交易相同。确认未触发不能证明退出预测有效。其后三日单项压力为500ms延迟+1,080元、每边1跳滑点+1,700元、开40平0为+1,900元；这些不是同时施加全部压力。',
        '不再声称只有唯一盈利模型。多种模型、持仓上限和振幅过滤复制同一成交，不能累加为独立盈利。5笔仍集中在22/24日且全部做空；全部7日已用于多轮研究，因此只保留历史候选，正式研究策略仍cash。','',
        '## 评分与训练口径','',
        '新成本8秒退出标签重新生成后，原CatBoost/GRU/规则融合的AP和RMSE重新计算，详见评分表；方向/振幅是价格标签，旧评分仍适用。旧65张Excel历史工作表保留原口径，新表置前并显式区分。本轮新增训练模型数为0。',
        '未来若要求模型也对新成本优化，需要重建所有成本相关因子、盈利标签和幅度标签，再按时间前推重训及校准。旧预测加3.6跳不是严格转换，因为成本会改变止盈止损时刻、成交以及盈利事件。','',
        '## 实现核验','',
        '独立审计在首次实现中发现小数跳数相减导致恰好回撤2跳漏触发；已改为金额比较，补回归测试，并重算全部结果与18日退出选择。初版保存在initial_attempt，修正记录在implementation_correction.json。',
        '[两页Word](../../01_研究总览/面试研究报告_新成本/'+NAME+'.docx) · [结果入口](../../04_实验结果/v29_半跳滑点开20平0/README.md)']
    (DOC/'第二十九版新成本回测与预测平仓报告.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    dump(OUT/'summary.json',dict(costs=asdict(COST),newly_trained_models=0,base_n250_net=1440,accuracy_winner_net=2000,
        immediate_reverse_winner_net=1580,independent_unseen=False,production_policy='cash'))
    print(read(OUT/'summary.json'),flush=True)


if __name__=='__main__':main()
