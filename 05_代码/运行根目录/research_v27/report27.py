"""Create the complete score archive and a compact, editable two-page report."""
from common27 import *
from docx import Document
from docx.shared import Cm,Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TITLE='SC2608短周期预测与交易研究'
NAME='期货短周期预测与交易研究_面试报告'


def font(run,size=10.5,bold=False,color='222222'):
    run.font.name='Microsoft YaHei';run.font.size=Pt(size);run.bold=bold
    run.font.color.rgb=RGBColor.from_string(color)
    run._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'Microsoft YaHei')


def paragraph(doc,text,size=10.5,bold=False,color='222222',after=4):
    p=doc.add_paragraph();p.paragraph_format.space_after=Pt(after)
    p.paragraph_format.line_spacing=Pt(15)
    font(p.add_run(text),size,bold,color)
    return p


def heading(doc,text):
    p=paragraph(doc,text,11.5,True,'19574B',5)
    p.paragraph_format.space_before=Pt(7)
    p.paragraph_format.keep_with_next=True


def table(doc,headers,rows,widths):
    t=doc.add_table(rows=1,cols=len(headers));t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
    for col,width in zip(t.columns,widths):col.width=Cm(width)
    for cell,text,width in zip(t.rows[0].cells,headers,widths):
        cell.width=Cm(width);cell.text=text
    for values in rows:
        cells=t.add_row().cells
        for cell,text,width in zip(cells,values,widths):
            cell.text=str(text);cell.width=Cm(width)
    for i,row in enumerate(t.rows):
        props=row._tr.get_or_add_trPr();props.append(OxmlElement('w:cantSplit'))
        if i==0:props.append(OxmlElement('w:tblHeader'))
        for cell in row.cells:
            cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            pr=cell._tc.get_or_add_tcPr()
            margins=OxmlElement('w:tcMar')
            for side,n in [('top',50),('bottom',50),('left',75),('right',75)]:
                elem=OxmlElement(f'w:{side}');elem.set(qn('w:w'),str(n));elem.set(qn('w:type'),'dxa');margins.append(elem)
            pr.append(margins)
            shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'E3EEE9' if i==0 else ('F5F7F6' if i%2 else 'FFFFFF'));pr.append(shade)
            for p in cell.paragraphs:
                p.paragraph_format.space_after=Pt(1);p.paragraph_format.space_before=Pt(1)
                p.paragraph_format.line_spacing=Pt(13)
                for r in p.runs:font(r,9.2,i==0)
    return t


def add_footer(section):
    p=section.footer.paragraphs[0];p.alignment=WD_ALIGN_PARAGRAPH.RIGHT
    font(p.add_run('研究结果截至2026-09-18  |  '),8,False,'666666')
    field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');p._p.append(field)
    font(p.add_run(' / 2'),8,False,'666666')


def build_doc(selection,scores,strategies,components):
    primary=selection['roles']['accuracy'];secondary=selection['roles']['logloss']
    final=scores[scores.scope.eq('final')].set_index('model')
    a=final.loc[primary['id']];b=final.loc[secondary['id']];base=final.loc['base_n250']
    s=strategies[strategies.stress.eq('base')]
    main=s[s.model.eq(primary['id'])&s.variant.eq('direction')].iloc[0]
    alt=s[s.model.eq(secondary['id'])&s.variant.eq('direction')].iloc[0]
    params=CONFIGS[primary['config']];sp=CONFIGS[secondary['config']]
    doc=Document();sec=doc.sections[0]
    sec.page_width=Cm(21);sec.page_height=Cm(29.7)
    sec.top_margin=Cm(1.45);sec.bottom_margin=Cm(1.45);sec.left_margin=Cm(1.6);sec.right_margin=Cm(1.6)
    sec.header_distance=Cm(.6);sec.footer_distance=Cm(.65)
    normal=doc.styles['Normal'];normal.font.name='Microsoft YaHei';normal.font.size=Pt(10.5)
    normal._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'Microsoft YaHei')
    doc.core_properties.title=TITLE;doc.core_properties.subject='方向预测、成本约束与独立持仓管理';doc.core_properties.author=''
    paragraph(doc,TITLE,17,True,'19574B',3)
    paragraph(doc,'面试研究报告  |  七个交易日五档快照  |  2026年9月18日',9,False,'666666',7)
    paragraph(doc,'核心结论：重点保留“收益融合＋方向确认＋60秒退出”这一历史盈利对照，后三日3笔合计净赚560元。精调和预测平仓未带来新增收益；目前未证实稳定盈利。',10.5,True)
    heading(doc,'1. 数据、时间划分与交易成本')
    paragraph(doc,'SC2608共282,422条五档行情快照、65字段，覆盖6月15、16、17、18、22、23、24日。检查时间重复、异常报价、盘口有效性和累计量回退；断流及休市重置历史窗口，防止跨时段拼接。')
    paragraph(doc,'按日滚动：15～16日训练→17日验证，15～17日训练→18日验证；前两折选参后用15～18日重训，评价22～24日。禁止随机切分，标签须在验证起点前结束，并留10秒隔离；已有七日均多次用于研发，后三日不是全新独立样本。')
    paragraph(doc,'1跳=0.1元/桶×1,000桶=100元/手。按数据期历史费率，开仓40元、平今240元，往返280元=2.8跳；6月25日降费不倒用。回测另设开平各1跳滑点、100ms延迟，使用下一条可用bid/ask成交。账户加收、真实滑点与延迟尚待实盘核实。')
    heading(doc,'2. 从短期盈利识别到长持仓管理')
    paragraph(doc,'先构造438项因果因子：价差、盘口深度/失衡、微价格偏离、动量、成交增量、持仓流、OFI、历史波动、VWAP偏离和趋势成本比。画像研究约24万个候选时点，8秒内事后曾有净盈利报价的仅约0.98%；这是理想路径机会，并非可兑现交易收益。')
    paragraph(doc,'先以前期差异、跨日一致性及去相关选择16个画像条件，单独硬规则未盈利；后将动量、VWAP、盘口流等线索与模型分数组成54列融合输入。比较LightGBM、XGBoost、ExtraTrees、CatBoost及60～300秒GRU/LSTM，复杂模型未带来稳定净收益。约96%的60秒逐点盈利候选在前8秒无正净空间，因此另研究1～2分钟持仓；该比例是事后诊断，不是胜率。')
    heading(doc,'3. 盈利研究组合的模型构成与得分')
    rows=[
      ['收益CatBoost','当前438因子；成交及多空盈利概率','100轮，深度4，学习率0.05','盈利AP 0.01212'],
      ['60秒GRU','每条快照438因子；多空盈利概率','投影32、隐层32；历史内层早停','盈利AP 0.01571'],
      ['规则融合','上述分数+规则，共54列；多空净收益','Ridge α=100；辅助概率头为逻辑回归','RMSE 2.2098跳\n盈利AP 0.01550'],
      ['8秒方向树','当前440因子；涨/平/跌三分类','原CatBoost 250轮、深度4、学习率0.04','准确率41.44%\nLogLoss 1.0703'],
      ['8秒振幅树（可选）','当前440因子；未来8秒峰谷差','CatBoost 250轮、深度4、学习率0.04','MAE 1.0247跳\n大振幅精确率7.32%'],
    ]
    table(doc,['模块','输入与预测任务','选择/关键参数','后三日得分'],rows,[2.55,5.4,5.2,4.65])
    paragraph(doc,'注：440=438因子+过去8秒振幅/RV。AP衡量稀有盈利事件排序，不是准确率或胜率；收益模块评估68,113点，方向/振幅评估50,083个可测点。辅助机会头仅作诊断，不直接开仓。',8.5,False,'555555',0)
    doc.add_page_break()
    heading(doc,'4. 本轮精调：学习率、树深与500～1000轮')
    paragraph(doc,'学习率0.010～0.040、步长0.005，树深3～8，轮数500/600/700/800/900/1000，共252组；前两折得到504条评分。主方案按两日平均准确率选择，另保留LogLoss最优方案，后三日不参与参数选择。收益融合、振幅模型和交易规则保持不变。')
    table(doc,['方向模型','树深 / 学习率 / 轮数','准确率 / LogLoss','原方向过滤策略'],[
        ['原盈利对照','4 / 0.040 / 250',f'{base.accuracy:.2%} / {base.logloss:.4f}','3笔 / +560元'],
        ['本轮准确率选优',f"{params['depth']} / {params['learning_rate']:.3f} / {primary['rounds']}",f'{a.accuracy:.2%} / {a.logloss:.4f}',f'{int(main.trades)}笔 / {main.net_cny:+,.0f}元'],
        ['本轮LogLoss选优',f"{sp['depth']} / {sp['learning_rate']:.3f} / {secondary['rounds']}",f'{b.accuracy:.2%} / {b.logloss:.4f}',f'{int(alt.trades)}笔 / {alt.net_cny:+,.0f}元'],
        ['此前仅增加轮数','4 / 0.040 / 3000','40.03% / 1.0914','6笔 / -1,480元'],
    ],[3.0,5.25,5.0,4.55])
    paragraph(doc,f'主方案较原模型准确率变化{100*(a.accuracy-base.accuracy):+.3f}个百分点。高轮数并非必然更好；方向得分、概率可靠性和净交易收益需要分别检查。历史盈利对照用于机制复核，不是看到后三日结果后重新选出的上线模型。',9.7)
    heading(doc,'5. 可复现的策略信号与退出规则')
    paragraph(doc,'入场：融合模型分别给出多空净收益预测，选择较高且>0的一侧；做多再要求P(8秒上涨)>0.5，做空要求P(8秒下跌)>0.5。不满足则空仓。方向标签为8秒中间价变化达到±1跳；收益标签来自含费用的8秒执行政策。开仓读取预测值，不读取未来真实标签。')
    paragraph(doc,'退出：按新到盘口计算可执行净浮盈，达到+2跳（200元）止盈，达到-10跳（-1,000元）止损，否则决策后60秒退出；120秒为对照上限，不要求8秒内平仓。多头ask开/bid平，空头bid开/ask平，触发后再按延迟撮合。单手单仓、价差≤3跳、平仓冷却2秒，日亏2,000元后停止新开。')
    paragraph(doc,'同一收益信号配60秒退出：原9笔-4,720元，方向确认后3笔+560元；另加过去/预测振幅为2笔+440/+340元，收益来自重叠行情，不能累加。3笔均做空，净收益依次+220、+220、+120元，持仓5.51、30.51、34.47秒；最后一笔若按8秒退出则亏680元。',9.8)
    heading(doc,'6. 预测也用于平仓：本轮新增验证')
    paragraph(doc,'每次收到新预测，空单若P(上涨)>0.5、多单若P(下跌)>0.5则提前平仓；另测反向持续2秒确认，以及有利方向下继续持有、最长120秒、净浮盈达2跳后回撤2跳退出。止损继续保留，不因模型看好而无限持仓。3种方向模型×6种退出，连同成本压力共90次复演。',9.8)
    paragraph(doc,'原模型结果：即时反向平仓为4笔+180元，低于原3笔+560元；固定原3次开仓，只改平仓后为-40元，平仓本身少赚600元，新增开仓补回220元。2秒确认未触发新退出；120秒移动止盈为3笔+260元。短期反转可能只是噪声，现有方向概率尚不足以判断继续持仓价值。',9.8)
    heading(doc,'7. 研究边界与下一步')
    paragraph(doc,'原3笔毛利1,400元、手续费840元，最大盯市回撤1,180元；相同成交时刻开平各再加1跳即变为-40元，延迟提高至500ms重新撮合为-140元。18日提前验证仍亏损，故保留为空仓结论，历史盈利对照不等于可上线策略。下一步用未研究交易日，专门学习“继续持有相对立即平仓的增量净收益”，再验证退出；开仓费已发生，不应重复扣除。',9.8)
    paragraph(doc,'附件：全部实验模型评分与精调排名、模型组件参数、逐笔成交和独立核验。费率依据上期能源历史通知及上期所调费附件；账户加收仍未确认。收益为每手绝对金额，未假设本金。',8.3,False,'666666',0)
    add_footer(sec)
    path=DELIVERY/f'{NAME}.docx';doc.save(path)
    return path


def main():
    selection=read(OUT/'model_selection.json')
    scores=pd.read_csv(OUT/'direction_scores_final.csv');strategies=pd.read_csv(OUT/'strategy_results_final.csv')
    fusion=pd.read_csv(WORKSPACE/'04_实验结果/v18_规则模型融合/预测指标_final.csv')
    fusion=fusion[fusion.policy.eq('take2')&fusion.model.isin(['cat','gru','stack_rules'])]
    csv(OUT/'retained_component_scores.csv',fusion)
    selection_rows=[]
    for role,r in selection['roles'].items():
        q=scores[scores.model.eq(r['id'])&scores.scope.eq('final')].iloc[0]
        s=strategies[strategies.model.eq(r['id'])&strategies.variant.eq('direction')&strategies.stress.eq('base')].iloc[0]
        selection_rows.append(dict(role=role,model=r['id'],**CONFIGS[r['config']],rounds=r['rounds'],
            accuracy=q.accuracy,logloss=q.logloss,trades=int(s.trades),net_cny=float(s.net_cny)))
    csv(OUT/'selected_models.csv',pd.DataFrame(selection_rows))
    ranking=pd.read_csv(OUT/'parameter_ranking.csv')
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    for (key,title,ax) in [('mean_accuracy','Early forward accuracy (%)',axes[0]),('mean_logloss','Early forward LogLoss',axes[1])]:
        rows=[]
        for c,g in ranking.groupby('config'):
            value=g[key].max() if key=='mean_accuracy' else g[key].min()
            rows.append(dict(**CONFIGS[c],value=value*(100 if key=='mean_accuracy' else 1)))
        pivot=pd.DataFrame(rows).pivot(index='depth',columns='learning_rate',values='value').sort_index()
        im=ax.imshow(pivot.to_numpy(),aspect='auto',cmap='YlGnBu' if key=='mean_accuracy' else 'YlGnBu_r')
        ax.set_xticks(range(len(RATES)),[f'{v:.3f}' for v in RATES],rotation=30)
        ax.set_yticks(range(len(DEPTHS)),DEPTHS);ax.set(xlabel='Learning rate',ylabel='Depth',title=title)
        fig.colorbar(im,ax=ax,shrink=.8)
    fig.savefig(OUT/'fine_search.png',dpi=160);plt.close(fig)
    lines=['# v27 CatBoost精调结果','',
        '学习率0.010至0.040、步长0.005，树深3至8，轮数500至1000、步长100，共252组。',
        '前推划分：15/16→17、15/16/17→18；两折选参后15至18→22/23/24。七日已反复研究，非独立未见测试。','',
        '|角色|模型|准确率|LogLoss|方向过滤交易|净损益元|','|---|---|---:|---:|---:|---:|']
    for r in selection_rows:lines.append(f"|{r['role']}|{r['model']}|{r['accuracy']:.2%}|{r['logloss']:.5f}|{r['trades']}|{r['net_cny']:+,.0f}|")
    lines+=['','原250轮基线41.44%、3笔+560元；上轮深度6/学习率0.02/500轮41.58%，1000轮41.51%，同样3笔+560元。',
        '方向模型仍为当前440个因果因子，收益融合继续含完整60秒GRU；本轮没有改变特征、振幅模型、净收益信号、0.5门槛或60秒退出。',
        '全部参数评分、逐日/多空方向得分、策略基准及三种成本压力、逐笔预测、训练模型与曲线均存放在本轮结果目录。',
        '主方案以前日准确率选出，LogLoss方案以前日概率损失选出；不得看到最终收益后改称事前选中另一个模型。','',
        '[两页面试Word](../../01_研究总览/面试研究报告/'+NAME+'.docx) · [结果入口](../../04_实验结果/v27_CatBoost精调与面试报告/README.md)']
    (DOC/'第二十七版CatBoost精调实验说明.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    path=build_doc(selection,scores,strategies,fusion)
    dump(OUT/'summary.json',dict(selected_models=selection_rows,document=str(path.relative_to(WORKSPACE)),independent_unseen=False))
    print(read(OUT/'summary.json'),flush=True)


if __name__=='__main__':main()
