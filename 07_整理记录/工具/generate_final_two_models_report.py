"""Build the final two-page synthesis from verified historical research artifacts."""
from pathlib import Path
import csv
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / '01_研究总览'
NAME = '双模型与策略研究结论_两页版_20260923'
INK = '203D55'
ACCENT = '176B78'
BODY_SIZE = 11
BODY_LINE = 16.2

PAGES = [
    [
        ('lead', '本研究围绕“短周期预测能否转化为扣除成本后的交易收益”，形成两套代表性方案：方向模型与收益融合组合，历史回测净收益2,000元；多模型任务分工与盘口确认组合，历史回测净收益740元。研究逐步从提升预测准确率，转向机会识别、收益兑现和执行约束的一体化优化。'),
        ('h', '一、数据处理与因子构建'),
        ('p', '先统一字段和时间口径，再建立可交易的数据集。使用2026年6月15—24日期间七个交易日的SC2608行情，共282,422行、65个字段，按接收时间确定信息可用顺序，区分夜盘、日盘和休市；检查价阶、深度、价格网格和缺失值。累计成交量/额先差分，持仓量保留状态及变化，全零字段与盘后结算字段剔出特征。进一步区分五档特征报价与一档撮合报价，基础复核保留282,244条有效特征报价；遇异常或超过5秒断流重建历史窗口，避免把不连续行情当成连续走势。'),
        ('p', '因子从基础价量、盘口不平衡出发，由61/176项扩至438/515项，逐步加入微价格、订单流不平衡（OFI）、短时动量、成交强度、持仓变化、VWAP偏离、波动与成本。扩展的目的是同时刻画“方向压力、市场状态和交易障碍”；随后通过训练期关联排序、冗余控制、消融及置换检查，并比较32/64项精简方案，检验增量信息。结果表明，堆叠因子未带来稳定收益提升，应保留互补信息并控制复杂度。'),
        ('h', '二、标签选择：方向、机会与可兑现收益分别建模'),
        ('p', '初期预测未来8秒或10秒末中价涨、平、跌（±1跳），但方向正确未必足以覆盖成本。因此加入“未来5/8/10秒区间内是否曾达到成本门槛”的机会标签，比较1.2/1.5/1.7倍成本；再按真实买卖报价、延迟和预设退出政策构造多空净收益标签，缩小“出现机会”与“实际兑现”的差距。幅度、实现波动率作为辅助回归目标。方向、区间机会和政策收益分别评价；未来标签缺失不提前删除回测决策，避免引入事后信息。'),
        ('h', '三、模型选择、训练和超参数调整'),
        ('p', '以线性/稀疏模型和随机森林为对照，比较CatBoost、XGBoost、LightGBM的非线性拟合能力，再用GRU、TCN、LSTM及不同历史窗口检验时序信息的增量。分类看准确率、类别基准、LogLoss和稀有机会排序，回归看RMSE/R²；模型筛选最终还须落到扣费交易。长历史、更深网络和更多轮数均未显示稳定增益，故采用时间前推验证下的受控调参，而非持续扩大模型。'),
        ('p', '2,000元组合：方向模型使用438项因子加历史8秒振幅/RV，共440维。先比较学习率、深度、正则与轮数，再精调252组：学习率0.010—0.040（步长0.005）、深度3—8、500—1,000轮（步长100）。用15—16日训练预测17日、15—17日训练预测18日，按两折平均准确率选中CatBoost深度5、学习率0.03、700轮，L2=30；最终训练15—18日。LogLoss选出的深度6/0.015/900轮另作对照，不按末三日收益改选。'),
        ('p', '740元组合：最终纳入15、16、17、18、22日，23/24日共用冻结模型。515项因子及过去5秒统计作为输入；为减轻相邻快照重复，每2秒取训练锚点、每日最多1,600个，保留180秒输入隔离并清除标签越界。训练域确定的“深度/学习率/轮数”为：CatBoost方向4/0.025/400，XGBoost机会3/0.05/180，LightGBM波动率4/0.035/280。用17/18/22日真实前推预测做概率与回归偏差校准，预处理、阈值及退出选择均限于前五天。'),
        ('note', '评分边界：旧8秒方向在22—24日准确率41.42%，类别基准36.28%；同为23—24日时为42.12%/37.66%。新10秒方向为40.18%/34.80%。标签期限与有效样本不同，不能直接据此排名。后两日早已参与历史研究，均非全新独立测试。'),
    ],
    [
        ('h', '四、模型融合：学习收益关系与按任务分工'),
        ('p', '方案一利用树模型刻画当前状态、GRU读取完整60秒历史，比较等权、规则硬过滤与学习型融合。融合输入由两模型预测等19项扩为54项，加入盘口、量价状态和与分数的交互，让模型学习“什么状态下哪个信号有效”。训练期标准化后，Ridge（α=100）学习多空净收益，逻辑回归（C=0.02）学习盈利概率，融合层由17/18日前推预测拟合。2,000元结果沿用历史成本下的收益权重，将其作为冻结入场分数，再按新成本重放，未完成收益模型的新成本重训。'),
        ('p', '方案二采用任务分工：CatBoost判断方向，XGBoost估计机会及收益/幅度，LightGBM估计波动，再用盘口规则确认入场。进一步尝试把新旧输出送入30维正则逻辑融合，或由新模型确认、补充旧信号；四日训练/后三日回测的历史对照中，学习融合亏7,000元，融合确认仅1手赚280元。由此发现，预测信息增加不保证组合收益增加，新增交易还会消耗仓位和日内风险预算。'),
        ('h', '五、策略逐步迭代与统一执行'),
        ('p', '① 旧策略先选多空收益分数较高且为正的一侧，再要求同向概率>0.5。700轮方向模型配8秒退出为+880元，延长至60秒、净止盈200元/净止损1,000元后为+2,000元；即时反向退出降至+1,580元。18日选中的120秒上限＋反向持续2秒确认也得+2,000元，但确认未触发，与60秒版基准成交相同，不能据此证明动态退出有效。'),
        ('p', '② 针对预测方向缺少盘口支持的问题，新策略要求非平坦方向概率≥0.5、同侧机会概率≥0.25，并由1秒动量、1秒OFI、一档不平衡、加权不平衡、5秒动量中至少3项严格同向确认；配200元止盈、1,000元止损与60秒上限，形成740元组合。③ 为改善持仓后的兑现，继续比较27组止盈/止损/期限，按退出重建收益标签，再试连续反向、盈利回吐、浮亏恶化及取消人工持仓期限。选定收益重训方案后两日亏960元，无人工期限的两档入场分别亏5,880/5,920元，说明短周期方向信号尚不足以直接承担持仓价值判断。'),
        ('p', '执行均为每张委托一手，多头ask开/bid平、空头bid开/ask平，基准延迟100ms。开20元、平0元、每边半跳滑点，固定扣费120元/手，价差已体现在报价收益中。旧版同时一手、平仓冷却2秒、每日最多30手；新版实际与待开合计最多十手、开单间隔20秒、每日最多15手；日浮亏达2,000元停止新开，触发线不保证最终损失封顶。'),
        ('h', '六、结果与最终研究判断'),
        ('table', None),
        ('note', '单位：元；日期均为2026年6月，回撤含逐行情浮动盈亏。一跳压力指每边滑点由0.5跳升至合计1跳，500ms单独改变延迟，均完整重放。旧组合列示60秒退出，逐日净收益+860/0/+1,140；新组合为+280/+460。旧组合仅训练四天，不能作为五日训练成绩。'),
        ('p', '预测与盈利需同时审视：新模型十秒机会多/空准确率94.29%/94.49%，均等于“全无机会”基准；五因子筛选点方向准确率41.49%、覆盖42.56%，不等于交易胜率。旧收益回归在23—24日多/空RMSE为4.07/3.94跳，R²为−3.69/−3.37；新波动率RMSE为2.25bps、R²=0.167，说明少量盈利成交尚不能证明收益预测可靠。'),
        ('conclusion', '最终结论：保留两套组合为研究基线。方向、机会、收益和退出需匹配，组合的价值应以完整交易路径检验；单纯提高准确率、增加因子或延长持仓均不足以保证盈利。旧组合本批样本及压力结果较好，新组合内部选参亏580元、后两日一跳压力亏960元；成交仅5手/3手，旧组合全为空单，且七日已反复研发，尚不满足稳定盈利准入，当前不启用正式交易。下一步增加新日期，按五日训练、两日冻结复验，重点学习“继续持有相对立即平仓”的增量价值。'),
        ('source', '资料依据：归档行情质量复核、训练调参记录、冻结预测、逐笔成交与压力重放。本文汇总既有证据，未新增训练或回测。'),
    ],
]


def font(run, size=BODY_SIZE, bold=False, color='222222', face='SimSun'):
    run.font.name = 'Calibri'
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = RGBColor.from_string(color)
    run._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'), face)


def shade(cell, fill):
    element = OxmlElement('w:shd')
    element.set(qn('w:fill'), fill)
    cell._tc.get_or_add_tcPr().append(element)


def table(doc, rows):
    headers = ['组合 / 统计区间', '逐日开仓', '净收益', '单手净收益', '浮动回撤', '每边一跳', '500ms']
    widths = [4.6, 2.1, 1.95, 2.25, 2.25, 2.4, 2.35]
    t = doc.add_table(rows=1, cols=7)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for col, width in zip(t.columns, widths):
        col.width = Cm(width)
    repeat = OxmlElement('w:tblHeader')
    t.rows[0]._tr.get_or_add_trPr().append(repeat)
    for ri, values in enumerate([headers] + rows):
        row = t.rows[0] if ri == 0 else t.add_row()
        no_split = OxmlElement('w:cantSplit')
        row._tr.get_or_add_trPr().append(no_split)
        for ci, (cell, value, width) in enumerate(zip(row.cells, values, widths)):
            cell.width = Cm(width)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            shade(cell, ACCENT if ri == 0 else ('EDF3F5' if ri % 2 else 'F7F9FA'))
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci == 0 else WD_ALIGN_PARAGRAPH.CENTER
            pf = p.paragraph_format
            pf.space_before = Pt(3)
            pf.space_after = Pt(3)
            pf.line_spacing = Pt(12.3)
            font(p.add_run(str(value)), 9.2, ri == 0, 'FFFFFF' if ri == 0 else INK, 'Microsoft YaHei')
    return t


def paragraph(doc, kind, text):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(0)
    pf.space_after = Pt(4)
    pf.line_spacing = Pt(BODY_LINE)
    pf.widow_control = True
    if kind == 'h':
        pf.space_before = Pt(5)
        pf.space_after = Pt(4)
        pf.keep_with_next = True
        font(p.add_run(text), 12, True, ACCENT, 'Microsoft YaHei')
    elif kind in ('note', 'source'):
        pf.line_spacing = Pt(13 if kind == 'note' else 11.5)
        font(p.add_run(text), 9.1 if kind == 'note' else 8.2, False, '526372')
    elif kind == 'lead':
        pf.line_spacing = Pt(16.2)
        font(p.add_run(text), 11, True, INK)
    elif kind == 'conclusion':
        font(p.add_run(text), BODY_SIZE, True, INK)
    else:
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        font(p.add_run(text))
    return p


def results():
    path = ROOT / '04_实验结果/v47_历史盈利复现对照/replay_summary.csv'
    with path.open(encoding='utf-8-sig') as f:
        records = {r['run']: r for r in csv.DictReader(f)}
    rows = []
    for key, label in [('old_fixed60_3days', '旧组合｜22—24日'), ('old_fixed60_2days', '旧组合｜23—24日'), ('new_2days', '新组合｜23—24日')]:
        r = records[key + '_base']
        fmt = lambda v: f'{float(v):+,.0f}'.replace('-', '−')
        rows.append([label, r['entries_by_day'], fmt(r['net_cny']), f"{float(r['net_per_lot']):+,.2f}", f"{float(r['mtm_drawdown']):,.0f}", fmt(records[key + '_slip1']['net_cny']), fmt(records[key + '_latency500']['net_cny'])])
    return rows


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.top_margin, sec.bottom_margin = Cm(1.35), Cm(1.35)
    sec.left_margin, sec.right_margin = Cm(1.55), Cm(1.55)
    sec.header_distance, sec.footer_distance = Cm(0.6), Cm(0.6)
    normal = doc.styles['Normal']
    normal.font.name = 'Calibri'
    normal.font.size = Pt(BODY_SIZE)
    normal._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'), 'SimSun')
    doc.core_properties.title = 'SC2608双模型与策略研究结论'
    doc.core_properties.subject = '数据处理、因子、标签、调参、融合与策略迭代'
    doc.core_properties.author = '研究项目组'
    doc.core_properties.keywords = 'SC2608,模型融合,2000元,740元,历史回放'

    foot = sec.footer.paragraphs[0]
    foot.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    font(foot.add_run('SC2608研究结论 · 2026-09-23    '), 8, color='637383', face='Microsoft YaHei')
    for label, code in [('', 'PAGE'), (' / ', 'NUMPAGES')]:
        font(foot.add_run(label), 8, color='637383')
        field = OxmlElement('w:fldSimple')
        field.set(qn('w:instr'), code)
        foot._p.append(field)

    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(3)
    font(p.add_run('SC2608 双模型与策略研究结论'), 17, True, INK, 'Microsoft YaHei')
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(7)
    font(p.add_run('从数据处理到模型融合与交易执行｜2,000元与740元两组历史组合'), 9.4, False, ACCENT, 'Microsoft YaHei')

    md = ['# SC2608 双模型与策略研究结论', '', '2026-09-23｜两页报告', '']
    rows = results()
    for page_no, blocks in enumerate(PAGES):
        if page_no:
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = Pt(1)
            p.add_run().add_break(WD_BREAK.PAGE)
        for kind, text in blocks:
            if kind == 'table':
                table(doc, rows)
                md.extend(['|组合 / 统计区间|逐日开仓|净收益|单手净收益|浮动回撤|每边一跳|500ms|', '|---|---:|---:|---:|---:|---:|---:|'])
                md.extend('|' + '|'.join(row) + '|' for row in rows)
                md.append('')
            else:
                paragraph(doc, kind, text)
                md.extend([('## ' if kind == 'h' else '') + text, ''])
    path = OUT / f'{NAME}.docx'
    doc.save(path)
    (OUT / f'{NAME}.md').write_text('\n'.join(md), encoding='utf-8')
    print(path)
    for i, blocks in enumerate(PAGES):
        print('Page', i + 1, 'text characters', sum(len(t or '') for _, t in blocks))


if __name__ == '__main__':
    build()
