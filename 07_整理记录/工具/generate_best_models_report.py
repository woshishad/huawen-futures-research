from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "01_研究总览"
NAME = "最佳模型与策略组合研究报告_20260923"


def set_run_font(run, size=9.3, bold=False, color=None, name="Microsoft YaHei"):
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    run.bold = bold
    if color:
        run.font.color.rgb = RGBColor.from_string(color)


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=55, start=65, bottom=55, end=65):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for m, v in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{m}"))
        if node is None:
            node = OxmlElement(f"w:{m}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(v))
        node.set(qn("w:type"), "dxa")


def set_table_borders(table, color="D9E1E8", size="4"):
    tbl = table._tbl
    tbl_pr = tbl.tblPr
    borders = tbl_pr.first_child_found_in("w:tblBorders")
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = f"w:{edge}"
        node = borders.find(qn(tag))
        if node is None:
            node = OxmlElement(tag)
            borders.append(node)
        node.set(qn("w:val"), "single")
        node.set(qn("w:sz"), size)
        node.set(qn("w:space"), "0")
        node.set(qn("w:color"), color)


def set_cell_text(cell, text, size=8.2, bold=False, color="222222", align=None):
    cell.text = ""
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.0
    if align is not None:
        p.alignment = align
    r = p.add_run(str(text))
    set_run_font(r, size=size, bold=bold, color=color)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    set_cell_margins(cell)


def add_para(doc, text, size=9.2, bold=False, color="222222", before=0, after=3, first_line=0):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = 1.04
    p.paragraph_format.first_line_indent = Pt(first_line)
    r = p.add_run(text)
    set_run_font(r, size=size, bold=bold, color=color)
    return p


def add_heading(doc, text, size=11.8, color="19574B", before=4, after=2):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    set_run_font(r, size=size, bold=True, color=color)
    return p


def add_bullet(doc, text, size=8.9, after=1.2):
    p = doc.add_paragraph(style=None)
    p.paragraph_format.left_indent = Cm(0.32)
    p.paragraph_format.first_line_indent = Cm(-0.20)
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = 1.03
    r = p.add_run("• " + text)
    set_run_font(r, size=size)
    return p


def add_table(doc, headers, rows, widths, font_size=8.0, header_size=8.1):
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_borders(table)
    for i, (cell, h, width) in enumerate(zip(table.rows[0].cells, headers, widths)):
        cell.width = Cm(width)
        set_cell_shading(cell, "19574B")
        set_cell_text(cell, h, size=header_size, bold=True, color="FFFFFF", align=WD_ALIGN_PARAGRAPH.CENTER)
    for ridx, row in enumerate(rows):
        cells = table.add_row().cells
        for i, (cell, value, width) in enumerate(zip(cells, row, widths)):
            cell.width = Cm(width)
            if ridx % 2 == 1:
                set_cell_shading(cell, "F4F7F8")
            set_cell_text(cell, value, size=font_size, align=WD_ALIGN_PARAGRAPH.CENTER if i else WD_ALIGN_PARAGRAPH.LEFT)
    return table


def add_footer(section):
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    r = p.add_run("SC2608短周期预测与交易研究｜历史回放总结｜2026-09-23")
    set_run_font(r, size=7.5, color="7F8C8D")


def build():
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(1.25)
    sec.bottom_margin = Cm(1.15)
    sec.left_margin = Cm(1.45)
    sec.right_margin = Cm(1.45)
    sec.header_distance = Cm(0.5)
    sec.footer_distance = Cm(0.45)
    normal = doc.styles["Normal"]
    normal.font.name = "Microsoft YaHei"
    normal._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    normal.font.size = Pt(9.2)
    doc.core_properties.title = "最佳模型与策略组合研究报告"
    doc.core_properties.subject = "SC2608短周期预测与交易研究"
    doc.core_properties.author = "Codex"

    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(1)
    r = p.add_run("SC2608短周期预测与交易研究")
    set_run_font(r, size=16.5, bold=True, color="19574B")
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(5)
    r = p.add_run("最佳模型与策略组合总结｜截至 2026 年 9 月 23 日｜两页版")
    set_run_font(r, size=8.6, color="666666")

    # A compact conclusion box.
    box = doc.add_table(rows=1, cols=1)
    box.alignment = WD_TABLE_ALIGNMENT.CENTER
    box.autofit = False
    box.cell(0, 0).width = Cm(17.8)
    set_cell_shading(box.cell(0, 0), "EAF3F0")
    set_table_borders(box, color="A8C7BE", size="5")
    text = (
        "结论：可复现的正收益历史组合有两组。历史冠军为 d5_lr030_n700 + stack_rules + fixed60，"
        "22—24 日 5 手 +2,000 元；按当前可比的 23—24 日为 +1,140 元。当前规则冠军为 "
        "M1_routed + H3_vote3_cost250 + historical60，23—24 日 3 手 +740 元。"
        "两者都是已研究历史数据上的诊断回放，当前正式研究状态仍为 cash。"
    )
    set_cell_text(box.cell(0, 0), text, size=9.3, bold=True, color="19574B")

    add_heading(doc, "一、正收益组合与可比成绩")
    add_para(doc, "旧模型使用深度 5、学习率 0.03、700 棵树的 8 秒 CatBoost 方向模型，接历史收益融合；18 日选择的 confirm120 与 fixed60 实际成交相同。当前规则模型使用五日冻结的 10 秒方向模型，再加五个盘口/动量因子至少三票同向确认。", size=8.8, after=2)
    add_table(
        doc,
        ["组合", "评估区间/手数", "净收益", "单手", "最大回撤", "每边一跳", "500ms"],
        [
            ["历史冠军（全三日）", "22—24：2/0/3=5", "+2,000", "+400.00", "820", "+900", "+1,080"],
            ["历史冠军（当前可比）", "23—24：0/3=3", "+1,140", "+380.00", "620", "+1,040", "+1,220"],
            ["当前 v47 规则冠军", "23—24：1/2=3", "+740", "+246.67", "620", "−960", "+640"],
        ],
        [4.15, 3.15, 1.65, 1.65, 1.65, 1.8, 1.65],
        font_size=7.9,
    )
    add_para(doc, "统一执行口径：开仓 20 元、平仓 0 元、开平各 0.5 跳滑点，固定成本 120 元/手；真实 bid/ask 价差另计。每边一跳与 500ms 均为完整盘口重放，成交笔数和退出时刻可以变化。", size=8.25, color="555555", after=2)

    add_heading(doc, "二、模型能力与交易结果的关系")
    add_bullet(doc, "当前五日方向准确率 40.18%，类别基准 34.80%；方向排序略好于基准，但不等于扣除价差、手续费、滑点和延迟后仍有优势。")
    add_bullet(doc, "v49 选中的 Ridge 多空净收益回归 RMSE 约 726.71/755.38 元，R² 为 −0.158/−0.176；这解释了“预测正收益点较多、完整交易仍亏损”。")
    add_bullet(doc, "22—24 日均已参与多轮研究；+2,000 和 +740 是可复现历史基线，不能直接当作未见样本或实盘收益承诺。")

    doc.add_page_break()
    add_heading(doc, "三、从建模到策略的过程和结果")
    add_table(
        doc,
        ["阶段", "主要过程", "结果"],
        [
            ["v29 新成本", "复用方向模型、GRU、历史收益融合；5 个方向模型×退出/振幅，共 270 次回放。", "700 轮 + stack_rules + 60 秒：5 手 +2,000；即时反向 6 手 +1,580。"],
            ["v47 当前规则", "五日冻结 M1_routed；加入 1/5 秒动量、OFI、盘口不平衡五因子，至少三票同向。", "H3_vote3_cost250：23—24 日 3 手 +740；前五日内部为负，1 跳压力 −960。"],
            ["v48 融合", "四日训练（15—18），冻结回测 22—24；比较学习融合、旧信号确认和补充，共 44 次。", "旧模型 +2,000；当前 −6,140；学习融合 −7,000；确认 +280；补充 −4,260。"],
            ["v49 收益模型", "五日训练（15/16/17/18/22），23—24 冻结；树/GRU/Ridge 及 27 组止盈止损。", "重训收益模型 −960；当前规则对照 +740；旧历史模型两日 +1,140。"],
            ["v50—v51 退出", "测试预测反向立即/连续确认，再加入浮亏恶化或盈利回吐；只用当时已有信息。", "v50 最好 −100 或 −680；v51 为 −500 或 −960，均未通过准入。"],
        ],
        [2.25, 8.45, 7.1],
        font_size=7.7,
        header_size=8.0,
    )

    add_heading(doc, "四、研究判断与后续动作")
    add_para(doc, "这两组正收益组合应保留为历史基线：旧模型说明收益融合与固定退出在这一段行情上确实抓到了可执行盈利；当前规则说明盘口/动量确认在两日回放中仍能得到正收益，但压力敏感且训练期未通过准入。v48 已证明简单把旧模型和当前模型融合不能自动改善收益；v49—v51 也未证明重新学习收益或提前反向退出能够稳定兑现候选点。", size=8.8, after=2)
    add_para(doc, "下一步按本轮 v49 约定继续使用 15、16、17、18、22 日训练，23、24 日共用一个冻结模型，并增加未参与开发的新交易日。优先训练“继续持有相对立即平仓的增量价值”，再检验入场与退出；在有新的外部日期证据前，正式研究策略保持 cash。", size=8.8, after=2)

    add_heading(doc, "五、主要证据位置", size=10.4, before=3)
    add_para(doc, "v47：02_研究文档/v47/历史2000元与当前740元复现对照.md；v48：02_研究文档/v48/四日训练旧新模型融合回测报告.md；v49：02_研究文档/v49/收益模型改进_候选点形态与止盈止损报告.md；v51：02_研究文档/v51/连续反向与持仓状态退出报告.md。逐笔交易、压力回放和独立审计保存在对应 04_实验结果目录。", size=8.2, color="555555", after=0)
    add_footer(sec)
    path = OUT / f"{NAME}.docx"
    doc.save(path)
    print(path)


if __name__ == "__main__":
    build()
