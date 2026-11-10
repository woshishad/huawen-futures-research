"""Generate the two-page process-focused research report."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from generate_best_models_report import (  # noqa: E402
    Document, Cm, Pt, RGBColor, WD_ALIGN_PARAGRAPH, WD_TABLE_ALIGNMENT,
    WD_CELL_VERTICAL_ALIGNMENT, qn, set_run_font, set_cell_shading,
    set_table_borders, set_cell_text, set_cell_margins, add_para,
    add_heading, add_bullet, add_table, add_footer,
)

ROOT = HERE.parents[1]
OUT = ROOT / "01_研究总览"
NAME = "模型与策略全过程研究报告_20260923"


def build():
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21); sec.page_height = Cm(29.7)
    sec.top_margin = Cm(1.1); sec.bottom_margin = Cm(1.0)
    sec.left_margin = Cm(1.25); sec.right_margin = Cm(1.25)
    sec.header_distance = Cm(0.45); sec.footer_distance = Cm(0.4)
    normal = doc.styles["Normal"]
    normal.font.name = "Microsoft YaHei"
    normal._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    normal.font.size = Pt(8.5)
    doc.core_properties.title = "模型与策略全过程研究报告"
    doc.core_properties.subject = "SC2608短周期预测与交易研究"

    p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(1)
    r = p.add_run("SC2608短周期预测与交易研究")
    set_run_font(r, 15.5, True, "19574B")
    p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(3)
    r = p.add_run("模型、标签、因子与交易策略全过程总结｜2026-09-23｜两页版")
    set_run_font(r, 8.0, False, "666666")

    add_heading(doc, "一、研究问题、数据和时间边界", size=10.8, before=1)
    add_para(doc, "目标不是只判断价格涨跌，而是判断在真实 bid/ask、手续费、滑点和延迟下，哪一侧有可执行机会，并把信号变成逐笔可回放的交易。数据为 SC2608 五档行情及成交/持仓信息；所有特征只使用当前和过去快照。历史实验先经历 61、176、304、400、438 因子版本，当前经济模型使用 515 项因果因子。", size=8.15, after=1.5)
    add_table(doc, ["阶段", "训练/选择", "冻结评价", "这一阶段解决的问题"], [
        ["早期 v01—v18", "按日滚动；比较树、GRU、规则融合", "22—24 日历史回放", "先确认数据、执行、方向与收益建模能完整复现"],
        ["v26—v29", "17/18 日前推选 CatBoost 深度、学习率、轮数和退出", "22—24 日新成本完整撮合", "找到 d5_lr030_n700 + stack_rules 的 +2,000 元历史组合"],
        ["v45—v47", "15/16/17/18/22 五日模型；前五日选规则", "23/24 共用同一冻结模型", "形成 M1_routed 与 vote3 规则，得到 +740 元对照"],
        ["v48—v51", "训练期选融合、收益头、退出和状态条件", "冻结后两日及压力重放", "验证融合、收益预测和退出改进没有稳定超过旧组合"],
    ], [2.1, 4.3, 4.0, 7.3], font_size=7.15, header_size=7.5)
    add_para(doc, "本轮最终约定是 2026-06-15、16、17、18、22 训练，23、24 使用同一个冻结模型；23、24 的结果不能反向选参数。七日均已参与历史研究，因此这里报告的是可复核历史开发结果。", size=8.0, color="555555", after=1.5)

    add_heading(doc, "二、标签怎样选择：把预测目标和交易目标分开", size=10.8, before=2)
    add_table(doc, ["标签", "如何构造", "用途与限制"], [
        ["方向标签", "未来 8 秒/10 秒末中价相对当前至少上涨 1 跳、下跌 1 跳，否则平盘。", "用于判断方向；不是“区间内曾经盈利”，也不是交易最终收益。"],
        ["机会标签", "未来 5/8/10 秒内，多空分别能否达到 1.2/1.5/1.7 倍全部成本门槛。", "二分类稀有事件；全预测无机会也有约 94% 准确率，必须看 AP、召回和交易结果。"],
        ["政策净收益标签", "按真实开平报价、100ms 延迟、手续费和半跳滑点，模拟 TP/SL/持仓上限后的多空净元数。", "与实际退出规则一致；多空分开建模，避免把方向分数误当收益。"],
        ["幅度/RV标签", "预测未来收益、最大上/下行空间和实现波动率，使用 RMSE/R²。", "用于风险和门槛辅助，不能用回归分数直接宣称盈利。"],
    ], [2.25, 9.3, 6.15], font_size=7.25, header_size=7.6)
    add_para(doc, "标签先按时间前推产生，再做训练/校准隔离；不随机切分、不按未来标签筛入场。v49 重新按 60/120 秒退出政策构造收益标签，避免模型目标和策略退出时刻不一致。", size=8.0, color="555555", after=1.5)

    add_heading(doc, "三、因子怎样寻找和保留", size=10.8, before=2)
    add_bullet(doc, "先从盘口价格/价差、五档深度和不平衡、微价格、1/3/5 秒动量、成交量、持仓量、OFI、VWAP、波动率和时间质量构造因果因子；每一行只读过去信息。")
    add_bullet(doc, "按训练期做单变量关联、相关性/冗余控制、消融和置换检查，曾比较 176→64 精简、304/400 扩展、438 完整因子和 515 五日基线；没有用后两日收益挑因子。")
    add_bullet(doc, "v47 将五个可解释的当前状态因子单独做规则确认：momentum_1s、ofi1_1s、imbalance_l1、weighted_imbalance、momentum_5s。严格同向至少三票的 vote3 在筛选点上准确率 41.49%、覆盖 42.56%，高于全点 40.18%，但还要经过真实成本回放。")

    doc.add_page_break()
    add_heading(doc, "四、各模型预测表现，以及怎样选出最终组合", size=10.8, before=1)
    add_para(doc, "模型先看预测指标，再看完整交易路径。准确率/LogLoss 只用于方向或概率质量；收益模型看 RMSE/R²；最终能否保留必须同时通过训练期逐日净收益、浮动回撤和每边一跳/500ms 压力检查。", size=8.05, after=1)
    add_table(doc, ["模型/版本", "预测结果（同域）", "完整策略结果", "最终作用"], [
        ["CatBoost 438 当前", "41.51%，基准 36.28%", "−6,540 元", "方向树基线；准确率好不等于可交易"],
        ["LightGBM 438 当前", "41.26%，基准 36.28%", "−5,940 元", "树模型对照"],
        ["GRU 0/30/60/120秒", "40.73%/39.50%/39.50%/40.40%", "−5,620/0/0/0 元", "长历史并未稳定增加收益"],
        ["TCN 60秒 / LSTM 60秒", "40.34% / 37.23%", "−6,340 / 0 元", "序列结构对照"],
        ["v29 base_n250", "8秒方向 41.44%", "+1,440 元（3手）", "旧方向基准"],
        ["v29 d5_lr030_n700", "8秒方向 41.42%，LogLoss 1.0717", "**+2,000 元（5手）**", "按训练期 accuracy 路径冻结，形成历史冠军"],
        ["v29 d6_lr015_n900", "8秒方向 41.57%，LogLoss 1.0705", "+1,440 元（3手）", "按 LogLoss 路径保留，未按最终收益改选"],
        ["v45 M1_routed", "10秒方向 40.18%；机会 94.49%/94.29%", "−2,220 元", "五日冻结当前基线"],
        ["v47 vote3 + M1", "筛选点 41.49%，覆盖 42.56%", "**+740 元（3手）**", "当前规则冠军；训练期仍为负"],
        ["v49 Ridge 净收益", "多/空 RMSE 726.71/755.38 元；R² −0.158/−0.176", "−960 元", "收益目标重训失败对照"],
    ], [3.1, 5.0, 3.35, 6.25], font_size=6.55, header_size=7.0)
    add_para(doc, "最终组合不是把后两日利润最高者事后挑出来：v29 的 d5 模型在 17/18 日前推阶段按预先规定的 accuracy 角色冻结，d6 作为 LogLoss 角色保留；之后才做 22—24 日重放。v47 的 vote3 也是先在训练期比较 hard/vote3、方向/机会门槛和退出，再冻结到 23/24。", size=7.9, color="555555", after=1.5)

    add_heading(doc, "五、交易策略怎样设置", size=10.8, before=2)
    add_table(doc, ["环节", "实际规则"], [
        ["入场", "旧组合取多空预测收益较高且为正的一侧，再要求同向概率 >0.5；v47 另要求非平坦方向、机会概率约 ≥0.25、五因子至少三票同向；v49 测试 EV >0/50 元。"],
        ["退出", "历史冠军：净止盈 200 元、净止损 1,000 元、最长 60 秒；另比较 120 秒、预测反向立即/连续确认、盈利回吐和浮亏恶化。"],
        ["撮合与风控", "多头 ask 开/bid 平，空头 bid 开/ask 平；开 20 元、平 0 元、每边 0.5 跳滑点、100ms 延迟；每单一手，冷却 2 秒，实际与待开不超过十手，触及日内风险线停止新开。"],
        ["策略准入", "训练期先按净收益−0.25×浮动回撤排序，再完整重放基准、每边一跳和 500ms；没有足够交易、逐日稳定性或压力稳定性的组合不启用，记为 cash。"],
    ], [2.4, 15.3], font_size=7.35, header_size=7.6)
    add_para(doc, "结果解释：旧组合的 +2,000 元（当前可比两日 +1,140 元）和 v47 的 +740 元是目前最好的历史组合，但 v47 在训练期为 −580 元且每边一跳为 −960 元；v48 融合、v49 收益模型、v50—v51 退出改进均未超过旧组合。因此当前正式研究策略仍为 cash。", size=8.35, bold=True, color="19574B", after=1.5)
    add_heading(doc, "六、下一步", size=10.4, before=2)
    add_para(doc, "保留两组正收益组合作为基线，新增未参与研发的交易日；继续按五日训练、两日冻结执行。优先用训练期持仓路径学习“继续持有相对立即平仓”的增量价值，再重新校准入场收益、阈值和退出，避免用后两日收益追选模型。", size=8.1, after=0)
    add_footer(sec)
    path = OUT / f"{NAME}.docx"
    doc.save(path)
    print(path)


if __name__ == "__main__":
    build()
