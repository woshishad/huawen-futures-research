from common30 import *
from report30 import NAME
import fitz
from openpyxl import load_workbook

def main():
 audit=read(OUT/'audit.json');assert audit['passed'];s=read(OUT/'summary.json')
 pdf=DELIVERY/f'{NAME}.pdf';document=fitz.open(pdf);assert len(document)==2,len(document)
 for i,page in enumerate(document):
  assert page.get_text().strip();page.get_pixmap(matrix=fitz.Matrix(1.25,1.25)).save(OUT/'rendered'/f'page{i+1}.png')
 assert '2,000' in ''.join(page.get_text() for page in document)
 a,c=s['selected_final']['A'],s['selected_final']['C'];b=s['B_baseline']
 note=(f"A新成本净收益模型：{a['trades']}笔、{a['net']:+,.0f}元；C叠加8秒方向：{c['trades']}笔、{c['net']:+,.0f}元。"
       f"B持仓价值退出在原入场下{b['trades']}笔、{b['net']:+,.0f}元；固定开仓退出影响{b['exit_effect']:+,.0f}元，重入影响{b['reentry_effect']:+,.0f}元。")
 readme=f'''# ABCD新成本研究交付

已完成A新成本收益/盈利模型训练、B专门持仓价值平仓、C短方向与中期收益联合开仓、D训练期内因子精简及分组消融。

{note}

历史700轮方向＋收益融合＋60秒保护对照仍为5笔+2,000元。所有金额按开20平0、开平每次半跳，买卖价差另计。早期选择与后续评价分开保存；七日均已反复研究，不能声称稳定实盘盈利或唯一盈利模型。

- [两页可编辑Word]({NAME}.docx)
- [两页PDF]({NAME}.pdf)
- [全部历史及本轮评分](全部实验评分与ABCD回测.xlsx)
- [v30实验与核验](../../04_实验结果/v30_ABCD新成本训练与持仓价值/README.md)
'''
 (DELIVERY/'README.md').write_text(readme,encoding='utf-8')
 results=f'''# v30 ABCD新成本训练与持仓价值

{note}

45次新拟合：7种参数/因子配置×3个时间折×2个预测任务＋3个持仓价值回归；500–1000轮。
成本相关36因子更新，180,512行政策标签；76,593条相关的假设持仓状态。保持旧版本结果不变。

## 结果入口

- `frozen_selection.json` / `holding_selection.json`：前期选择；`evaluation_freeze.json`：后续评价前的代码、选择和原输入哈希。
- `prediction_scores.csv` / `model_comparison.csv`：全部新模型预测评分与常数基线。
- `strategy_early.csv` / `strategy_final.csv`：A/C全部组合；正收益的事后组合不冒充提前选定方案。
- `D_factor_comparison.csv`：相同C/60秒/0跳门槛下的因子对照。
- `holding_strategy_final.csv` / `holding_pairs_final.csv`：B完整交易和固定开仓退出归因；A/C接B时统一用60秒保护，与其固定60秒单独比较。
- `daily_final.csv` / `holding_daily_final.csv`：逐日损益。
- `trades/`：逐笔原生bid/ask、开平费用/滑点、触发和成交时间、盯市回撤、报价间隔。
- `audit.json`：{audit['selected_strategy_replays']}次独立选定策略复演、{audit['policy_label_checks']}个政策标签、{audit['continuation_target_checks']}个持仓标签检查；8项测试见日志。
- [两页报告与评分附件](../../01_研究总览/面试研究报告_ABCD/README.md)。

## 复现

代码：`05_代码/运行根目录/research_v30`；环境：`/home/pc/miniconda3/envs/quant-research-wsl/bin/python`。
顺序：prepare30 → train30 early；holding30 prepare → holding30 train_early → holding30 early；evaluate30 early；冻结选择后train30 final → holding30 train_final → evaluate30 final → holding30 final → test30 → audit30 → report30。
训练锚点每秒首条，按日平衡；最长实际标签完成时间与10秒隔离均检查。盈利分类头只用于独立评分，A/C开仓直接使用净收益回归值，不重复扣费。
`finish30.py`用于本轮训练续跑；重新独立研究请另建版本，不覆盖本轮证据。
'''
 (OUT/'README.md').write_text(results,encoding='utf-8')
 current=WORKSPACE/'01_研究总览/当前研究结论.md';old=current.read_text(encoding='utf-8')
 if '## 最新 v30' not in old:
  new=f'''# 当前研究结论

更新日期：2026-09-18。最新v30已完成ABCD新成本训练与平仓研究；v29及更早结论保留作为历史对照。

## 最新 v30：ABCD新成本训练与持仓价值

{note}

完成45次500–1000轮树模型拟合。A/C在17、18日选定后评价22～24日；B在18日选择。更新36个成本相关因子；D比较438/128/64项及去盘口、去资金流两组。预测评分、策略净收益和固定开仓归因分别保存。基准旧盈利对照5笔+2,000元已复现；多个组合可能盈利，不能声称唯一。七日反复用于研发，正式研究仍cash。

[最新两页Word及全部评分](面试研究报告_ABCD/README.md) · [v30实验核验](../04_实验结果/v30_ABCD新成本训练与持仓价值/README.md)。

'''
  current.write_text(new+old.split('\n',1)[1],encoding='utf-8')
 route=WORKSPACE/'01_研究总览/实验路线与版本关系.md'
 if route.exists():
  text=route.read_text(encoding='utf-8')
  if 'v30_ABCD' not in text:route.write_text(text+'\n\n## v30：ABCD新成本训练与持仓价值\n\n'+note+'\n\n[最新实验](../04_实验结果/v30_ABCD新成本训练与持仓价值/README.md) · [两页报告](面试研究报告_ABCD/README.md)。\n',encoding='utf-8')
 for name,h in read(OUT/'plan.json')['protected'].items():assert digest(WORKSPACE/name)==h,name
 files=[p for folder in [OUT,DOC,DELIVERY,Path(__file__).parent] for p in folder.rglob('*') if p.is_file() and '__pycache__' not in str(p) and p.name not in ['本轮最终清单.json','delivery_check.json']]
 dump(OUT/'delivery_check.json',dict(completed=True,pages=2,new_model_fits=len(list((OUT/'models').glob('*.cbm'))),
  workbook_sheets=read(OUT/'workbook_check.json')['sheets'],tests=8,audit=audit))
 files.append(OUT/'delivery_check.json');dump(OUT/'本轮最终清单.json',{str(p.relative_to(WORKSPACE)):digest(p) for p in files})
 print(read(OUT/'delivery_check.json'),flush=True)

if __name__=='__main__':main()
