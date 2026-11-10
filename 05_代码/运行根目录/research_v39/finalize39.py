"""Publish local navigation after verified completion, without rewriting old results."""
from common39 import *
from evaluate39 import prediction
import re

def insert_after_heading(path,text):
 content=path.read_text(encoding='utf-8')
 start='<!-- v39-current -->';end='<!-- /v39-current -->'
 block=start+'\n'+text+'\n'+end+'\n'
 if start in content:content=re.sub(re.escape(start)+r'.*?'+re.escape(end)+r'\n?',lambda _:block,content,flags=re.S)
 else:
  first,rest=content.split('\n',1);content=first+'\n\n'+block+rest
 path.write_text(content,encoding='utf-8')

def main():
 freeze();a=read(OUT/'audit.json');assert a['passed']
 s=read(OUT/'summary.json');c=next(r for r in s['recognition'] if r['role']=='directed_f1');f=next(r for r in s['recognition'] if r['role']=='directed_f05')
 report='第三十九版十秒标签与盈利机会识别.md';excel='十秒标签_盈利机会识别与回测.xlsx'
 text=(f"最新v39已将原八秒方向、多空净收益和持仓继续价值全部改为十秒重训。45个模型包、八档完整输入窗口、CPU/GPU并行完成。后三日47,562个有效点中6,785个有净盈利机会（14.27%）；提前选定偏召回方案选对方向识别{int(c['true_positive']):,}个，召回{c['recall']:.2%}、精确率{c['precision']:.2%}。偏精确率方案识别{int(f['true_positive']):,}个，召回{f['recall']:.2%}、精确率{f['precision']:.2%}。机会点高度重叠，识别率不是独立交易胜率；正式策略仍为{s['official']}。\n\n")
 rootlinks=f'[v39报告](02_研究文档/v39/{report}) · [完整Excel](04_实验结果/v39_十秒统一标签/{excel}) · [结果与核验](04_实验结果/v39_十秒统一标签/README.md)'
 insert_after_heading(WORKSPACE/'README.md',text+rootlinks)
 relinks=f'[v39报告](../02_研究文档/v39/{report}) · [完整Excel](../04_实验结果/v39_十秒统一标签/{excel})'
 for name in ['当前研究结论.md','实验路线与版本关系.md']:insert_after_heading(WORKSPACE/'01_研究总览'/name,text+relinks)
 insert_after_heading(WORKSPACE/'02_研究文档/README.md',f'最新：[v39统一十秒标签与盈利机会识别](v39/{report})。全部旧八秒目标在新版本替换为十秒；原历史报告仍保留各自口径。')
 insert_after_heading(WORKSPACE/'04_实验结果/README.md',f'最新：[v39结果与核验](v39_十秒统一标签/README.md) · [完整Excel](v39_十秒统一标签/{excel})。固定14.27%真实机会分母，区分识别时点与选对盈利方向。')
 insert_after_heading(WORKSPACE/'05_代码/README.md','最新：[research_v39](运行根目录/research_v39/README.md)，十秒方向、双侧净收益、双侧继续价值与三头盈利概率；45模型包、冻结阈值、真实回放及独立核验完成。')
 insert_after_heading(WORKSPACE/'06_运行日志/README.md','最新：[v39运行记录](v39/README.md)，CPU/GPU训练、早期选择、最终识别、回测及独立核验。')
 (LOG/'README.md').write_text('# v39运行记录\n\n- `data.log`：十秒标签重算并逐点对齐原14.27%研究。\n- `train39_early.log`、`neural39_early.log`：前两折CPU/GPU训练。\n- `train39_final.log`、`neural39_final.log`：冻结选择后最终训练。\n- `resources_early.csv`、`resources_final.csv`：实际CPU/GPU资源10秒采样。\n- `evaluate_early.log`、`evaluate_final.log`：固定分母精确率、召回率、早期选择和最终结果。\n- `strategy_early.log`、`strategy_final.log`：固定十秒及60/120秒持仓回测。\n- `audit_verified.log`：最终通过的独立标签、模型、识别计数和账户核验。\n- `audit.log`：初次重建早期选择时的浮点 round-trip 精度失败；不涉及模型、预测、阈值或策略改动。\n- `report.log`：Excel、报告和图生成。\n\n训练成功前的初稿失败与修正归档在结果目录`pretraining_correction`，不属于已完成实验。最终方案严格冻结，无输入变更放行例外。\n',encoding='utf-8')
 # Reconstruct the selected equal-weight streams exactly.
 blend=read(OUT/'blend_selection.json');cols=PROBS+TARGETS+OPROB+['raw_'+n for n in TARGETS+OPROB]
 for phase in PHASES:
  expected=(prediction(blend['tree'],phase)[cols].to_numpy()+prediction(blend['neural'],phase)[cols].to_numpy())/2
  np.testing.assert_allclose(prediction('blend',phase)[cols],expected,rtol=0,atol=1e-12)
 paths=[WORKSPACE/'README.md',DOC/report,OUT/'README.md',SOURCE/'README.md',LOG/'README.md']
 paths += [WORKSPACE/f'{n}/README.md' for n in ['02_研究文档','04_实验结果','05_代码','06_运行日志']]
 paths += list((WORKSPACE/'01_研究总览').glob('*.md'))
 links=0
 for path in paths:
  for target in re.findall(r'\]\(([^)]+)\)',path.read_text(encoding='utf-8')):
   if ('v39' in target or path==DOC/report) and not target.startswith(('http','#')):
    assert (path.parent/target.split('#')[0]).exists(),(path,target);links+=1
 files=list(SOURCE.glob('*.py'))+[SOURCE/'README.md',DOC/report,OUT/excel]
 files+=list(OUT.glob('*.csv'))+list(OUT.glob('*.json'))+list((OUT/'plots').glob('*.png'))
 files=[p for p in files if p.name!='delivery_manifest.json']
 dump(OUT/'delivery_manifest.json',{str(p.relative_to(WORKSPACE)):digest(p) for p in files})
 print('DELIVERY_OK',dict(links=links,ensembles=3,models=45,recognition=c['true_positive']),flush=True)

if __name__=='__main__':main()
