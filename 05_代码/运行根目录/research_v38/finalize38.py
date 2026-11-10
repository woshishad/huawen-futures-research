"""Check ensemble reconstruction and delivery links, then hash final artifacts."""
from common38 import *
from evaluate38 import prediction,model_selection
import re
from openpyxl import load_workbook


def main():
    freeze();selected=model_selection();checks=0
    for phase in PHASES:
        columns=PROBS+TARGETS+['raw_'+n for n in TARGETS]
        blend=prediction('blend',phase)
        expected=sum(prediction(m,phase)[columns].to_numpy() for m in selected['blend'])/len(selected['blend'])
        np.testing.assert_allclose(blend[columns],expected,rtol=0,atol=1e-12)
        route=prediction('route',phase)
        for target,model in selected['route'].items():
            cols=PROBS if target=='direction' else [target,'raw_'+target]
            np.testing.assert_array_equal(route[cols],prediction(model,phase)[cols])
        checks+=2
    report=DOC/'第三十八版多任务多窗口与滚动持仓研究.md'
    paths=[WORKSPACE/'README.md',WORKSPACE/'01_研究总览/当前研究结论.md',
           WORKSPACE/'01_研究总览/实验路线与版本关系.md',report,OUT/'README.md',SOURCE/'README.md',LOG/'README.md']
    paths += [WORKSPACE/f'{n}/README.md' for n in ['02_研究文档','04_实验结果','05_代码','06_运行日志']]
    links=0
    for path in paths:
        for target in re.findall(r'\]\(([^)]+)\)',path.read_text(encoding='utf-8')):
            if ('v38' in target or path==report) and not target.startswith(('http','#')):
                assert (path.parent/target.split('#')[0]).exists(),(path,target)
                links+=1
    book=load_workbook(OUT/'多任务多窗口_预测与策略完整实验.xlsx',read_only=True,data_only=True)
    ws=book['逐手账本'];header=[c.value for c in next(ws.iter_rows())]
    first=[c.value for c in next(ws.iter_rows(min_row=2,max_row=2))]
    for name in ['decision_ns','entry_ns','exit_ns']:
        assert isinstance(first[header.index(name)],str)
    sheets=len(book.sheetnames);book.close()
    audit=read(OUT/'audit.json');assert audit['passed'] and audit['unresolved_runs']==0
    result=dict(ensemble_streams_reconstructed=checks,links_verified=links,workbook_sheets=sheets,
                excel_nanoseconds_preserved_as_text=True,source_and_frozen_inputs_unchanged=True)
    dump(OUT/'delivery_checks.json',result)
    files=list(SOURCE.glob('*.py'))+[SOURCE/'README.md',report,OUT/'多任务多窗口_预测与策略完整实验.xlsx']
    files+=list(OUT.glob('*.json'))+list(OUT.glob('*.csv'))+list((OUT/'plots').glob('*.png'))
    files+=list(DOC.glob('补充*.md'))+list(DOC.glob('成本*.md'))
    if (OUT/'label_5to10_study').exists():files+=list((OUT/'label_5to10_study').glob('*'))
    files=[p for p in files if p.name!='delivery_manifest.json']
    dump(OUT/'delivery_manifest.json',{str(p.relative_to(WORKSPACE)):digest(p) for p in files})
    print('DELIVERY',result,flush=True)


if __name__=='__main__':main()
