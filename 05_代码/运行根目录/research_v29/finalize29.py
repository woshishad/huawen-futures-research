"""Finish provenance, cost identities, workbook and two-page rendering checks."""
from common29 import *
import re
import zipfile
import pymupdf
from openpyxl import load_workbook
from PIL import Image


def main():
    plan=freeze();audit=read(OUT/'audit.json')
    assert audit['passed'] and audit['strategy_replays']==270 and audit['label_side_checks']==402
    assert audit['trade_records']==964 and audit['paired_entries']==51
    for name,h in {**plan['inputs'],**plan['protected']}.items():assert digest(WORKSPACE/name)==h,name
    logs=(LOG/'tests.log').read_text();assert 'Ran 10 tests' in logs and logs.rstrip().endswith('OK')
    final=pd.read_csv(OUT/'strategy_results_final.csv');early=pd.read_csv(OUT/'strategy_results_2026-06-18.csv')
    assert len(final)==216 and len(early)==54
    np.testing.assert_allclose(final.gross_cny-final.fee_cny-final.slippage_cny,final.net_cny,atol=1e-7)
    for r in final.query("stress=='base'").itertuples(index=False):
        assert r.fee_cny==20*r.trades and r.slippage_cny==100*r.trades
    chosen=[]
    for mid in models():
        g=early[early.model.eq(mid)&early.variant.eq('direction')&early.policy.ne('fixed8')]
        valid=g[g.trades.ge(3)&g.unresolved_positions.eq(0)].sort_values(['utility','policy'],ascending=[False,True])
        r=valid.iloc[0] if len(valid) else None
        chosen.append(dict(model=mid,policy=r.policy if r is not None else 'cash',early_net=float(r.net_cny) if r is not None else None,
            early_pass=bool(r is not None and r.net_cny>0)))
    assert read(OUT/'frozen_selection.json')['candidates']==chosen
    paired=pd.read_csv(OUT/'paired/summary.csv')
    np.testing.assert_allclose(paired.same_entry_net-paired.base_net,paired.exit_effect)
    np.testing.assert_allclose(paired.full_strategy_net-paired.same_entry_net,paired.entry_set_effect)
    provenance=read(OUT/'label_score_provenance.json')
    assert digest(WORKSPACE/provenance['label_file'])==provenance['label_hash']
    components=pd.read_csv(OUT/'新成本标签下原模型评分.csv')
    assert components.samples.eq(68113).all() and len(components)==3
    assert np.isfinite(components[['profit_rate','event_ap','net_rmse']]).all().all()
    name='期货短周期预测与交易研究_新成本面试报告'
    word=DELIVERY/f'{name}.docx';pdf=DELIVERY/f'{name}.pdf'
    with zipfile.ZipFile(word) as z:assert z.testzip() is None
    with pymupdf.open(pdf) as d:
        assert len(d)==2
        text=''.join(page.get_text() for page in d)
        for term in ['0.5','20','100','2,000','1,580','700','未重训']:assert term in text,term
        for i,page in enumerate(d,1):
            assert len(page.get_text())>1000
            for block in page.get_text('blocks'):
                assert block[0]>=0 and block[1]>=0 and block[2]<=page.rect.width+.1 and block[3]<=page.rect.height+.1
            with Image.open(OUT/'rendered'/f'page_{i}.png') as image:
                assert min(image.size)>800 and np.asarray(image.convert('RGB')).std()>20
    workbook=read(OUT/'评分附件核验.json')
    assert digest(WORKSPACE/workbook['old_workbook'])==workbook['old_workbook_hash']
    wb=load_workbook(WORKSPACE/workbook['file'],read_only=True,data_only=True)
    assert len(wb.sheetnames)==74 and wb['新成本策略与压力'].max_row==217;wb.close()
    for p in SOURCE.glob('*.py'):compile(p.read_text(),str(p),'exec')
    docs=list(SOURCE.glob('*.md'))+list(DOC.glob('*.md'))+[OUT/'README.md',DELIVERY/'README.md']
    docs.extend(WORKSPACE/p for p in ['README.md','01_研究总览/当前研究结论.md','01_研究总览/实验路线与版本关系.md',
        '02_研究文档/README.md','04_实验结果/README.md','05_代码/README.md','06_运行日志/README.md'])
    pending={OUT/'交付核验.json',OUT/'本轮最终清单.json'};links=[]
    for doc in docs:
        for target in re.findall(r'\]\(([^)]+)\)',doc.read_text()):
            if target.startswith(('https://','http://','#')):continue
            p=(doc.parent/target.split('#')[0]).resolve();assert p.exists() or p in pending,(doc,target)
            links.append(p)
    result=dict(passed=True,costs=asdict(COST),unit_tests=10,independent_strategy_replays=270,trade_records=964,
        paired_entries=51,label_side_checks=402,protected_files=len(plan['protected']),newly_trained_models=0,
        old_files_unchanged=True,word_pages=2,rendered_pages_visually_checked=True,workbook_sheets=74,
        local_links=len(links),independent_unseen=False,production_policy='cash')
    dump(OUT/'交付核验.json',result)
    files=[p for folder in [SOURCE,DOC,LOG,OUT,DELIVERY] for p in folder.rglob('*')
        if p.is_file() and '__pycache__' not in p.parts and p.name!='本轮最终清单.json']
    manifest={str(p.relative_to(WORKSPACE)):digest(p) for p in sorted(files)}
    dump(OUT/'本轮最终清单.json',manifest)
    for p,h in manifest.items():assert digest(WORKSPACE/p)==h,p
    assert all(p.exists() for p in links)
    print(dict(**result,archived_files=len(manifest)),flush=True)


if __name__=='__main__':main()
