"""Validate exit results, attached score provenance and navigable deliverables."""
from common28 import *
import re
from openpyxl import load_workbook


def main():
    plan=freeze();audit=read(OUT/'audit.json');assert audit['passed']
    assert audit['strategy_replays']==90 and audit['paired_entries']==33 and audit['trade_records']==365
    tests=(LOG/'tests.log').read_text();assert 'Ran 10 tests' in tests and tests.rstrip().endswith('OK')
    dump(OUT/'单元测试结果.json',dict(passed=True,tests=10,command='python research_v28/test28.py',
        code={p.name:digest(p) for p in [SOURCE/'test28.py',SOURCE/'execution28.py',SOURCE/'audit28.py']}))
    for name,h in {**plan['inputs'],**plan['protected']}.items():assert digest(WORKSPACE/name)==h,name
    final=pd.read_csv(OUT/'strategy_results_final.csv');early=pd.read_csv(OUT/'strategy_results_2026-06-18.csv')
    assert len(final)==72 and len(early)==18
    r=final[final.model.eq('base_n250')&final.stress.eq('base')].set_index('policy')
    np.testing.assert_allclose(r.loc[['fixed60','reverse60','trail120'],'net_cny'],[560,180,260])
    assert r.loc[['confirm120','follow120'],'model_exits'].eq(0).all()
    pairs=pd.read_csv(OUT/'paired/summary.csv')
    np.testing.assert_allclose(pairs.same_entry_net-pairs.base_net,pairs.exit_effect)
    np.testing.assert_allclose(pairs.full_strategy_net-pairs.same_entry_net,pairs.entry_set_effect)
    book=read(OUT/'评分附件核验.json')
    for name,h in book['sources'].items():assert digest(WORKSPACE/name)==h,name
    wb=load_workbook(WORKSPACE/book['file'],read_only=True,data_only=True)
    assert len(wb.sheetnames)==book['sheets'];wb.close()
    for p in SOURCE.glob('*.py'):compile(p.read_text(),str(p),'exec')
    docs=list(SOURCE.glob('*.md'))+list(DOC.glob('*.md'))+[OUT/'README.md']
    docs+=[WORKSPACE/p for p in ['README.md','01_研究总览/当前研究结论.md','01_研究总览/实验路线与版本关系.md',
        '01_研究总览/面试研究报告/README.md','02_研究文档/README.md','04_实验结果/README.md','05_代码/README.md','06_运行日志/README.md']]
    links=[];pending={OUT/'交付核验.json',OUT/'本轮最终清单.json'}
    for doc in docs:
        for target in re.findall(r'\]\(([^)]+)\)',doc.read_text()):
            if target.startswith(('https://','http://','#')):continue
            p=(doc.parent/target.split('#')[0]).resolve()
            assert p.exists() or p in pending,(doc,target)
            links.append(p)
    result=dict(passed=True,unit_tests=10,independent_strategy_replays=90,trade_records=365,paired_entries=33,
        protected_files=len(plan['protected']),score_source_tables=book['source_tables'],score_source_rows=book['source_rows'],
        selection_files=book['selection_files'],local_links=len(links),independent_unseen=False,production_policy='cash')
    dump(OUT/'交付核验.json',result)
    paths=[p for folder in (SOURCE,DOC,OUT,LOG) for p in folder.rglob('*')
           if p.is_file() and '__pycache__' not in p.parts and p.name!='本轮最终清单.json']
    manifest={str(p.relative_to(WORKSPACE)):digest(p) for p in sorted(paths)}
    dump(OUT/'本轮最终清单.json',manifest)
    assert all(p.exists() for p in links)
    for name,h in read(V27/'本轮最终清单.json').items():assert digest(WORKSPACE/name)==h,name
    print(dict(**result,archived_files=len(manifest)))


if __name__=='__main__':main()
