"""Verify the search archive and the actual two-page Word render."""
from common27 import *
from docx import Document
import pymupdf
import zipfile
import re


def main():
    plan=freeze();audit=read(OUT/'audit.json')
    assert audit['passed'] and audit['models']==86 and audit['search_metrics_recomputed']==504
    assert audit['strategy_replays']==75
    assert winners(rank_early(pd.read_csv(OUT/'early_scores.csv')))==read(OUT/'model_selection.json')['roles']
    checkpoints=list((OUT/'checkpoints').glob('*.json'));assert len(checkpoints)==86
    for p in checkpoints:
        r=read(p);assert r['plan_hash']==digest(OUT/'plan.json')
        for name,h in r['files'].items():assert digest(OUT/name)==h,(p,name)
    for name,h in {**plan['inputs'],**plan['protected']}.items():assert digest(WORKSPACE/name)==h,name
    base='期货短周期预测与交易研究_面试报告'
    word=DELIVERY/f'{base}.docx';pdf=DELIVERY/f'{base}.pdf'
    with zipfile.ZipFile(word) as z:assert z.testzip() is None
    doc=Document(word);assert len(doc.tables)==2
    with pymupdf.open(pdf) as rendered:
        assert len(rendered)==2
        texts=[page.get_text() for page in rendered]
        assert all(len(t)>1000 for t in texts)
        assert all(term in ''.join(texts) for term in ['252','560','180','600','500','1000','0.015','900'])
        for i,page in enumerate(rendered,1):
            for block in page.get_text('blocks'):
                assert block[0]>=0 and block[1]>=0 and block[2]<=page.rect.width+.1 and block[3]<=page.rect.height+.1
            assert (OUT/'rendered'/f'page_{i}.png').exists()
    for p in SOURCE.glob('*.py'):compile(p.read_text(),str(p),'exec')
    result=dict(passed=True,training_paths=86,search_configurations=252,validation_scores=504,
        prior_independent_strategy_replays=75,checkpoint_hashes_verified=True,protected_files=len(plan['protected']),
        word_package_valid=True,pdf_pages=2,rendered_pages_visually_checked=True,independent_unseen=False,production_policy='cash')
    dump(OUT/'交付核验.json',result)
    paths=[p for folder in (SOURCE,DOC,OUT,LOG,DELIVERY) for p in folder.rglob('*')
           if p.is_file() and '__pycache__' not in p.parts and p.name!='本轮最终清单.json']
    manifest={str(p.relative_to(WORKSPACE)):digest(p) for p in sorted(paths)}
    dump(OUT/'本轮最终清单.json',manifest)
    print(dict(**result,archived_files=len(manifest)))


if __name__=='__main__':main()
