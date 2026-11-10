"""Check all deliverables and preserve immutable historical artifacts."""
from common26 import *
from PIL import Image
import re
import json


def main():
    plan=freeze()
    audit=read(OUT/'audit.json')
    assert audit['passed'] and audit['models']==18
    assert audit['strategy_replays']==60 and audit['trade_records']==165
    assert audit['prediction_points']==6132 and audit['scalar_labels']==351
    assert len(plan['protected'])==2922
    for name,h in {**plan['protected'],**plan['inputs']}.items():
        assert digest(WORKSPACE/name)==h,name
    selection=read(OUT/'model_selection.json')
    found=winners(ranking(pd.read_csv(OUT/'early_scores.csv')))
    assert all(selection['roles'][role]==value for role,value in found.items())
    summary=read(OUT/'summary.json')
    assert summary['selected']=='depth6_n1000'
    scores=pd.read_csv(OUT/'direction_scores.csv').query("scope=='final'").set_index('model')
    assert scores.samples.eq(50083).all()
    np.testing.assert_allclose(scores.loc['depth6_n1000','accuracy']-scores.loc['base_n250','accuracy'],36/50083)
    np.testing.assert_allclose(scores.loc['depth6_n500','accuracy']-scores.loc['base_n250','accuracy'],70/50083)
    trades=pd.read_csv(OUT/'strategy_results.csv')
    assert len(trades)==12
    expected={'base_n250':560,'depth6_n1000':560,'depth6_n500':560,'base_n3000':-1480}
    for mid,net in expected.items():
        assert trades[trades.model.eq(mid)&trades.variant.eq('direction')].net_cny.iloc[0]==net
    paired=pd.read_csv(OUT/'same_trade_comparison.csv')
    assert paired[paired.model.isin(['depth6_n1000','depth6_n500'])].identical_trades.all()
    assert read(OUT/'baseline_reproduction.json')['max_probability_error']<1e-8
    tests=(LOG/'tests.log').read_text()
    assert 'Ran 4 tests' in tests and tests.rstrip().endswith('OK')
    for p in SOURCE.glob('*.py'):
        compile(p.read_text(),str(p),'exec')
    for p in OUT.rglob('*.json'):
        json.loads(p.read_text(),parse_constant=lambda v:(_ for _ in ()).throw(ValueError(v)))
    for p in OUT.glob('*.png'):
        with Image.open(p) as im:
            assert min(im.size)>500 and np.asarray(im.convert('RGB')).std()>10
    docs=list(SOURCE.glob('*.md'))+list(DOC.glob('*.md'))+[OUT/'README.md']
    docs += [WORKSPACE/n for n in ('README.md','01_研究总览/当前研究结论.md','01_研究总览/实验路线与版本关系.md',
        '02_研究文档/README.md','04_实验结果/README.md','05_代码/README.md','06_运行日志/README.md')]
    pending={OUT/'交付核验.json',OUT/'本轮最终清单.json'}
    links=[]
    for doc in docs:
        for target in re.findall(r'\]\(([^)]+)\)',doc.read_text()):
            if target.startswith(('http://','https://','#')):
                continue
            p=(doc.parent/target.split('#')[0]).resolve()
            assert p.exists() or p in pending,(doc,target)
            links.append(p)
    dump(OUT/'交付核验.json',dict(passed=True,unit_tests=4,training_paths=18,early_candidates=40,
        validation_records=80,final_model_comparisons=4,independent_strategy_replays=60,
        trade_records=165,prediction_points=6132,scalar_labels=351,protected_files=2922,
        local_links=len(links),baseline_reproduced=True,same_original_profitable_trades=True,
        independent_unseen=False,production_policy='cash'))
    paths=[p for folder in (SOURCE,DOC,OUT,LOG) for p in folder.rglob('*')
           if p.is_file() and '__pycache__' not in p.parts and p.name!='本轮最终清单.json']
    manifest={str(p.relative_to(WORKSPACE)):digest(p) for p in sorted(paths)}
    dump(OUT/'本轮最终清单.json',manifest)
    for name,h in manifest.items():
        assert digest(WORKSPACE/name)==h,name
    assert all(p.exists() for p in links)
    print(dict(passed=True,archived_files=len(manifest),protected_files=2922,local_links=len(links)),flush=True)


if __name__=='__main__':main()
