"""Final consistency, protected history, navigation and checksummed delivery."""
from common25 import *
from PIL import Image
import json,re

def main():
    plan=freeze();audit=read(OUT/'audit.json');summary=read(OUT/'summary.json')
    assert audit['passed'] and audit['independent_replays']==42 and audit['trade_records']==103
    assert audit['scalar_policy_labels']==484 and audit['complete_windows']==70 and audit['checkpoint_predictions']==72
    assert digest(OUT/'labels.parquet')==read(OUT/'prepared.json')['labels_hash']
    assert len(plan['protected'])==2744
    for name,h in plan['protected'].items():assert digest(WORKSPACE/name)==h,name
    labels=pd.read_parquet(OUT/'labels.parquet')
    for key in TARGETS:assert labels[f'exit_{key}'].dtype==np.int64
    records=list((OUT/'models').glob('*.json'));assert len(records)==9
    for path in records:
        r=read(path);assert r['plan_hash']==digest(OUT/'plan.json') and r['last_label_ns']<r['next_ns']
        for name,h in r['files'].items():assert digest(OUT/name)==h
    score=pd.read_csv(OUT/'模型方向与经济得分.csv');m=score[score.phase.eq(DATES[2])].sort_values(['economic_score','model']).iloc[0]
    assert read(OUT/'model_selection.json')['model']==m.model=='lstm300'
    tune=pd.read_csv(OUT/'前日经济参数搜索.csv');assert len(tune)==24 and tune.trades.eq(0).all() and tune.candidates.eq(0).all()
    frozen=read(OUT/'frozen_selection.json');assert not frozen['early_pass'] and frozen['production_policy']=='cash'
    final=pd.read_csv(OUT/'最终策略结果.csv');stress=pd.read_csv(OUT/'执行压力测试.csv');rows=pd.concat([tune,final,stress],ignore_index=True)
    assert len(rows)==42 and rows.tag.is_unique
    checked=0
    for r in rows.itertuples(index=False):
        t=pd.read_csv(OUT/'trades'/f'{r.tag}.csv');assert len(t)==r.trades
        np.testing.assert_allclose(t.net_cny.sum(),r.net_cny)
        np.testing.assert_allclose(t.gross_cny.to_numpy(float)-t.fee_cny.to_numpy(float),t.net_cny.to_numpy(float))
        assert read(OUT/'trades'/f'{r.tag}.json')['unresolved_positions']==0
        if len(t):
            assert (t.entry_ns>t.decision_ns).all() and (t.exit_ns>t.trigger_ns).all()
            np.testing.assert_allclose(t.entry_price/TICK,np.rint(t.entry_price/TICK),atol=1e-8)
            np.testing.assert_allclose(t.exit_price/TICK,np.rint(t.exit_price/TICK),atol=1e-8)
        checked+=len(t)
    assert checked==103
    assert final[final['mode'].eq('net')].trades.eq(0).all()
    assert final.set_index('tag').loc['final_lstm300_direction','net_cny']==-7520
    assert final.set_index('tag').loc['final_lstm300_rank','net_cny']==-5840
    for name in MODELS:
        f=pd.read_parquet(OUT/'predictions'/f'{name}_final.parquet')
        assert f[[f'ev_{k}' for k in TARGETS]].lt(0).all().all()
        assert len(f)==54128 and f.ts_ns.is_unique and f.ts_ns.is_monotonic_increasing
    tests=(LOG/'tests.log').read_text();assert 'Ran 5 tests' in tests and tests.rstrip().endswith('OK')
    for p in SOURCE.glob('*.py'):compile(p.read_text(),str(p),'exec')
    for p in OUT.rglob('*.json'):
        json.loads(p.read_text(),parse_constant=lambda value:(_ for _ in ()).throw(ValueError(value)))
    images=list(OUT.glob('*.png'));assert len(images)==3
    for path in images:
        with Image.open(path) as im:assert min(im.size)>500 and np.asarray(im.convert('RGB')).std()>10
    docs=list(DOC.glob('*.md'))+list(SOURCE.glob('*.md'))+[OUT/'README.md']
    docs += [WORKSPACE/name for name in ('README.md','01_研究总览/当前研究结论.md','01_研究总览/实验路线与版本关系.md',
        '02_研究文档/README.md','04_实验结果/README.md','05_代码/README.md','06_运行日志/README.md')]
    pending={OUT/'交付核验.json',OUT/'本轮最终清单.json'};links=[]
    for doc in docs:
        for target in re.findall(r'\]\(([^)]+)\)',doc.read_text()):
            if target.startswith(('http://','https://','#')):continue
            p=(doc.parent/target.split('#')[0]).resolve();assert p.exists() or p in pending,(doc,target);links.append(p)
    report=(DOC/'第二十五版长历史LSTM与净收益预测报告.md').read_text()
    for fact in ('300','438','−7,520','−5,840','40,639','24组','2,744','103','484','零交易不是盈利策略'):
        assert fact in report,fact
    dump(OUT/'交付核验.json',dict(passed=True,model_bundles=9,unit_tests=5,independent_strategy_replays=42,trade_records=103,
        policy_label_reprices=484,complete_window_checks=70,prediction_reconstruction_checks=72,
        protected_files=2744,local_links=len(links),charts=3,all_positive_value_strategies_zero_trades=True,
        early_grid_no_parameter_identification=True,independent_unseen=False,production_policy='cash'))
    paths=[p for folder in (SOURCE,DOC,OUT,LOG) for p in folder.rglob('*') if p.is_file() and p.name!='本轮最终清单.json' and '__pycache__' not in p.parts]
    manifest={str(p.relative_to(WORKSPACE)):digest(p) for p in sorted(paths)};dump(OUT/'本轮最终清单.json',manifest)
    for name,h in manifest.items():assert digest(WORKSPACE/name)==h
    assert all(p.exists() for p in links)
    print(dict(passed=True,archived_files=len(manifest),protected_files=2744,local_links=len(links)),flush=True)

if __name__=='__main__':main()
