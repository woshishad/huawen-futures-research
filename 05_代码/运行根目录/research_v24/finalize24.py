"""Delivery checks, checkpoint reconstruction, and immutable file inventory."""
from common24 import *
from model24 import Model
from multiscale24 import MultiScale,freeze_extension
import torch,json,re
from PIL import Image

def main():
    plan=freeze();freeze_extension()
    for name,h in plan['protected'].items():assert digest(WORKSPACE/name)==h,name
    assert len(plan['protected'])==2448
    assert read(OUT/'fusion_plan.json')['code_hash']==digest(SOURCE/'augment24.py')
    summary=read(OUT/'summary.json')
    assert summary['models']==9 and summary['independent_strategy_replays']==91 and summary['independent_trade_records']==481
    for name in ('audit.json','multiscale_audit.json','fusion_audit.json','窗口差异与配对核验.json'):
        assert read(OUT/name)['passed']
    original=pd.read_csv(OUT/'最终策略结果.csv').set_index('tag')
    assert original.loc['final_gru120_base60','net_cny']==-5900
    assert original.loc['final_legacy_rules_direction_base60','net_cny']==560
    ms=pd.read_csv(OUT/'多尺度最终策略结果.csv').set_index('tag')
    assert ms.loc['ms_final_fast120','net_cny']==-6580
    tables=['前日参数搜索.csv','最终策略结果.csv','执行压力测试.csv','多尺度前日参数搜索.csv','多尺度最终策略结果.csv','多尺度执行压力测试.csv','旧规则与新序列融合.csv']
    all_rows=pd.concat([pd.read_csv(OUT/n) for n in tables],ignore_index=True)
    assert len(all_rows)==91 and all_rows.tag.is_unique
    trade_count=0
    for r in all_rows.itertuples(index=False):
        t=pd.read_csv(OUT/'trades'/f'{r.tag}.csv')
        assert len(t)==r.trades
        np.testing.assert_allclose(t.net_cny.sum(),r.net_cny)
        np.testing.assert_allclose(t.gross_cny-t.fee_cny,t.net_cny)
        assert read(OUT/'trades'/f'{r.tag}.json')['unresolved_positions']==0
        trade_count+=len(t)
    assert trade_count==481
    for path,grid_path in [('frozen_selection.json','前日参数搜索.csv'),('multiscale_selection.json','多尺度前日参数搜索.csv')]:
        chosen=read(OUT/path);g=pd.read_csv(OUT/grid_path);g=g[g.trades.ge(3)&g.unresolved_positions.eq(0)]
        best=g.sort_values(['utility','tag'],ascending=[False,True]).iloc[0]
        assert chosen['threshold']==best.threshold and chosen['policy']==best.policy
        assert chosen['volatility']==best.volatility and chosen['early_net']==best.net_cny
        assert not chosen['early_pass'] and chosen['production_policy']=='cash'
    loss=pd.read_csv(OUT/'上轮方向正确亏损归因.csv').query("entry=='direction_only' and correct==True and final_net<0")
    assert len(loss)==5 and loss.peak_net.lt(0).all() and loss.peak_delayed_net.lt(0).all()
    # Reconstruct model inputs from raw historical rows without calling inference helpers.
    torch.set_num_threads(4);b,_,_=context();prediction_checks=0;numeric=[]
    model_files=list((OUT/'models').glob('*.joblib'));assert len(model_files)==9
    for path in model_files:
        bundle=joblib.load(path);record=read(path.with_suffix('.json'))
        for name,h in record['files'].items():assert digest(OUT/name)==h
        table=pd.read_parquet(OUT/'predictions'/f'{path.stem}.parquet')
        positions=np.linspace(0,len(table)-1,8,dtype=int);rows=table.factor_row.iloc[positions].to_numpy()
        width=128 if bundle['seconds']==60 else 256
        x=np.zeros((len(rows),width,441),np.float32);length=[]
        for i,row in enumerate(rows):
            indexes=np.flatnonzero((b.times>=b.times[row]-int(bundle['seconds']*1e9))&(b.times<=b.times[row]))
            n=len(indexes);length.append(n);assert n<=width
            values=(np.asarray(b.values[indexes])-bundle['scaler']['mean'])/bundle['scaler']['std']
            x[i,:n,:438]=np.arcsinh(values)
            x[i,:n,438]=(b.times[row]-b.times[indexes])/1e9/120.
            x[i,:n,439]=b.data.gap_seconds.iloc[indexes].to_numpy()/5.
            x[i,:n,440]=1.
        model=MultiScale() if record['model']=='MultiScale120' else Model()
        model.load_state_dict(bundle['state']);model.eval()
        with torch.inference_mode():p,v=model(torch.from_numpy(x),torch.tensor(length))
        expected=table.iloc[positions]
        probability=p.softmax(1).numpy()
        # Saved inference uses CUDA TF32; independent reconstruction is CPU float32.
        np.testing.assert_allclose(probability,expected[['p_down','p_flat','p_up']],atol=2e-4,rtol=0)
        predicted=v.numpy()*5.;predicted[:,2]=np.maximum(predicted[:,2],0.)
        np.testing.assert_allclose(predicted,expected[['pred_net8_long','pred_net8_short','pred_range8']],atol=2e-3,rtol=0)
        numeric.append(dict(model=path.stem,probability_max_abs=float(np.abs(probability-expected[['p_down','p_flat','p_up']].to_numpy()).max()),
            value_ticks_max_abs=float(np.abs(predicted-expected[['pred_net8_long','pred_net8_short','pred_range8']].to_numpy()).max())))
        prediction_checks+=len(rows)
    tests=(LOG/'tests.log').read_text();assert 'Ran 8 tests' in tests and tests.rstrip().endswith('OK')
    for p in SOURCE.glob('*.py'):compile(p.read_text(),str(p),'exec')
    for p in OUT.rglob('*.json'):
        json.loads(p.read_text(),parse_constant=lambda value:(_ for _ in ()).throw(ValueError(value)))
    images=list(OUT.glob('*.png'));assert len(images)==4
    for p in images:
        with Image.open(p) as im:assert min(im.size)>500 and np.asarray(im.convert('RGB')).std()>10
    docs=list(DOC.glob('*.md'))+list(SOURCE.glob('*.md'))+[OUT/'README.md']
    docs += [WORKSPACE/p for p in ['README.md','01_研究总览/当前研究结论.md','01_研究总览/实验路线与版本关系.md',
        '02_研究文档/README.md','04_实验结果/README.md','05_代码/README.md','06_运行日志/README.md']]
    pending={OUT/'交付核验.json',OUT/'本轮最终清单.json'};links=[]
    for doc in docs:
        for target in re.findall(r'\]\(([^)]+)\)',doc.read_text()):
            if target.startswith(('http://','https://','#')):continue
            p=(doc.parent/target.split('#')[0]).resolve();assert p.exists() or p in pending,(doc,target)
            links.append(p)
    report=(DOC/'第二十四版完整序列与因子离场实验报告.md').read_text()
    for fact in ('481','2,448','−5,900','−6,580','50,083','438','−380','−480','cash','独立'):
        assert fact in report,fact
    dump(OUT/'预测复现数值核验.json',dict(passed=True,reference='Saved CUDA TF32 versus independently reconstructed CPU float32',
        probability_absolute_tolerance=.0002,value_tick_absolute_tolerance=.002,records=numeric))
    dump(OUT/'交付核验.json',dict(passed=True,unit_tests=8,models=9,reconstructed_full_history_predictions=prediction_checks,
        independent_strategy_replays=91,independent_trade_records=trade_count,paired_exit_replays=50,scalar_label_checks=151,
        protected_files=2448,charts=4,local_links=len(links),independent_unseen=False,production_policy='cash'))
    paths=[p for folder in (SOURCE,DOC,OUT,LOG) for p in folder.rglob('*') if p.is_file() and p.name!='本轮最终清单.json' and '__pycache__' not in p.parts]
    manifest={str(p.relative_to(WORKSPACE)):digest(p) for p in sorted(paths)}
    dump(OUT/'本轮最终清单.json',manifest)
    for p,h in manifest.items():assert digest(WORKSPACE/p)==h
    assert all(p.exists() for p in links)
    print(dict(passed=True,archived_files=len(manifest),protected_files=2448,local_links=len(links),prediction_checks=prediction_checks),flush=True)

if __name__=='__main__':main()
