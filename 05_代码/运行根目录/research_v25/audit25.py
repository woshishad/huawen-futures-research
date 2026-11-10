"""Scalar execution, no-future windows, and matched return-policy verification."""
from common25 import *
from run25 import forecast,signals,reference_rank
from audit20 import independent_one,independent_replay
from audit24 import replay as factor_replay
from dataclasses import replace
from model25 import Model,infer,measure
import torch

def main():
    freeze();b,_,_=context();y=pd.read_parquet(OUT/'labels.parquet');books=joblib.load(ROOT/OLD['books_path'])
    tables=[pd.read_csv(OUT/name) for name in ('前日经济参数搜索.csv','最终策略结果.csv','执行压力测试.csv')]
    results=pd.concat(tables,ignore_index=True);trade_checks=0;signal_checks=0
    for r in results.itertuples(index=False):
        f=forecast(r.model,r.phase);s=signals(f,r.horizon,r.buffer,r.profit_gate,'net' if r.mode=='factor' else r.mode,
            reference_rank(r.model,r.horizon) if r.mode=='rank' else None)
        assert len(s)==r.candidates
        # Verify both directional agreement and after-cost value on EVERY accepted signal.
        if r.mode in ('net','factor') and len(s):
            original=f.set_index('ts_ns').loc[s.ts_ns];long=s.pred_long.ge(s.pred_short).to_numpy()
            for side,selected,pname in [('long',long,'p_up'),('short',~long,'p_down')]:
                z=original.loc[selected];assert z[f'ev_{side}{r.horizon}'].gt(r.buffer).all()
                assert z[f'profit_{side}{r.horizon}'].gt(r.profit_gate).all() and z[pname].gt(.4).all()
                assert z[pname].ge(z[['p_up','p_down','p_flat']].max(axis=1)).all();signal_checks+=len(z)
        ex=replace(EX,cooldown=r.cooldown)
        if r.scenario=='latency500ms':ex=replace(ex,latency=.5)
        if r.scenario=='extra_tick':ex=replace(ex,slip_ticks=ex.slip_ticks+1)
        fee=40. if r.scenario=='extra_fee40' else 0.
        actual=pd.read_csv(OUT/'trades'/f'{r.tag}.csv')
        if r.mode=='factor':
            policy=dict(horizon=r.horizon,take=4.,stop=10.,confirm=2.,mode='factor')
            records,audit=factor_replay(s,f,books,policy,ex,fee)
            independent=pd.DataFrame(records)
            if len(independent):independent=independent.rename(columns={'reason':'exit_reason'})
        else:independent,audit=independent_replay(s,books,POLICIES[r.horizon],ex,fee)
        assert audit==read(OUT/'trades'/f'{r.tag}.json'),r.tag
        assert len(independent)==len(actual)==r.trades and audit['unresolved_positions']==0
        cols=['decision_ns','direction','entry_ns','exit_ns','trigger_ns','net_cny','entry_price','exit_price','path_min','path_max','exit_reason']
        if len(actual):pd.testing.assert_frame_equal(actual[cols],independent[cols],check_dtype=False,atol=1e-7,rtol=1e-12)
        np.testing.assert_allclose(actual.net_cny.sum(),r.net_cny);trade_checks+=len(actual)
    label_checks=0
    good=np.flatnonzero(y[[f'net_{k}' for k in TARGETS]].notna().all(axis=1).to_numpy())
    for idx in good[::max(1,len(good)//120)]:
        r=b.data.iloc[idx]
        for h in (60,120):
            for side in SIDES:
                q=independent_one(r,books[r.session_id],side,POLICIES[h]);key=f'{side}{h}'
                assert q['filled'] and q['exit_ns']==y[f'exit_{key}'].iloc[idx]
                np.testing.assert_allclose(q['net_cny']/TICK_VALUE,y[f'net_{key}'].iloc[idx]);label_checks+=1
    # Raw snapshots, not cached matrices, reconstruct historical input boundaries.
    seqchecks=0
    for day in DATES:
        rows=np.flatnonzero(domain(b)&b.data.trade_date.eq(day).to_numpy())
        selected=rows[np.linspace(0,len(rows)-1,5,dtype=int)]
        for seconds in CAPACITY:
            ix,extra,lengths=sequence(b,selected,seconds)
            for row,safe,n,e in zip(selected,ix,lengths,extra):
                expected=np.flatnonzero((b.times>=b.times[row]-seconds*10**9)&(b.times<=b.times[row]))
                np.testing.assert_array_equal(safe[:n],expected)
                assert b.data.factor_block.iloc[safe[:n]].eq(b.data.factor_block.iloc[row]).all()
                assert n==b.data.raw_index.iloc[row]-b.data.raw_index.iloc[safe[0]]+1
                assert (e[n:]==0).all() and np.all(b.times[safe[:n]]<=b.times[row]);seqchecks+=1
    torch.set_num_threads(4);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    checks=[];model_rows=[];side_rows=[];day_rows=[]
    for phase in FOLDS:
        for name in MODELS:
            stem=f'{name}_{phase}';bundle=joblib.load(OUT/'models'/f'{stem}.joblib');record=read(OUT/'models'/f'{stem}.json')
            rows=bundle['training_rows'];inner=bundle['inner_rows'];valid=bundle['inner_validation_rows'];f=forecast(name,phase)
            assert set(b.data.trade_date.iloc[rows])<=set(FOLDS[phase][0])
            assert int(b.times[inner].max())+300*10**9<int(b.times[valid].min())
            latest=y[[f'exit_{k}' for k in TARGETS]+['last_label_ns']].max(axis=1)
            assert latest.iloc[inner].max()<b.times[valid].min() and latest.iloc[rows].max()<bundle['next_ns']
            np.testing.assert_array_equal(bundle['scaler']['fit_rows'],rows)
            assert bundle['features']==FEATURES and domain(b)[rows].all()
            pos=np.linspace(0,len(f)-1,8,dtype=int);pred=infer(bundle,b,f.factor_row.iloc[pos].to_numpy(),device='cpu')
            saved=f.iloc[pos][['p_down','p_flat','p_up']+[f'ev_{k}' for k in TARGETS]+[f'profit_{k}' for k in TARGETS]].to_numpy()
            np.testing.assert_allclose(pred,saved,atol=5e-5,rtol=1e-4)
            checks.append(dict(model=name,phase=phase,predictions=8,max_abs_difference=float(abs(pred-saved).max())))
            for p,h in record['files'].items():assert digest(OUT/p)==h
            met=measure(f,y,bundle['means'],bundle['rates'],bundle['prior'])
            np.testing.assert_allclose(met['economic_score'],record['metrics']['economic_score'])
            model_rows.append({k:v for k,v in record.items() if k not in ('metrics','files')})
            if phase=='final':
                for day,g in f.groupby('trade_date'):
                    m=measure(g,y,bundle['means'],bundle['rates'],bundle['prior']);m.pop('targets');day_rows.append(dict(model=name,day=day,**m))
    resource=pd.DataFrame(model_rows)
    for key in ('last_training_ns','last_label_ns','next_ns'):resource[key]=pd.array([r[key] for r in model_rows],dtype='Int64')
    csv(OUT/'模型资源.csv',resource);csv(OUT/'逐日预测得分.csv',pd.DataFrame(day_rows))
    csv(OUT/'预测复现误差.csv',pd.DataFrame(checks))
    dump(OUT/'audit.json',dict(passed=True,independent_replays=len(results),trade_records=trade_checks,
        positive_value_signal_checks=signal_checks,scalar_policy_labels=label_checks,complete_windows=seqchecks,
        checkpoint_predictions=72,model_bundles=9,independent_unseen=False))
    print('AUDIT',read(OUT/'audit.json'),flush=True)

if __name__=='__main__':main()
