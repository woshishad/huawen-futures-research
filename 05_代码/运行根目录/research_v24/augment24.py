"""Descriptive full-history reliance and frozen-rule/new-model fusion controls."""
from common24 import *
from model24 import Model as GRU
from multiscale24 import MultiScale
from execution24 import simulate
from audit24 import replay
import torch

def main():
    plan=dict(experiment='Additional rule fusion diagnostic',independent_unseen=False,
        design='Keep old v20 stack_rules_positive scores and preferred side; replace old tree direction confirmation by new sequence class winner and its June18-selected confidence threshold. Same chosen volatility gate. Evaluate base60 and each model selected policy on June18/final; no retuning on final.',
        code_hash=digest(Path(__file__)),parent_hash=digest(OUT/'multiscale_plan.json'))
    path=OUT/'fusion_plan.json'
    if path.exists():assert read(path)==plan
    else:dump(path,plan)
    books=joblib.load(ROOT/OLD['books_path']);records=[];checks=0
    for model,stem,settings in [('GRU120','gru120',read(OUT/'frozen_selection.json')),
            ('MultiScale120','multiscale120',read(OUT/'multiscale_selection.json'))]:
        for phase in (DATES[3],'final'):
            f=pd.read_parquet(OUT/'predictions'/f'{stem}_{phase}.parquet')
            source=pd.read_parquet(WORKSPACE/'04_实验结果/v20_短标签长持仓/signals'/f'stack_rules_positive_{phase}.parquet').set_index('ts_ns').loc[f.ts_ns].reset_index()
            assert source.ts_ns.equals(f.ts_ns)
            s=source[META+['pred_long','pred_short']].copy();chosen=s.pred_long.ge(s.pred_short).to_numpy()
            winner=f[['p_down','p_flat','p_up']].to_numpy().argmax(1)
            vol=f.pred_range8.ge(settings['vol_threshold']).to_numpy() if settings['volatility'] else np.ones(len(f),bool)
            for side,allowed,p in [('long',chosen&(winner==2),f.p_up),('short',~chosen&(winner==0),f.p_down)]:
                s[f'pred_{side}']=np.where(allowed&vol&p.gt(settings['threshold']).to_numpy(),s[f'pred_{side}'],-1.)
            s=s[eligible(s)&s[['pred_long','pred_short']].max(axis=1).gt(0)]
            for policy in dict.fromkeys(['base60',settings['policy']]):
                tag=f'fusion_{stem}_{policy}_{phase}'
                t,a=simulate(s,POLICIES[policy],books,f);other,a2=replay(s,f,books,POLICIES[policy],EX,0.)
                assert a==a2 and len(t)==len(other)
                for actual,expected in zip(t.itertuples(index=False),other):
                    assert (actual.entry_ns,actual.exit_ns,actual.net_cny,actual.exit_reason)==(expected['entry_ns'],expected['exit_ns'],expected['net_cny'],expected['reason']);checks+=1
                csv(OUT/'trades'/f'{tag}.csv',t);dump(OUT/'trades'/f'{tag}.json',a)
                records.append(dict(model=model,phase=phase,policy=policy,tag=tag,candidates=len(s),**statistics(t,a)))
    csv(OUT/'旧规则与新序列融合.csv',pd.DataFrame(records))
    # Verify actual dependence on older input snapshots in the explicit pooling model.
    torch.set_num_threads(4);b,_,_=context();bundle=joblib.load(OUT/'models/multiscale120_final.joblib')
    f=pd.read_parquet(OUT/'predictions/multiscale120_final.parquet');rows=f.factor_row.to_numpy()[::max(1,len(f)//512)][:512]
    model=MultiScale().cuda();model.load_state_dict(bundle['state']);model.eval()
    frames=torch.as_tensor(normalized(b,bundle['scaler']),device='cuda');ix,extra,l=sequence_index(b,rows,120)
    x,l=tensor_batch(frames,torch.as_tensor(ix,device='cuda'),torch.as_tensor(extra,device='cuda'),torch.as_tensor(l),slice(None))
    reliance=[]
    with torch.inference_mode():
        base=model(x,l)[0].softmax(1).cpu().numpy()
        for cutoff in (8,30,60):
            xx=x.clone();mask=xx[:,:,-3]*120>cutoff;xx[:,:,:438]=xx[:,:,:438].masked_fill(mask[:,:,None],0.)
            p=model(xx,l)[0].softmax(1).cpu().numpy()
            reliance.append(dict(model='MultiScale120',samples=len(rows),historical_features_zeroed_before_seconds=cutoff,
                mean_absolute_probability_change=float(np.abs(p-base).mean()),max_absolute_probability_change=float(np.abs(p-base).max()),
                changed_class=int((p.argmax(1)!=base.argmax(1)).sum())))
    csv(OUT/'多尺度历史依赖诊断.csv',pd.DataFrame(reliance))
    # Check checkpoints use identical time-forward domains and save complete model metrics.
    metrics=pd.concat([pd.read_csv(OUT/'模型预测得分.csv'),pd.read_csv(OUT/'多尺度模型预测得分.csv')],ignore_index=True)
    csv(OUT/'全部模型得分.csv',metrics)
    resources=[]
    for path in sorted((OUT/'models').glob('*.json')):
        r=read(path);resources.append({k:v for k,v in r.items() if k not in ('files','metrics')})
        if r['model']=='MultiScale120':
            bundle=joblib.load(OUT/'models'/path.with_suffix('.joblib').name)
            gru=joblib.load(OUT/'models'/f"gru120_{r['phase']}.joblib")
            for name in ('training_rows','inner_rows','inner_validation_rows'):np.testing.assert_array_equal(bundle[name],gru[name])
            assert r['last_label_ns']<r['next_ns'];assert bundle['features']==FEATURES
            for name,h in r['files'].items():assert digest(OUT/name)==h
    csv(OUT/'全部模型资源.csv',pd.DataFrame(resources))
    daily=[];sides=[];reasons=[]
    result=pd.read_csv(OUT/'多尺度最终策略结果.csv')
    for r in result.itertuples(index=False):
        t=pd.read_csv(OUT/'trades'/f'{r.tag}.csv')
        for day in DATES[4:]:
            z=t[t.trade_date.eq(day)];daily.append(dict(tag=r.tag,day=day,trades=len(z),net_cny=float(z.net_cny.sum())))
        for sign,side in [(1,'long'),(-1,'short')]:
            z=t[t.direction.eq(sign)];sides.append(dict(tag=r.tag,side=side,trades=len(z),net_cny=float(z.net_cny.sum()),wins=int(z.net_cny.gt(0).sum())))
        for why,z in t.groupby('exit_reason'):reasons.append(dict(tag=r.tag,reason=why,trades=len(z),net_cny=float(z.net_cny.sum()),mean_hold=float(z.holding_seconds.mean())))
    for name,rows in [('多尺度逐日结果',daily),('多尺度多空结果',sides),('多尺度退出汇总',reasons)]:csv(OUT/f'{name}.csv',pd.DataFrame(rows))
    dump(OUT/'fusion_audit.json',dict(passed=True,independent_replays=len(records),independent_trade_records=checks,
        additional_model_bundles_verified=3,independent_unseen=False))
    print('FUSION\n'+pd.DataFrame(records).to_string(index=False),flush=True)
    print('RELIANCE\n'+pd.DataFrame(reliance).to_string(index=False),flush=True)

if __name__=='__main__':main()
