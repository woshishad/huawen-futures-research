"""Fixed-entry attribution, sequence sensitivity, and auditable strategy diagnostics."""
from common24 import *
from run24 import load_scores,signals
from execution24 import resolve
from audit24 import scalar
from model24 import Model
import torch

def main():
    selection=read(OUT/'frozen_selection.json');window=selection['seconds'];books=joblib.load(ROOT/OLD['books_path'])
    obs=load_scores(window,'final');groups={sid:g for sid,g in obs.groupby('session_id',sort=False)}
    bases=[(f'gru{window}','model'),('direction_only','direction_only'),('legacy_rules_direction','legacy_rules_direction')]
    pairs=[];decomposition=[];checks=0
    for name,kind in bases:
        if kind=='model':s=signals(obs,selection['threshold'],selection['volatility'],selection['vol_threshold'])
        else:s=pd.read_parquet(PRIOR/'signals'/f'{kind}_final.parquet')
        indexed=s.set_index('ts_ns',drop=False)
        original=pd.read_csv(OUT/'trades'/f'final_{name}_base60.csv')
        for policy in ('fast60','patient120'):
            values=[]
            for t in original.itertuples(index=False):
                row=indexed.loc[t.decision_ns];arrays=book_arrays(books[t.session_id]);side='long' if t.direction==1 else 'short'
                q=resolve(row,arrays,side,POLICIES[policy],groups[t.session_id]);other=scalar(row,arrays,groups[t.session_id],side,POLICIES[policy])
                assert q['entry_ns']==t.entry_ns and q['exit_ns']==other['exit_ns'] and q['reason']==other['reason']
                np.testing.assert_allclose(q['net_cny'],other['net_cny']);checks+=1;values.append(q['net_cny'])
                pairs.append(dict(entry=name,policy=policy,decision_ns=t.decision_ns,direction=t.direction,base_net=t.net_cny,
                    alternative_net=q['net_cny'],base_exit=t.exit_reason,alternative_exit=q['reason']))
            actual=pd.read_csv(OUT/'trades'/f'final_{name}_{policy}.csv')
            decomposition.append(dict(entry=name,policy=policy,base_trades=len(original),actual_trades=len(actual),base_net=float(original.net_cny.sum()),
                fixed_entries_net=float(sum(values)),actual_net=float(actual.net_cny.sum()),
                exit_change=float(sum(values)-original.net_cny.sum()),entry_risk_change=float(actual.net_cny.sum()-sum(values))))
    csv(OUT/'同入场离场配对.csv',pd.DataFrame(pairs));csv(OUT/'退出和新增交易分解.csv',pd.DataFrame(decomposition))
    results=pd.read_csv(OUT/'最终策略结果.csv');labels=pd.read_parquet(OUT/'labels.parquet').set_index('ts_ns')
    daily=[];sides=[];reasons=[];detail=[];fixed=[]
    for r in results.itertuples(index=False):
        t=pd.read_csv(OUT/'trades'/f'{r.tag}.csv')
        for day in DATES[4:]:
            z=t[t.trade_date.eq(day)];daily.append(dict(tag=r.tag,day=day,trades=len(z),net_cny=float(z.net_cny.sum())))
        for side,sign in [('long',1),('short',-1)]:
            z=t[t.direction.eq(sign)];sides.append(dict(tag=r.tag,side=side,trades=len(z),net_cny=float(z.net_cny.sum()),wins=int(z.net_cny.gt(0).sum())))
        for reason,z in t.groupby('exit_reason'):
            reasons.append(dict(tag=r.tag,reason=reason,trades=len(z),net_cny=float(z.net_cny.sum()),mean_hold=float(z.holding_seconds.mean())))
        for extra in (40.,200.):fixed.append(dict(tag=r.tag,extra_per_trade=extra,net_cny=float(t.net_cny.sum()-extra*len(t))))
        forecast=load_scores(r.seconds,'final').set_index('ts_ns')
        for trade in t.itertuples(index=False):
            y=labels.loc[trade.decision_ns];f=forecast.loc[trade.decision_ns]
            detail.append(dict(tag=r.tag,trade_date=trade.trade_date,decision_ns=trade.decision_ns,direction=trade.direction,
                p_down=f.p_down,p_flat=f.p_flat,p_up=f.p_up,pred_net8_long=f.pred_net8_long,pred_net8_short=f.pred_net8_short,
                actual_delta8=y.delta8,direction_valid=bool(y.resolved),direction_correct=bool(y.direction==(2 if trade.direction==1 else 0)) if y.resolved else None,
                net_cny=trade.net_cny,held_seconds=trade.holding_seconds,exit_reason=trade.exit_reason))
    for name,rows in [('逐日策略结果',daily),('多空策略结果',sides),('离场原因汇总',reasons),('逐笔预测与交易',detail),('固定成交成本冲击',fixed)]:csv(OUT/f'{name}.csv',pd.DataFrame(rows))
    # The original +120 CNY winner is inspected using factors already frozen at its entry.
    frame=pd.read_parquet(WORKSPACE/'04_实验结果/v18_规则模型融合/模型输入.parquet').set_index('ts_ns')
    winners=pd.read_csv(PRIOR/'trades/legacy_rules_direction_hold60_final.csv')
    columns=['v9_momentum_1s_mean_120','day_vwap_offset','v13_trend_cost_180','momentum_1s','ofi1_1s',
        'weighted_imbalance','micro_offset','state_short','trigger_short','gate_short','cat_pred_short','gru_pred_short']
    w=frame.loc[winners.decision_ns,columns].reset_index();w['actual_net']=winners.net_cny.to_numpy();w['held_seconds']=winners.holding_seconds.to_numpy()
    csv(OUT/'历史盈利入场因子.csv',w)
    # Sensitivity only: no labels are used and no strategy parameters are changed.
    torch.set_num_threads(4);b,_,_=context();bundle=joblib.load(OUT/'models'/f'gru{window}_final.joblib')
    rows=obs.factor_row.to_numpy(np.int64)[::max(1,len(obs)//512)][:512]
    model=Model().cuda();model.load_state_dict(bundle['state']);model.eval()
    frames=torch.as_tensor(normalized(b,bundle['scaler']),device='cuda')
    ix,extra,lengths=sequence_index(b,rows,window)
    x,l=tensor_batch(frames,torch.as_tensor(ix,device='cuda'),torch.as_tensor(extra,device='cuda'),torch.as_tensor(lengths),slice(None))
    sensitivity=[]
    with torch.inference_mode():
        base=model(x,l)[0].softmax(1).cpu().numpy()
        for cutoff in (8,30,60):
            xx=x.clone();mask=xx[:,:,-3]*120>cutoff
            xx[:,:,:438]=xx[:,:,:438].masked_fill(mask[:,:,None],0.)
            p=model(xx,l)[0].softmax(1).cpu().numpy()
            sensitivity.append(dict(model=f'GRU{window}',samples=len(rows),historical_features_zeroed_before_seconds=cutoff,
                mean_absolute_probability_change=float(np.abs(p-base).mean()),max_absolute_probability_change=float(np.abs(p-base).max()),
                changed_class=int((p.argmax(1)!=base.argmax(1)).sum())))
    csv(OUT/'长历史依赖诊断.csv',pd.DataFrame(sensitivity))
    a=load_scores(60,'final')[['p_down','p_flat','p_up']].to_numpy();c=load_scores(120,'final')[['p_down','p_flat','p_up']].to_numpy()
    equivalence=dict(mean_probability_difference=float(np.abs(a-c).mean()),max_probability_difference=float(np.abs(a-c).max()),
        changed_class=int((a.argmax(1)!=c.argmax(1)).sum()),samples=len(a),selection_logloss_difference=float(pd.read_csv(OUT/'模型预测得分.csv').query("phase=='2026-06-17'").logloss.diff().iloc[-1]))
    dump(OUT/'窗口差异与配对核验.json',dict(passed=True,paired_replays=checks,window_equivalence=equivalence,
        sensitivity_note='Replacing older normalized features by training-center zeros is an out-of-distribution reliance diagnostic, not a new trained model. Current factors still contain historical rolling statistics.'))
    records=[]
    for path in sorted((OUT/'models').glob('*.json')):
        r=read(path);records.append({k:v for k,v in r.items() if k not in ('metrics','files')})
    csv(OUT/'训练资源与耗时.csv',pd.DataFrame(records))
    print('PAIRED\n'+pd.DataFrame(decomposition).to_string(index=False),flush=True)
    print('HISTORY\n'+pd.DataFrame(sensitivity).to_string(index=False),flush=True)
    print('WINDOWS',equivalence,flush=True)

if __name__=='__main__':main()
