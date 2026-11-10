"""Net-value tails, matched prior models, long-history dependence and economics."""
from common25 import *
from run25 import forecast,signals
from model25 import Model
from sklearn.metrics import accuracy_score,log_loss
import torch

def main():
    b,_,_=context();labels=pd.read_parquet(OUT/'labels.parquet').set_index('ts_ns')
    selection=read(OUT/'frozen_selection.json');modelname=selection['model']
    allscores=[];tails=[];calibration=[];counter=[]
    for name in MODELS:
        bundle=joblib.load(OUT/'models'/f'{name}_final.joblib');f=forecast(name,'final');lab=labels.loc[f.ts_ns]
        reference=forecast(name,DATES[3]);reference=reference[eligible(reference)].copy();reference['second']=reference.ts_ns//10**9
        reference=reference.drop_duplicates(['session_id','second'])
        for k in TARGETS:
            valid=eligible(f).to_numpy()&lab[f'net_{k}'].notna().to_numpy()
            p=f[f'ev_{k}'].to_numpy()[valid];y=lab[f'net_{k}'].to_numpy()[valid];pr=f[f'profit_{k}'].to_numpy()[valid]
            cutoff=float(reference[f'ev_{k}'].quantile(.99));top=p>cutoff
            tails.append(dict(model=name,target=k,rows=len(y),actual_profitable=int((y>0).sum()),actual_profit_rate=float((y>0).mean()),
                predicted_positive=int((p>0).sum()),ev_min=float(p.min()),ev_mean=float(p.mean()),ev_max=float(p.max()),ev_std=float(p.std()),
                historical_q99=cutoff,tail_rows=int(top.sum()),tail_mean_net=float(y[top].mean()) if top.any() else None,
                tail_profit_rate=float((y[top]>0).mean()) if top.any() else None,profit_probability_max=float(pr.max())))
            edges=np.unique(np.quantile(reference[f'ev_{k}'],np.linspace(0,1,6)))
            bins=np.searchsorted(edges[1:-1],p,side='right')
            for group in np.unique(bins):
                ix=bins==group;calibration.append(dict(model=name,target=k,historical_quantile_bin=int(group),rows=int(ix.sum()),
                    predicted_net=float(p[ix].mean()),actual_net=float(y[ix].mean()),predicted_profit=float(pr[ix].mean()),actual_profit=float((y[ix]>0).mean())))
            train=labels.loc[b.times[bundle['training_rows']],f'net_{k}'].to_numpy(float)
            gain=float(train[train>0].mean());loss=float(-train[train<=0].mean())
            counter.append(dict(model=name,target=k,training_mean_gain=gain,training_mean_loss=loss,
                descriptive_break_even_win_rate=loss/(gain+loss),predicted_probability_max=float(pr.max()),
                caveat='Historical conditional payouts only; not assumed constant for all current states'))
        for phase in (DATES[2],DATES[3],'final'):
            r=read(OUT/'models'/f'{name}_{phase}.json')
            for stage in ('early_history','history'):
                saved=joblib.load(OUT/'models'/f'{name}_{phase}.joblib')
                allscores.extend(dict(model=name,phase=phase,stage=stage,**h) for h in saved[stage])
    csv(OUT/'净收益尾部与覆盖.csv',pd.DataFrame(tails));csv(OUT/'收益与概率分箱.csv',pd.DataFrame(calibration))
    csv(OUT/'盈亏平衡概率诊断.csv',pd.DataFrame(counter));csv(OUT/'训练验证曲线.csv',pd.DataFrame(allscores))
    # Earlier models are scored on this run's exact complete300s and valid8s domain.
    index=forecast('lstm300','final').ts_ns
    comparison=[]
    old=[('v21_current_tree',WORKSPACE/'04_实验结果/v21_方向波动联合过滤/predictions/direction_final.parquet'),
        ('v24_gru120',PRIOR/'predictions/gru120_final.parquet'),('v24_multiscale120',PRIOR/'predictions/multiscale120_final.parquet')]
    old += [(name,OUT/'predictions'/f'{name}_final.parquet') for name in MODELS]
    lab=labels.loc[index];valid=lab.resolved.to_numpy(bool)&eligible(forecast('lstm300','final')).to_numpy()
    y=lab.direction.to_numpy()[valid].astype(int)
    for name,path in old:
        p=pd.read_parquet(path).set_index('ts_ns').loc[index,['p_down','p_flat','p_up']].to_numpy()[valid]
        comparison.append(dict(model=name,samples=len(y),accuracy=accuracy_score(y,p.argmax(1)),logloss=log_loss(y,p,labels=[0,1,2])))
    csv(OUT/'相同样本域方向对照.csv',pd.DataFrame(comparison))
    # Replacing old normalized snapshots by train-center values is a sensitivity check.
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    bundle=joblib.load(OUT/'models/lstm300_final.joblib');f=forecast('lstm300','final')
    rows=f.factor_row.to_numpy()[::max(1,len(f)//384)][:384]
    frames=torch.as_tensor(normalized(b,bundle['scaler']),device='cuda');model=Model('lstm').cuda();model.load_state_dict(bundle['state']);model.eval()
    sensitivity=[]
    for cutoff in (8,60,120):
        diffs=[];evdiff=[];decisions=0
        with torch.inference_mode():
            for start in range(0,len(rows),128):
                ix,ex,l=sequence(b,rows[start:start+128],300)
                x,l=tensor_batch(frames,torch.as_tensor(ix,device='cuda'),torch.as_tensor(ex,device='cuda'),torch.as_tensor(l),slice(None))
                p,v,_=model(x,l);base=p.softmax(1);other=x.clone();mask=other[:,:,-3]*300>cutoff
                other[:,:,:438]=other[:,:,:438].masked_fill(mask[:,:,None],0.);p2,v2,_=model(other,l);changed=p2.softmax(1)
                diffs.append(abs(base-changed).cpu().numpy());evdiff.append((abs(v-v2)*10).cpu().numpy());decisions+=int((base.argmax(1)!=changed.argmax(1)).sum())
        sensitivity.append(dict(model='lstm300',samples=len(rows),zero_features_older_than_seconds=cutoff,
            mean_probability_change=float(np.concatenate(diffs).mean()),mean_net_ticks_change=float(np.concatenate(evdiff).mean()),changed_class=decisions))
    csv(OUT/'长历史依赖诊断.csv',pd.DataFrame(sensitivity))
    results=pd.read_csv(OUT/'最终策略结果.csv');daily=[];sides=[];reasons=[];fixed=[];detail=[]
    for r in results.itertuples(index=False):
        t=pd.read_csv(OUT/'trades'/f'{r.tag}.csv');scores=forecast(r.model,'final').set_index('ts_ns')
        for day in DATES[4:]:
            z=t[t.trade_date.eq(day)];daily.append(dict(tag=r.tag,day=day,trades=len(z),net_cny=float(z.net_cny.sum())))
        for side,sign in [('long',1),('short',-1)]:
            z=t[t.direction.eq(sign)];sides.append(dict(tag=r.tag,side=side,trades=len(z),net_cny=float(z.net_cny.sum()),wins=int(z.net_cny.gt(0).sum())))
        for why,z in t.groupby('exit_reason'):reasons.append(dict(tag=r.tag,reason=why,trades=len(z),net_cny=float(z.net_cny.sum()),mean_holding=float(z.holding_seconds.mean())))
        for extra in (40.,200.):fixed.append(dict(tag=r.tag,extra_per_trade=extra,frozen_fill_net=float(t.net_cny.sum()-extra*len(t))))
        for trade in t.itertuples(index=False):
            side='long' if trade.direction==1 else 'short';p=scores.loc[trade.decision_ns];lab=labels.loc[trade.decision_ns]
            detail.append(dict(tag=r.tag,decision_ns=trade.decision_ns,trade_date=trade.trade_date,direction=trade.direction,
                probability=p.p_up if side=='long' else p.p_down,predicted_net=p[f'ev_{side}{r.horizon}'],
                predicted_profit=p[f'profit_{side}{r.horizon}'],actual_net=trade.net_cny,holding=trade.holding_seconds,
                direction_label_valid=bool(lab.resolved),direction_correct=bool(lab.direction==(2 if side=='long' else 0)) if lab.resolved else None,
                exit_reason=trade.exit_reason))
    for name,records in [('逐日策略结果',daily),('多空策略结果',sides),('离场原因',reasons),('固定成交成本冲击',fixed),('逐笔预测与成交',detail)]:
        csv(OUT/f'{name}.csv',pd.DataFrame(records))
    print('MATCHED DIRECTION\n'+pd.DataFrame(comparison).to_string(index=False),flush=True)
    print('HISTORY\n'+pd.DataFrame(sensitivity).to_string(index=False),flush=True)
    print('NET TAILS\n'+pd.DataFrame(tails).to_string(index=False),flush=True)

if __name__=='__main__':main()
