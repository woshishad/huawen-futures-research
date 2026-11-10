"""LSTM/GRU policy return forecasts with long-state readout and economic selection."""
from common25 import *
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence,pad_packed_sequence
from sklearn.metrics import accuracy_score,balanced_accuracy_score,log_loss,roc_auc_score,average_precision_score
import time,gc,resource

class Model(nn.Module):
    def __init__(self,kind,means=None,rates=None,prior=None):
        super().__init__();self.kind=kind
        self.project=nn.Sequential(nn.Linear(441,48),nn.LayerNorm(48),nn.GELU())
        self.temporal=(nn.LSTM if kind=='lstm' else nn.GRU)(48,48,batch_first=True)
        self.readout=nn.Sequential(nn.Linear(240,48),nn.LayerNorm(48),nn.GELU())
        self.direction=nn.Linear(48,3);self.net=nn.Linear(48,4);self.profit=nn.Linear(48,4)
        if kind=='lstm':
            # Positive total forget-gate bias encourages retention at initialization.
            with torch.no_grad():self.temporal.bias_ih_l0[48:96].fill_(1.)
        if means is not None:
            nn.init.zeros_(self.net.weight)
            with torch.no_grad():self.net.bias.copy_(torch.as_tensor(means/10.,dtype=torch.float32))
        if rates is not None:
            with torch.no_grad():self.profit.bias.copy_(torch.as_tensor(np.log(rates/(1-rates)),dtype=torch.float32))
        if prior is not None:
            with torch.no_grad():self.direction.bias.copy_(torch.as_tensor(np.log(prior),dtype=torch.float32))
    def forward(self,x,lengths):
        z=self.project(x);packed=pack_padded_sequence(z,lengths.cpu(),batch_first=True,enforce_sorted=False)
        output,state=self.temporal(packed);seq,_=pad_packed_sequence(output,batch_first=True,total_length=x.shape[1])
        last=state[0][-1] if self.kind=='lstm' else state[-1];parts=[last]
        age=x[:,:,-3]*300.;present=x[:,:,-1]>0
        for lo,hi in ((-1.,8.),(8.,60.),(60.,120.),(120.,300.001)):
            mask=(age>lo)&(age<=hi)&present
            parts.append((seq*mask[:,:,None]).sum(1)/mask.sum(1).clamp(min=1)[:,None])
        h=self.readout(torch.cat(parts,1));return self.direction(h),self.net(h),self.profit(h)

def constants(b,y,rows):
    w=day_weights(b.data.iloc[rows]);net=y.iloc[rows][[f'net_{k}' for k in TARGETS]].to_numpy(float)
    means=np.average(net,weights=w,axis=0);rates=np.clip(np.average(net>0,weights=w,axis=0),1e-5,1-1e-5)
    prior=np.bincount(y.direction.iloc[rows].to_numpy(int),weights=w,minlength=3)/w.sum()
    return means,rates,prior

def measure(scores,y,means,rates,prior):
    labels=y.set_index('ts_ns').loc[scores.ts_ns];valid=eligible(scores).to_numpy()&labels.resolved.to_numpy(bool)
    truth=labels.direction.to_numpy()[valid].astype(int);p=scores[['p_down','p_flat','p_up']].to_numpy()[valid]
    result=dict(direction_rows=int(valid.sum()),accuracy=accuracy_score(truth,p.argmax(1)),balanced_accuracy=balanced_accuracy_score(truth,p.argmax(1)),
        logloss=log_loss(truth,p,labels=[0,1,2]),prior_logloss=log_loss(truth,np.tile(prior,(len(truth),1)),labels=[0,1,2]))
    details=[]
    for j,key in enumerate(TARGETS):
        known=eligible(scores).to_numpy()&np.isfinite(labels[f'net_{key}'].to_numpy(float))
        actual=labels[f'net_{key}'].to_numpy(float)[known];pred=scores[f'ev_{key}'].to_numpy()[known];prob=scores[f'profit_{key}'].to_numpy()[known]
        event=actual>0;mse=float(np.mean((pred-actual)**2));baseline=float(np.mean((means[j]-actual)**2))
        ce=log_loss(event,prob,labels=[False,True]);basece=log_loss(event,np.full(len(actual),rates[j]),labels=[False,True])
        selected=pred>0
        details.append(dict(target=key,rows=len(actual),rmse=np.sqrt(mse),constant_rmse=np.sqrt(baseline),mae=float(abs(pred-actual).mean()),
            r2_vs_train_constant=1-mse/baseline,profit_rate=float(event.mean()),profit_auc=roc_auc_score(event,prob),
            profit_ap=average_precision_score(event,prob),profit_brier=float(np.mean((prob-event)**2)),profit_logloss=ce,
            constant_profit_logloss=basece,positive_predictions=int(selected.sum()),max_ev=float(pred.max()),
            positive_ev_mean_realized=float(actual[selected].mean()) if selected.any() else None,
            positive_ev_profit_rate=float(event[selected].mean()) if selected.any() else None,
            value_ratio=mse/baseline,probability_ratio=ce/basece))
    result['economic_score']=float(np.mean([d['value_ratio']+.25*d['probability_ratio'] for d in details])+.25*result['logloss']/result['prior_logloss'])
    result['targets']=details;return result

def fit(b,y,rows,valid,kind,seconds,epochs,phase):
    torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    means,rates,prior=constants(b,y,rows);scaler=fit_scaler(b,rows)
    frames=torch.as_tensor(normalized(b,scaler),device='cuda');joined=np.r_[rows,valid] if valid is not None else rows
    ix,ex,l=sequence(b,joined,seconds);indexes=torch.as_tensor(ix,device='cuda');extras=torch.as_tensor(ex,device='cuda');lengths=torch.as_tensor(l)
    target=torch.as_tensor(y.iloc[joined][[f'net_{k}' for k in TARGETS]].to_numpy(np.float32)/10.,device='cuda')
    direction=torch.as_tensor(y.direction.iloc[joined].to_numpy(np.int64),device='cuda');weights=torch.as_tensor(day_weights(b.data.iloc[rows]),device='cuda',dtype=torch.float32)
    model=Model(kind,means,rates,prior).cuda();opt=torch.optim.AdamW(model.parameters(),lr=NEURAL['learning_rate'],weight_decay=NEURAL['weight_decay'])
    batch=NEURAL['batch'];best=float('inf');chosen=1;stale=0;history=[]
    if valid is not None:
        actual=y.iloc[valid][[f'net_{k}' for k in TARGETS]].to_numpy()/10.
        denominator=np.mean((actual-means/10.)**2,axis=0)
        event=actual>0;baseline_bce=-(event*np.log(rates)+(1-event)*np.log(1-rates)).mean(axis=0)
        baseline_ce=-np.log(prior[y.direction.iloc[valid].to_numpy(int)]).mean()
    for epoch in range(1,epochs+1):
        start=time.monotonic();model.train();total=0.
        for j in range(0,len(rows),batch):
            s=slice(j,min(j+batch,len(rows)));x,l=tensor_batch(frames,indexes,extras,lengths,s)
            opt.zero_grad(set_to_none=True);p,net,event=model(x,l)
            loss=nn.functional.mse_loss(net,target[s],reduction='none').mean(1)
            loss+=.25*nn.functional.binary_cross_entropy_with_logits(event,(target[s]>0).float(),reduction='none').mean(1)
            loss+=.25*nn.functional.cross_entropy(p,direction[s],reduction='none')
            loss=(loss*weights[s]).mean();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step();total+=float(loss.detach())*len(x)
        score=None
        if valid is not None:
            model.eval();squared=np.zeros(4);bce=np.zeros(4);ce=0.
            with torch.inference_mode():
                for j in range(len(rows),len(joined),batch):
                    s=slice(j,min(j+batch,len(joined)));x,l=tensor_batch(frames,indexes,extras,lengths,s);p,net,event=model(x,l)
                    squared+=((net-target[s])**2).sum(0).cpu().numpy()
                    bce+=nn.functional.binary_cross_entropy_with_logits(event,(target[s]>0).float(),reduction='none').sum(0).cpu().numpy()
                    ce+=float(nn.functional.cross_entropy(p,direction[s],reduction='sum'))
            score=float(np.mean(squared/len(valid)/denominator+.25*bce/len(valid)/baseline_bce)+.25*ce/len(valid)/baseline_ce)
            if score<best-1e-5:best,chosen,stale=score,epoch,0
            else:stale+=1
        record=dict(epoch=epoch,train_loss=total/len(rows),validation_economic_score=score,seconds=time.monotonic()-start)
        history.append(record);print('GPU',kind,seconds,phase,'select' if valid is not None else 'refit',record,flush=True)
        if valid is not None and stale>=NEURAL['patience']:break
    bundle=dict(state={k:v.detach().cpu() for k,v in model.state_dict().items()},scaler=scaler,history=history,
        means=means,rates=rates,prior=prior,parameters=sum(p.numel() for p in model.parameters()))
    del frames,indexes,extras,target,model,opt,weights;gc.collect();torch.cuda.empty_cache();return bundle,chosen

def infer(bundle,b,rows,device='cuda'):
    model=Model(bundle['kind']).to(device);model.load_state_dict(bundle['state']);model.eval()
    frames=torch.as_tensor(normalized(b,bundle['scaler']),device=device);parts=[]
    with torch.inference_mode():
        for j in range(0,len(rows),NEURAL['batch']):
            ix,ex,l=sequence(b,rows[j:j+NEURAL['batch']],bundle['seconds'])
            x,l=tensor_batch(frames,torch.as_tensor(ix,device=device),torch.as_tensor(ex,device=device),torch.as_tensor(l),slice(None))
            p,net,event=model(x,l);parts.append(torch.cat([p.softmax(1),net*10,event.sigmoid()],1).cpu().numpy())
    del frames,model;torch.cuda.empty_cache();return np.concatenate(parts)

def train(name,phase):
    freeze();stem=f'{name}_{phase}';checkpoint=OUT/'models'/f'{stem}.json'
    if checkpoint.exists():
        r=read(checkpoint);assert r['plan_hash']==digest(OUT/'plan.json')
        for p,h in r['files'].items():assert digest(OUT/p)==h
        return r
    assert torch.cuda.is_available();torch.set_num_threads(4);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.cuda.reset_peak_memory_stats()
    started=time.monotonic();b,_,_=context();y=pd.read_parquet(OUT/'labels.parquet');days,test_days=FOLDS[phase]
    test=np.flatnonzero(domain(b)&b.data.trade_date.isin(test_days).to_numpy());cut=int(b.times[test].min())
    last=y[[f'exit_{k}' for k in TARGETS]+['last_label_ns']].max(axis=1).to_numpy(np.int64)
    mask=domain(b)&b.data.trade_date.isin(days).to_numpy()&eligible(b.data).to_numpy()&y.resolved.to_numpy(bool)
    mask &= y[[f'net_{k}' for k in TARGETS]].notna().all(axis=1).to_numpy()&(last<cut)&(b.times+120_100_000_000<cut)
    anchors=b.data.loc[mask,['ts_ns','session_id']].copy();anchors['second']=anchors.ts_ns//(NEURAL['anchor_seconds']*10**9)
    rows=anchors.drop_duplicates(['session_id','second']).index.to_numpy();split=int(len(rows)*.8);valid=rows[split:];inner=rows[:split]
    boundary=int(b.times[valid[0]]);inner=inner[(b.times[inner]+300*10**9<boundary)&(last[inner]<boundary)]
    kind,seconds=MODELS[name];early,epochs=fit(b,y,inner,valid,kind,seconds,NEURAL['epochs'],phase)
    bundle,_=fit(b,y,rows,None,kind,seconds,epochs,phase)
    bundle.update(kind=kind,seconds=seconds,features=FEATURES,targets=TARGETS,training_rows=rows,inner_rows=inner,inner_validation_rows=valid,
        next_ns=cut,epochs=epochs,early_history=early['history'])
    values=infer(bundle,b,test);scores=b.data.iloc[test][META].copy().reset_index(drop=True)
    scores[['p_down','p_flat','p_up']+[f'ev_{k}' for k in TARGETS]+[f'profit_{k}' for k in TARGETS]]=values
    scores['factor_row']=test
    for factor in EXIT_FACTORS:scores[factor]=np.asarray(b.values[test,FEATURES.index(factor)])
    scores.to_parquet(OUT/'predictions'/f'{stem}.parquet',index=False);joblib.dump(bundle,OUT/'models'/f'{stem}.joblib')
    record=dict(model=name,phase=phase,seconds=seconds,epochs=epochs,parameters=bundle['parameters'],training_rows=len(rows),prediction_rows=len(test),
        last_training_ns=int(b.times[rows].max()),last_label_ns=int(last[rows].max()),next_ns=cut,elapsed_seconds=time.monotonic()-started,
        gpu_peak_gib=torch.cuda.max_memory_allocated()/1024**3,rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
        metrics=measure(scores,y,bundle['means'],bundle['rates'],bundle['prior']),plan_hash=digest(OUT/'plan.json'),
        files={f'{folder}/{stem}.{ext}':digest(OUT/folder/f'{stem}.{ext}') for folder,ext in [('models','joblib'),('predictions','parquet')]})
    assert record['last_label_ns']<cut;dump(checkpoint,record);print('TRAIN COMPLETE',record,flush=True);return record
