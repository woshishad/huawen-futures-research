"""Multitask GRU on every complete feature snapshot in a trailing time window."""
from common24 import *
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss, roc_auc_score, mean_absolute_error
import time, gc, resource

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.Sequential(nn.Linear(441,32),nn.LayerNorm(32),nn.GELU())
        self.temporal=nn.GRU(32,32,batch_first=True)
        self.direction=nn.Linear(32,3)
        self.value=nn.Linear(32,3)
    def forward(self,x,lengths):
        h=self.temporal(pack_padded_sequence(self.project(x),lengths.cpu(),batch_first=True,enforce_sorted=False))[1][-1]
        return self.direction(h),self.value(h)

def fit(b,labels,rows,validation,seconds,epochs,phase):
    torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    scaler=fit_scaler(b,rows)
    frames=torch.as_tensor(normalized(b,scaler),device='cuda')
    joined=np.r_[rows,validation] if validation is not None else rows
    ix,extras,lengths=sequence_index(b,joined,seconds)
    indexes=torch.as_tensor(ix,device='cuda');extras=torch.as_tensor(extras,device='cuda');lengths=torch.as_tensor(lengths)
    truth=torch.as_tensor(labels.direction.iloc[joined].to_numpy(np.int64),device='cuda')
    targets=torch.as_tensor(labels.iloc[joined][['net8_long','net8_short','range8']].to_numpy(np.float32)/5.,device='cuda')
    weights=torch.as_tensor(day_weights(b.data.iloc[rows]),device='cuda',dtype=torch.float32)
    model=Model().cuda();opt=torch.optim.AdamW(model.parameters(),lr=NEURAL['learning_rate'],weight_decay=NEURAL['weight_decay'])
    best,chosen,stale=float('inf'),1,0;history=[];batch=NEURAL['batch']
    for epoch in range(1,epochs+1):
        start=time.monotonic();model.train();total=0.
        for start_row in range(0,len(rows),batch):
            s=slice(start_row,min(start_row+batch,len(rows)))
            x,l=tensor_batch(frames,indexes,extras,lengths,s)
            opt.zero_grad(set_to_none=True);p,v=model(x,l)
            ce=nn.functional.cross_entropy(p,truth[s],reduction='none')
            hub=nn.functional.smooth_l1_loss(v,targets[s],reduction='none')
            loss=((ce+.05*hub[:,:2].mean(1)+.05*hub[:,2])*weights[s]).mean()
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
            total+=float(loss.detach())*len(x)
        metric=None
        if validation is not None:
            model.eval();value=0.
            with torch.inference_mode():
                for j in range(len(rows),len(joined),batch):
                    s=slice(j,min(j+batch,len(joined)));x,l=tensor_batch(frames,indexes,extras,lengths,s)
                    p,_=model(x,l);value+=float(nn.functional.cross_entropy(p,truth[s],reduction='sum'))
            metric=value/len(validation)
            if metric<best-1e-6:best,chosen,stale=metric,epoch,0
            else:stale+=1
        record=dict(epoch=epoch,train_loss=total/len(rows),validation_logloss=metric,seconds=time.monotonic()-start)
        history.append(record);print('GPU',phase,seconds,'select' if validation is not None else 'refit',record,flush=True)
        if validation is not None and stale>=NEURAL['patience']:break
    bundle=dict(state={k:v.detach().cpu() for k,v in model.state_dict().items()},scaler=scaler,history=history,
        parameters=sum(p.numel() for p in model.parameters()))
    del frames,indexes,extras,truth,targets,weights,model,opt
    gc.collect();torch.cuda.empty_cache()
    return bundle,chosen

def infer(bundle,b,rows):
    model=Model().cuda();model.load_state_dict(bundle['state']);model.eval()
    frames=torch.as_tensor(normalized(b,bundle['scaler']),device='cuda');parts=[]
    with torch.inference_mode():
        for j in range(0,len(rows),NEURAL['batch']):
            ix,extra,l=sequence_index(b,rows[j:j+NEURAL['batch']],bundle['seconds'])
            x,l=tensor_batch(frames,torch.as_tensor(ix,device='cuda'),torch.as_tensor(extra,device='cuda'),torch.as_tensor(l),slice(None))
            p,v=model(x,l);parts.append(torch.cat([p.softmax(1),v*5.],1).cpu().numpy())
    del model,frames;torch.cuda.empty_cache()
    return np.concatenate(parts)

def metrics(scores,labels,prior,means):
    y=labels.set_index('ts_ns').loc[scores.ts_ns]
    mask=eligible(scores).to_numpy()&y.resolved.to_numpy(bool)
    yy=y.direction.to_numpy()[mask].astype(int);p=scores[['p_down','p_flat','p_up']].to_numpy()[mask]
    result=dict(rows=int(mask.sum()),accuracy=accuracy_score(yy,p.argmax(1)),balanced_accuracy=balanced_accuracy_score(yy,p.argmax(1)),
        macro_f1=f1_score(yy,p.argmax(1),average='macro',zero_division=0),logloss=log_loss(yy,p,labels=[0,1,2]),
        prior_logloss=log_loss(yy,np.tile(prior,(len(yy),1)),labels=[0,1,2]),
        majority_accuracy=float(np.bincount(yy,minlength=3).max()/len(yy)),
        brier=float(np.mean(np.sum((p-np.eye(3)[yy])**2,axis=1))))
    for i,name in ((0,'down'),(2,'up')):result[f'auc_{name}']=roc_auc_score(yy==i,p[:,i])
    for k,name in enumerate(['net8_long','net8_short','range8']):
        valid=mask&np.isfinite(y[name].to_numpy(float));target=y[name].to_numpy(float)[valid];pred=scores[f'pred_{name}'].to_numpy()[valid]
        result[f'{name}_rows']=int(valid.sum());result[f'{name}_mae']=mean_absolute_error(target,pred)
        result[f'{name}_constant_mae']=mean_absolute_error(target,np.full(len(target),means[k]))
        if name!='range8':
            result[f'{name}_positive_rate']=float(np.mean(target>0))
            result[f'{name}_profit_auc']=roc_auc_score(target>0,pred)
    return result

def train(seconds,phase):
    freeze();stem=f'gru{seconds}_{phase}';record_path=OUT/'models'/f'{stem}.json'
    if record_path.exists():
        r=read(record_path)
        assert r['plan_hash']==digest(OUT/'plan.json')
        for name,h in r['files'].items():assert digest(OUT/name)==h
        return r
    torch.set_num_threads(4);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True;assert torch.cuda.is_available();torch.cuda.reset_peak_memory_stats()
    start=time.monotonic();b,_,ready=context();labels=pd.read_parquet(OUT/'labels.parquet')
    days,test_days=FOLDS[phase];test=np.flatnonzero(b.data.trade_date.isin(test_days).to_numpy()&ready)
    boundary=int(b.times[test].min())
    mask=b.data.trade_date.isin(days).to_numpy()&ready&eligible(b.data).to_numpy()&labels.resolved.to_numpy(bool)
    mask &= labels[['net8_long','net8_short']].notna().all(axis=1).to_numpy()
    mask &= (b.times+10_000_000_000<boundary)&(labels.last_label_ns.to_numpy(np.int64)<boundary)&(labels.net_exit_ns.to_numpy()<boundary)
    a=b.data.loc[mask,['session_id','ts_ns']].copy();a['bucket']=a.ts_ns//int(NEURAL['anchor_seconds']*1e9)
    rows=a.drop_duplicates(['session_id','bucket']).index.to_numpy();split=int(len(rows)*.8);valid=rows[split:];cut=int(b.times[valid[0]])
    inner=rows[:split];inner=inner[(b.times[inner]+120_000_000_000<cut)&(labels.last_label_ns.iloc[inner].to_numpy()<cut)&(labels.net_exit_ns.iloc[inner].to_numpy()<cut)]
    early,epochs=fit(b,labels,inner,valid,seconds,NEURAL['epochs'],phase)
    bundle,_=fit(b,labels,rows,None,seconds,epochs,phase)
    w=day_weights(b.data.iloc[rows]);prior=np.bincount(labels.direction.iloc[rows].to_numpy(int),weights=w,minlength=3)/w.sum()
    means=np.average(labels.iloc[rows][['net8_long','net8_short','range8']],weights=w,axis=0)
    bundle.update(seconds=seconds,features=FEATURES,training_rows=rows,inner_rows=inner,inner_validation_rows=valid,
        epochs=epochs,early_history=early['history'],class_prior=prior,target_means=means,next_ns=boundary)
    p=infer(bundle,b,test);scores=b.data.iloc[test][META].copy().reset_index(drop=True)
    scores[['p_down','p_flat','p_up','pred_net8_long','pred_net8_short','pred_range8']]=p
    scores['pred_range8']=scores.pred_range8.clip(lower=0)
    for name in EXIT_FACTORS:scores[name]=np.asarray(b.values[test,FEATURES.index(name)])
    scores['factor_row']=test
    joblib.dump(bundle,OUT/'models'/f'{stem}.joblib')
    scores.to_parquet(OUT/'predictions'/f'{stem}.parquet',index=False)
    result=dict(model=f'GRU{seconds}',phase=phase,training_rows=len(rows),prediction_rows=len(test),epochs=epochs,parameters=bundle['parameters'],
        elapsed_seconds=time.monotonic()-start,gpu_peak_gib=torch.cuda.max_memory_allocated()/1024**3,
        rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
        last_train_ns=int(b.times[rows].max()),last_label_ns=int(max(labels.last_label_ns.iloc[rows].max(),labels.net_exit_ns.iloc[rows].max())),
        next_ns=boundary,plan_hash=digest(OUT/'plan.json'),metrics=metrics(scores,labels,prior,means),
        files={f'{folder}/{stem}.{ext}':digest(OUT/folder/f'{stem}.{ext}') for folder,ext in [('models','joblib'),('predictions','parquet')]})
    assert result['last_label_ns']<boundary
    dump(record_path,result);print('TRAIN COMPLETE',result,flush=True)
    return result
