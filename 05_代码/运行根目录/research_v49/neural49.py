"""Small GRU, actual sixty-second snapshot sequences, time-only early stopping."""
from common49 import *
from labels49 import build
import torch,gc
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from scipy.special import expit

class Net(nn.Module):
    def __init__(self):
        super().__init__();self.project=nn.Sequential(nn.Linear(518,32),nn.LayerNorm(32),nn.GELU());self.gru=nn.GRU(32,32,batch_first=True);self.head=nn.Linear(32,2)
    def forward(self,x,lengths):
        a=self.project(x);p=pack_padded_sequence(a,lengths.cpu(),batch_first=True,enforce_sorted=False)
        return self.head(self.gru(p)[1][-1])

def sequence(full,meta,rows):
    rr=meta.factor_row.iloc[rows].to_numpy(int);ts=full.ts_ns.to_numpy(np.int64)
    begin=np.searchsorted(ts,ts[rr]-60*NS);counts=rr-begin+1
    assert (full.factor_block.to_numpy()[begin]==full.factor_block.to_numpy()[rr]).all()
    assert (full.session_id.to_numpy()[begin]==full.session_id.to_numpy()[rr]).all()
    capacity=int(counts.max());ix=begin[:,None]+np.arange(capacity);present=ix<=rr[:,None];ix=np.minimum(ix,rr[:,None])
    extra=np.stack([(ts[rr,None]-ts[ix])/(60*NS),full.gap_seconds.to_numpy()[ix]/5,present],axis=-1).astype(np.float32);extra[~present]=0
    assert (ts[ix]<=ts[rr,None]).all()
    return ix,extra,counts

def batch(frames,full,meta,rows,device):
    ix,extra,counts=sequence(full,meta,rows);e=torch.as_tensor(extra,device=device)
    x=torch.cat([frames[torch.as_tensor(ix,device=device)],e],dim=-1);x=x.masked_fill(e[:,:,-1:]==0,0)
    return x,torch.as_tensor(counts)

def normalized(raw,mean,scale,device):return torch.as_tensor(np.arcsinh((np.asarray(raw)-mean)/scale),device=device)

def fit_stage(meta,labels,full,raw,rows,valid=None,epochs=None):
    torch.set_num_threads(3);torch.manual_seed(20260922);torch.cuda.manual_seed_all(20260922)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    device='cuda' if torch.cuda.is_available() else 'cpu'
    a=np.asarray(raw[meta.factor_row.iloc[rows].to_numpy(int)],np.float64);mean=a.mean(0).astype(np.float32);scale=np.maximum(a.std(0),1e-5).astype(np.float32)
    frames=normalized(raw,mean,scale,device);model=Net().to(device)
    y=(labels[['net_long','net_short']].iloc[rows].to_numpy()>0).astype(np.float32);w=weights(meta,rows)
    rate=np.average(y,axis=0,weights=w);pw=np.minimum(np.sqrt((1-rate)/np.maximum(rate,1e-6)),20).astype(np.float32)
    with torch.no_grad():model.head.bias.copy_(torch.as_tensor(np.log(np.clip(rate,1e-6,1-1e-6)/(1-np.clip(rate,1e-6,1-1e-6)))+np.log(pw),device=device))
    opt=torch.optim.AdamW(model.parameters(),lr=.0006,weight_decay=.03)
    best=np.inf;chosen=0;stale=0;history=[];bs=512;cap=80 if valid is not None else epochs
    for epoch in range(1,cap+1):
        model.train();total=0.
        for begin in range(0,len(rows),bs):
            end=min(begin+bs,len(rows));xx,ll=batch(frames,full,meta,rows[begin:end],device)
            target=torch.as_tensor(y[begin:end],device=device);wt=torch.as_tensor(w[begin:end],dtype=torch.float32,device=device)
            logits=model(xx,ll);loss=nn.functional.binary_cross_entropy_with_logits(logits,target,pos_weight=torch.as_tensor(pw,device=device),reduction='none').mean(1)
            loss=(loss*wt).mean();opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2);opt.step();total+=float(loss.detach())*(end-begin)
        metric=None
        if valid is not None:
            model.eval();losses=[]
            with torch.inference_mode():
                for begin in range(0,len(valid),bs):
                    r=valid[begin:begin+bs];xx,ll=batch(frames,full,meta,r,device);logits=model(xx,ll)-torch.as_tensor(np.log(pw),device=device)
                    target=torch.as_tensor((labels[['net_long','net_short']].iloc[r].to_numpy()>0).astype(np.float32),device=device)
                    losses.append(float(nn.functional.binary_cross_entropy_with_logits(logits,target,reduction='sum')))
            metric=sum(losses)/(2*len(valid))
            if metric<best-1e-6:best=metric;chosen=epoch;stale=0
            else:stale+=1
        history.append(dict(epoch=epoch,train_loss=total/len(rows),validation_logloss=metric))
        print('GRU_EPOCH','early' if valid is not None else 'refit',epoch,history[-1],flush=True)
        if valid is not None and stale>=4:break
    if valid is not None:assert stale>=4,'No validation plateau after80 epochs; continue optimization before delivery.'
    out=dict(state={k:v.detach().cpu() for k,v in model.state_dict().items()},mean=mean,scale=scale,pw=pw,history=history,
        fit=rows,valid=valid,epochs=chosen if valid is not None else epochs,early_stopping_met=valid is None or stale>=4,device=device)
    del frames,model,opt;gc.collect()
    if device=='cuda':torch.cuda.empty_cache()
    return out

def predict(b,meta,full,raw,rows):
    device='cuda' if torch.cuda.is_available() else 'cpu';torch.set_num_threads(3)
    model=Net().to(device);model.load_state_dict(b['state']);model.eval();frames=normalized(raw,b['mean'],b['scale'],device);out=[]
    with torch.inference_mode():
        for k in range(0,len(rows),512):
            xx,ll=batch(frames,full,meta,rows[k:k+512],device);p=torch.sigmoid(model(xx,ll)-torch.as_tensor(np.log(b['pw']),device=device));out.append(p.cpu().numpy())
    del frames,model
    if device=='cuda':torch.cuda.empty_cache()
    return np.concatenate(out)

def fit_gru(policy,phase):
    stem=f"gru_{policy['id']}_{phase}";mp=OUT/'models'/f'{stem}.joblib';pp=OUT/'predictions'/f'{stem}.parquet'
    if mp.exists() and pp.exists():return
    meta,_,full,raw=context();labels=build(policy);allrows,test,bound=train_rows(meta,labels,phase)
    rows=allrows[labels.filled_long.iloc[allrows].eq(1).to_numpy()];cut=int(.8*len(rows));fit,valid=rows[:cut],rows[cut:];start=int(meta.ts_ns.iloc[valid[0]])
    fit=fit[(meta.ts_ns.iloc[fit].to_numpy()+180*NS<start)&(labels.last_ns.iloc[fit].to_numpy()+10*NS<start)]
    early=fit_stage(meta,labels,full,raw,fit,valid);b=fit_stage(meta,labels,full,raw,rows,epochs=early['epochs'])
    b.update(policy=policy,phase=phase,allrows=allrows,test=test,boundary=bound,early=early)
    joblib.dump(b,mp,compress=1);f=meta.iloc[test].copy();f['label_row']=test
    p=predict(b,meta,full,raw,test);f[['gru_profit_long','gru_profit_short']]=p;f.to_parquet(pp,index=False)
    dump(OUT/'checkpoints'/f'{stem}.json',dict(fit_rows=len(rows),fit_dates=sorted(meta.trade_date.iloc[rows].unique()),epochs=b['epochs'],early_stopping_met=early['early_stopping_met'],
        early_history=early['history'],files={str(p):digest(p) for p in [mp,pp]}));print('GRU_COMPLETE',stem,len(rows),b['epochs'],flush=True)

def fit_all_gru(policy):
    for phase in PHASES:fit_gru(policy,phase)

if __name__=='__main__':freeze();fit_all_gru(DEFAULT)
