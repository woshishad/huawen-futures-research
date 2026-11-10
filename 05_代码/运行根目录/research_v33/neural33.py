"""Full438-factor sequence networks predicting only eight-second outcomes."""
from common33 import *
from sequence33 import indices
from metrics33 import score,directional_precision
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
import argparse
import gc


class Model(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind
        self.project=nn.Sequential(nn.Linear(441,32),nn.LayerNorm(32),nn.GELU())
        if kind in ['gru','lstm']:
            self.temporal=(nn.GRU if kind=='gru' else nn.LSTM)(32,32,batch_first=True)
        else:
            self.temporal=nn.ModuleList([nn.Conv1d(32,32,3,dilation=d) for d in [1,2,4,8,16,32]])
        self.head=nn.Sequential(nn.Linear(32,32),nn.GELU(),nn.Linear(32,5))

    def forward(self,x,lengths):
        z=self.project(x)
        if self.kind in ['gru','lstm']:
            packed=pack_padded_sequence(z,lengths.cpu(),batch_first=True,enforce_sorted=False)
            _,state=self.temporal(packed)
            h=state[-1] if self.kind=='gru' else state[0][-1]
        else:
            z=z.transpose(1,2)
            for conv in self.temporal:
                z=z+nn.functional.gelu(conv(nn.functional.pad(z,(2*conv.dilation[0],0))))
            h=z.transpose(1,2)[torch.arange(len(z),device=z.device),lengths.to(z.device)-1]
        return self.head(h)


def fit(config,full,factors,meta,labels,train,valid,epochs):
    torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    source=meta.factor_row.to_numpy(np.int64)
    sample=np.asarray(factors[source[train]],float)
    mean=sample.mean(0).astype(np.float32);std=np.maximum(sample.std(0),1e-5).astype(np.float32)
    del sample
    values=np.arcsinh((factors-mean)/std).astype(np.float32)
    frames=torch.as_tensor(values,device='cuda');del values
    joined=np.r_[train,valid] if valid is not None else train
    ix,ex,ln=indices(full,source[joined],config['seconds'])
    indexes=torch.as_tensor(ix,device='cuda');extras=torch.as_tensor(ex,device='cuda')
    lengths=torch.as_tensor(ln)
    target=torch.as_tensor(labels[NET].iloc[joined].to_numpy(np.float32)/5.,device='cuda')
    direction=torch.as_tensor(labels.direction_8.iloc[joined].to_numpy(np.int64),device='cuda')
    weights=torch.as_tensor(day_weights(meta.iloc[train]),device='cuda',dtype=torch.float32)
    vw=torch.as_tensor(day_weights(meta.iloc[valid]),device='cuda',dtype=torch.float32) if valid is not None else None
    model=Model(config['kind']).cuda()
    prior,initial=constants(meta,labels,train)
    with torch.no_grad():
        model.head[-1].weight.zero_()
        model.head[-1].bias[:3].copy_(torch.as_tensor(np.log(prior),device='cuda'))
        model.head[-1].bias[3:].copy_(torch.as_tensor(initial/5.,device='cuda'))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0006,weight_decay=.03)
    batch=128 if config['seconds']==120 else 256
    history=[];best=float('inf');chosen=1;stale=0
    def losses(sl):
        x=torch.cat([frames[indexes[sl]],extras[sl]],dim=-1)
        x=x.masked_fill(extras[sl,:,-1:]==0,0.)
        out=model(x,lengths[sl])
        mse=(out[:,3:]-target[sl]).square().mean(1)
        ce=nn.functional.cross_entropy(out[:,:3],direction[sl],reduction='none')
        return mse+.25*ce,mse,ce
    for epoch in range(1,epochs+1):
        model.train();total=0.
        for start in range(0,len(train),batch):
            sl=slice(start,min(start+batch,len(train)))
            loss,_,_=losses(sl);loss=(loss*weights[sl]).mean()
            optimizer.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.);optimizer.step()
            total+=float(loss.detach())*(sl.stop-sl.start)
        val_loss=None;val_mse=None;val_ce=None
        if valid is not None:
            model.eval();parts=np.zeros(3)
            with torch.inference_mode():
                for offset in range(0,len(valid),batch):
                    end=min(offset+batch,len(valid));sl=slice(len(train)+offset,len(train)+end)
                    loss,mse,ce=losses(sl);weight=vw[offset:end]
                    parts += [float((v*weight).sum()) for v in [loss,mse,ce]]
            val_loss,val_mse,val_ce=(parts/len(valid)).tolist()
            if val_loss<best-1e-5:best,chosen,stale=val_loss,epoch,0
            else:stale+=1
        history.append(dict(epoch=epoch,train_loss=total/len(train),validation_loss=val_loss,
                            validation_mse_normalized=val_mse,validation_direction_ce=val_ce))
        print('EPOCH',config['id'],'select' if valid is not None else 'refit',history[-1],flush=True)
        if valid is not None and stale>=2:break
    bundle=dict(config=config,mean_features=mean,std_features=std,
        state={k:v.detach().cpu() for k,v in model.state_dict().items()},history=history,
        prior=prior,mean=initial,parameter_count=sum(p.numel() for p in model.parameters()))
    del model,frames,indexes,extras,target,direction,optimizer,weights
    gc.collect();torch.cuda.empty_cache()
    return bundle,chosen


def predict(bundle,full,factors,meta,rows,history_override=None):
    config=bundle['config'];seconds=config['seconds'] if history_override is None else history_override
    model=Model(config['kind']).cuda();model.load_state_dict(bundle['state']);model.eval()
    values=np.arcsinh((factors-bundle['mean_features'])/bundle['std_features']).astype(np.float32)
    frames=torch.as_tensor(values,device='cuda');del values
    source=meta.factor_row.to_numpy(np.int64);parts=[]
    batch=128 if seconds==120 else 256
    with torch.inference_mode():
        for start in range(0,len(rows),batch):
            r=rows[start:start+batch];ix,ex,ln=indices(full,source[r],seconds)
            extra=torch.as_tensor(ex,device='cuda')
            x=torch.cat([frames[torch.as_tensor(ix,device='cuda')],extra],-1)
            x=x.masked_fill(extra[:,:,-1:]==0,0.)
            output=model(x,torch.as_tensor(ln))
            parts.append(torch.cat([output[:,:3].softmax(1),output[:,3:]*5],1).cpu().numpy())
    del frames,model;torch.cuda.empty_cache()
    result=np.concatenate(parts).astype(float)
    result[:,:3]/=result[:,:3].sum(1,keepdims=True)
    return result


def train(config,phase,meta,labels,full,factors):
    if cached(config,phase):return
    started=time.monotonic();train,test,boundary=split(meta,labels,phase)
    inner,valid=inner_split(meta,labels,train)
    early,epochs=fit(config,full,factors,meta,labels,inner,valid,8)
    bundle,_=fit(config,full,factors,meta,labels,train,None,epochs)
    bundle.update(train_rows=train,inner_rows=inner,validation_rows=valid,epochs=epochs,
        early_history=early['history'],boundary=boundary,labels_last_ns=int(labels.last_ns_8.iloc[train].max()))
    del early
    pred=meta.iloc[test][META+['notional_cny']].copy().reset_index(drop=True)
    pred[OUTPUTS]=predict(bundle,full,factors,meta,test)
    truth=labels.iloc[test].reset_index(drop=True)
    records=score(pred,truth,pred,bundle['prior'],bundle['mean'],config,phase)
    csv(OUT/'checkpoints'/f"{config['id']}_{phase}_precision.csv",directional_precision(truth,pred,config,phase))
    save(config,phase,bundle,pred,records,started,epochs=epochs,parameter_count=bundle['parameter_count'],estimator_fits=2)


def main(phases):
    freeze();torch.set_num_threads(2)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    assert torch.cuda.is_available()
    meta,labels,full,factors=load()
    if phases==['final']:assert (OUT/'selection.json').exists()
    for phase in phases:
        for config in CONFIGS:
            if config['kind'] not in ['cat','lgb']:train(config,phase,meta,labels,full,factors)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['early','final'])
    a=p.parse_args();main(PHASES[:2] if a.phase=='early' else ['final'])
