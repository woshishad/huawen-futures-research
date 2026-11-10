"""CUDA sequence forecasts; project unique snapshots once per batch."""
from common38 import *
from data38 import window_indices
import torch
from torch import nn
import argparse
import gc
import copy


class Model(nn.Module):
    def __init__(self,features,config):
        super().__init__();w=config['width'];self.kind=config['kind']
        self.project=nn.Sequential(nn.Linear(features,w),nn.LayerNorm(w),nn.GELU())
        self.timing=nn.Linear(3,w,bias=False)
        if self.kind=='gru':self.temporal=nn.GRU(w,w,batch_first=True)
        else:self.temporal=nn.ModuleList([nn.Conv1d(w,w,3,dilation=d) for d in [1,2,4,8,16,32]])
        self.head=nn.Sequential(nn.Linear(2*w,w),nn.GELU(),nn.Dropout(.1),nn.Linear(w,3+len(TARGETS)))

    def forward(self,frames,ix,extra,lengths,projected=None):
        if projected is None:
            unique,inverse=torch.unique(ix,return_inverse=True)
            z=self.project(frames[unique])[inverse]
        else:z=projected[ix]
        z=(z+self.timing(extra))*extra[:,:,-1:]
        current=z[torch.arange(len(z),device=z.device),lengths-1]
        if self.kind=='gru':z,_=self.temporal(z)
        else:
            z=z.transpose(1,2)
            for conv in self.temporal:z=z+nn.functional.gelu(conv(nn.functional.pad(z,(2*conv.dilation[0],0))))
            z=z.transpose(1,2)
        last=z[torch.arange(len(z),device=z.device),lengths-1]
        return self.head(torch.cat([current,last],1))


def predict(bundle,full,x,meta,rows):
    model=Model(x.shape[1],bundle['config']).cuda();model.load_state_dict(bundle['state']);model.eval()
    a=np.arcsinh((np.asarray(x)-bundle['xmean'])/bundle['xstd']).astype(np.float32)
    frames=torch.as_tensor(a,device='cuda');del a
    parts=[]
    with torch.inference_mode():
        projected=model.project(frames)
        for start in range(0,len(rows),1024):
            selected=rows[start:start+1024]
            ix,extra,ln=window_indices(full,meta.factor_row.to_numpy()[selected],bundle['config']['seconds'])
            output=model(frames,torch.as_tensor(ix,device='cuda'),torch.as_tensor(extra,device='cuda'),
                         torch.as_tensor(ln,device='cuda'),projected)
            raw=output.cpu().numpy();raw[:,:3]=output[:,:3].softmax(1).cpu().numpy()
            raw[:,3:]=raw[:,3:]*bundle['scale']+bundle['mean'];parts.append(raw)
    del frames,model,projected;torch.cuda.empty_cache()
    return np.concatenate(parts)


def train(config,phase,meta,labels,full,x):
    if cached(config['id'],phase):return
    started=time.monotonic();torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    fit,cal,test,boundary=split(meta,labels,phase);rows=np.r_[fit,cal]
    sample=np.asarray(x[meta.factor_row.iloc[fit]],float)
    xm=sample.mean(0).astype(np.float32);xs=np.maximum(sample.std(0),1e-5).astype(np.float32);del sample
    a=np.arcsinh((np.asarray(x)-xm)/xs).astype(np.float32)
    frames=torch.as_tensor(a,device='cuda');del a
    ix,extra,ln=window_indices(full,meta.factor_row.to_numpy()[rows],config['seconds'])
    indexes=torch.as_tensor(ix,device='cuda');extras=torch.as_tensor(extra,device='cuda');lengths=torch.as_tensor(ln,device='cuda')
    prior,mean,scale=constants(meta,labels,fit)
    values=(labels[TARGETS].iloc[rows].to_numpy(np.float32)-mean)/scale
    mask=torch.as_tensor(np.isfinite(values),device='cuda',dtype=torch.float32)
    target=torch.as_tensor(np.nan_to_num(values),device='cuda',dtype=torch.float32)
    direction=torch.as_tensor(labels.direction.iloc[rows].to_numpy(np.int64),device='cuda')
    weights=torch.as_tensor(np.r_[day_weights(meta.iloc[fit]),day_weights(meta.iloc[cal])],device='cuda',dtype=torch.float32)
    model=Model(x.shape[1],config).cuda()
    with torch.no_grad():
        model.head[-1].weight.zero_();model.head[-1].bias.zero_()
        model.head[-1].bias[:3].copy_(torch.as_tensor(np.log(prior),device='cuda'))
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['lr'],weight_decay=.05)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,config['epochs'],eta_min=config['lr']*.1)
    history=[];best=float('inf');best_state=None;stale=0;chosen=0;batch=512
    def loss(sl):
        out=model(frames,indexes[sl],extras[sl],lengths[sl])
        w=weights[sl]
        ce=nn.functional.cross_entropy(out[:,:3],direction[sl],ignore_index=-1,reduction='none')
        valid=(direction[sl]>=0).float()
        ce=(ce*w).sum()/(valid*w).sum().clamp_min(1)
        mse=((out[:,3:]-target[sl]).square()*mask[sl]*w[:,None]).sum(0)/(mask[sl]*w[:,None]).sum(0).clamp_min(1)
        return ce+.5*mse.mean()
    for epoch in range(1,config['epochs']+1):
        model.train();total=0.
        # Randomize batches only; all rows remain strictly before the validation time.
        starts=np.random.default_rng(SEED+epoch).permutation(np.arange(0,len(fit),batch))
        for start in starts:
            end=min(int(start)+batch,len(fit));v=loss(slice(int(start),end))
            optimizer.zero_grad(set_to_none=True);v.backward();nn.utils.clip_grad_norm_(model.parameters(),2.)
            optimizer.step();total+=float(v.detach())*(end-start)
        scheduler.step();model.eval();val=0.
        with torch.inference_mode():
            for start in range(len(fit),len(rows),batch):
                end=min(start+batch,len(rows));val+=float(loss(slice(start,end)))*(end-start)
        val/=len(cal)
        history.append(dict(epoch=epoch,train_loss=total/len(fit),validation_loss=val,lr=optimizer.param_groups[0]['lr']))
        if val<best-1e-5:
            best=val;chosen=epoch;stale=0;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:stale+=1
        print('EPOCH',config['id'],phase,epoch,round(total/len(fit),5),round(val,5),flush=True)
        if stale>=config['patience']:break
    bundle=dict(config=config,state=best_state,xmean=xm,xstd=xs,prior=prior,mean=mean,scale=scale,
                fit=fit,cal=cal,boundary=boundary,epochs=chosen,history=history,device=torch.cuda.get_device_name(),
                parameter_count=sum(p.numel() for p in model.parameters()))
    del model,frames,indexes,extras,lengths,target,mask,direction,weights,optimizer,scheduler
    gc.collect();torch.cuda.empty_cache()
    rawcal=predict(bundle,full,x,meta,cal);bundle['calibration']=calibration(rawcal,labels.iloc[cal])
    raw=predict(bundle,full,x,meta,test);save(config,phase,bundle,raw,meta,labels,test,started)
    csv(OUT/'checkpoints'/f"{config['id']}_{phase}_history.csv",pd.DataFrame(history))


def main(phase):
    freeze();torch.set_num_threads(2)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True
    assert torch.cuda.is_available()
    if phase=='final':assert (OUT/'selection.json').exists()
    meta,labels,full,x=load()
    for ph in (PHASES[:2] if phase=='early' else ['final']):
        for config in NEURAL:train(config,ph,meta,labels,full,x)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['early','final']);main(p.parse_args().phase)
