"""Full-window CUDA forecasts with direction, return and binary opportunity heads."""
from common41 import *
from data38 import window_indices
import torch
from torch import nn
import gc,argparse

class Model(nn.Module):
 def __init__(self,features,config):
  super().__init__();w=config['width'];self.kind=config['kind']
  self.project=nn.Sequential(nn.Linear(features,w),nn.LayerNorm(w),nn.GELU())
  self.timing=nn.Linear(3,w,bias=False)
  if self.kind in ['gru','lstm']:self.temporal=(nn.GRU if self.kind=='gru' else nn.LSTM)(w,w,batch_first=True)
  elif self.kind=='tcn':self.temporal=nn.ModuleList([nn.Conv1d(w,w,3,dilation=d) for d in [1,2,4,8,16,32]])
  elif self.kind=='attention':self.temporal=nn.TransformerEncoder(nn.TransformerEncoderLayer(w,4,2*w,dropout=.1,batch_first=True),1,enable_nested_tensor=False)
  self.head=nn.Sequential(nn.Linear(2*w,w),nn.GELU(),nn.Dropout(.1),nn.Linear(w,12))
 def forward(self,frames,ix,extra,lengths,projected=None):
  if projected is None:
   unique,inverse=torch.unique(ix,return_inverse=True);z=self.project(frames[unique])[inverse]
  else:z=projected[ix]
  z=(z+self.timing(extra))*extra[:,:,-1:]
  current=z[torch.arange(len(z),device=z.device),lengths-1]
  if self.kind in ['gru','lstm']:z,_=self.temporal(z)
  elif self.kind=='tcn':
   z=z.transpose(1,2)
   for conv in self.temporal:z=z+nn.functional.gelu(conv(nn.functional.pad(z,(2*conv.dilation[0],0))))
   z=z.transpose(1,2)
  elif self.kind=='attention':z=self.temporal(z,src_key_padding_mask=extra[:,:,-1]==0)
  last=z[torch.arange(len(z),device=z.device),lengths-1]
  return self.head(torch.cat([current,last],1))

def predict(bundle,full,x,meta,rows):
 model=Model(x.shape[1],bundle['config']).cuda();model.load_state_dict(bundle['state']);model.eval()
 frames=torch.as_tensor(np.arcsinh((np.asarray(x)-bundle['xmean'])/bundle['xstd']).astype(np.float32),device='cuda')
 result=[]
 with torch.inference_mode():
  projected=model.project(frames)
  for start in range(0,len(rows),1024):
   r=rows[start:start+1024];ix,ex,ln=window_indices(full,meta.factor_row.to_numpy()[r],bundle['config']['seconds'])
   output=model(frames,torch.as_tensor(ix,device='cuda'),torch.as_tensor(ex,device='cuda'),torch.as_tensor(ln,device='cuda'),projected)
   a=output.cpu().numpy();a[:,:3]=output[:,:3].softmax(1).cpu().numpy();a[:,3:9]=a[:,3:9]*bundle['scale']+bundle['mean'];a[:,9:]=output[:,9:].sigmoid().cpu().numpy();result.append(a)
 del model,frames,projected;torch.cuda.empty_cache()
 return np.concatenate(result)

def train(config,phase,meta,labels,full,x):
 if cached(config['id'],phase):return
 started=time.monotonic();torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
 fit,cal,test,boundary=split(meta,labels,phase);rows=np.r_[fit,cal]
 sample=np.asarray(x[meta.factor_row.iloc[fit]],float);xm=sample.mean(0).astype(np.float32);xs=np.maximum(sample.std(0),1e-5).astype(np.float32);del sample
 frames=torch.as_tensor(np.arcsinh((np.asarray(x)-xm)/xs).astype(np.float32),device='cuda')
 ix,ex,ln=window_indices(full,meta.factor_row.to_numpy()[rows],config['seconds'])
 indexes=torch.as_tensor(ix,device='cuda');extras=torch.as_tensor(ex,device='cuda');lengths=torch.as_tensor(ln,device='cuda')
 prior,mean,scale,binary=constants(meta,labels,fit)
 y=(labels[TARGETS].iloc[rows].to_numpy()-mean)/scale;v=labels[BINARY].iloc[rows].to_numpy()
 mask=torch.as_tensor(np.isfinite(y),device='cuda',dtype=torch.float32);bmask=torch.as_tensor(np.isfinite(v),device='cuda',dtype=torch.float32)
 target=torch.as_tensor(np.nan_to_num(y),device='cuda',dtype=torch.float32);bt=torch.as_tensor(np.nan_to_num(v),device='cuda',dtype=torch.float32)
 direction=torch.as_tensor(labels.direction10.iloc[rows].to_numpy(),device='cuda',dtype=torch.long)
 weights=torch.as_tensor(np.r_[day_weights(meta.iloc[fit]),day_weights(meta.iloc[cal])],device='cuda',dtype=torch.float32)
 model=Model(x.shape[1],config).cuda()
 with torch.no_grad():
  model.head[-1].weight.zero_();model.head[-1].bias.zero_()
  model.head[-1].bias[:3].copy_(torch.as_tensor(np.log(prior),device='cuda'))
  model.head[-1].bias[9:].copy_(torch.as_tensor(np.log(binary/(1-binary)),device='cuda'))
 optimizer=torch.optim.AdamW(model.parameters(),lr=config['lr'],weight_decay=.05)
 scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,config['epochs'],eta_min=config['lr']*.1)
 def loss(sl):
  out=model(frames,indexes[sl],extras[sl],lengths[sl]);w=weights[sl]
  ce=nn.functional.cross_entropy(out[:,:3],direction[sl],ignore_index=-1,reduction='none')
  ce=(ce*w).sum()/((direction[sl]>=0)*w).sum().clamp_min(1)
  mse=((out[:,3:9]-target[sl]).square()*mask[sl]*w[:,None]).sum(0)/(mask[sl]*w[:,None]).sum(0).clamp_min(1)
  bce=nn.functional.binary_cross_entropy_with_logits(out[:,9:],bt[sl],reduction='none')
  bce=(bce*bmask[sl]*w[:,None]).sum(0)/(bmask[sl]*w[:,None]).sum(0).clamp_min(1)
  return ce+.5*mse.mean()+bce.mean()
 history=[];best=float('inf');state=None;stale=0;chosen=0;batch=512
 for epoch in range(1,config['epochs']+1):
  model.train();total=0.
  for start in np.random.default_rng(SEED+epoch).permutation(np.arange(0,len(fit),batch)):
   end=min(int(start)+batch,len(fit));v=loss(slice(int(start),end));optimizer.zero_grad(set_to_none=True);v.backward()
   nn.utils.clip_grad_norm_(model.parameters(),2.);optimizer.step();total+=float(v.detach())*(end-start)
  scheduler.step();model.eval();val=0.
  with torch.inference_mode():
   for start in range(len(fit),len(rows),batch):
    end=min(start+batch,len(rows));val+=float(loss(slice(start,end)))*(end-start)
  val/=len(cal);history.append(dict(epoch=epoch,train_loss=total/len(fit),validation_loss=val,lr=optimizer.param_groups[0]['lr']))
  if val<best-1e-5:best=val;chosen=epoch;stale=0;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
  else:stale+=1
  print('EPOCH',config['id'],phase,epoch,round(val,5),flush=True)
  if stale>=config['patience']:break
 bundle=dict(config=config,state=state,xmean=xm,xstd=xs,prior=prior,mean=mean,scale=scale,binary=binary,
             fit=fit,cal=cal,boundary=boundary,epochs=chosen,history=history,device=torch.cuda.get_device_name())
 del model,frames,indexes,extras,lengths,mask,bmask,target,bt,direction,weights,optimizer,scheduler
 gc.collect();torch.cuda.empty_cache()
 bundle['calibration']=calibrate(predict(bundle,full,x,meta,cal),labels.iloc[cal])
 raw=predict(bundle,full,x,meta,test);save(config,phase,bundle,raw,meta,labels,test,started)
 csv(OUT/'checkpoints'/f"{config['id']}_{phase}_history.csv",pd.DataFrame(history))

def setup():
 torch.set_num_threads(2);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=True
 assert torch.cuda.is_available()

def main(phase):
 freeze();setup()
 if phase=='final':assert (OUT/'selection.json').exists()
 meta,labels,full,x=load()
 for ph in (PHASES[:2] if phase=='early' else ['final']):
  for config in NEURAL:train(config,ph,meta,labels,full,x)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['early','final']);main(p.parse_args().phase)
