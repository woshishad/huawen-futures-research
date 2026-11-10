"""小型时序盈利事件模型：沿用树模型成交和幅度，仅比较盈利概率建模。"""

from common11 import *
from model11 import compose
from sklearn.metrics import average_precision_score
import torch
from torch import nn
from common_v10 import SEQUENCE


def indexes(data,steps):
    """当前及之前的事件窗口，禁止跨断流片段；明确记录缺失和真实年龄。"""
    ix=np.full((len(data),steps),-1,np.int32)
    age=np.zeros((len(data),steps),np.float32)
    for _,g in data.groupby("context_id",sort=False):
        rows=g.index.to_numpy();ts=g.ts_ns.to_numpy(np.int64)
        pos=np.arange(len(g))[:,None]-np.arange(steps-1,-1,-1)[None,:]
        valid=pos>=0;safe=np.maximum(pos,0)
        elapsed=(ts[:,None]-ts[safe])/1e9
        valid&=elapsed<=120
        ix[rows]=np.where(valid,rows[safe],-1)
        age[rows]=np.where(valid,np.log1p(elapsed)/np.log(121),0)
    return ix,age


class Model(nn.Module):
    """当前截面与时序状态拼接，仅两侧盈利概率输出，控制参数数量。"""
    def __init__(self,kind,features):
        super().__init__();self.kind=kind
        self.current=nn.Sequential(nn.Linear(features,48),nn.LayerNorm(48),nn.GELU(),nn.Dropout(.2))
        self.embed=nn.Linear(len(SEQUENCE)+2,24)
        if kind=="gru":self.temporal=nn.GRU(24,24,batch_first=True)
        else:self.temporal=nn.ModuleList([nn.Conv1d(24,24,3,dilation=d) for d in (1,2,4,8)])
        self.head=nn.Sequential(nn.Linear(72,32),nn.GELU(),nn.Dropout(.1),nn.Linear(32,2))

    def forward(self,current,history):
        """卷积只向左补零，不读取之后的序列位置。"""
        v=self.embed(history)
        if self.kind=="gru":v=self.temporal(v)[0][:,-1]
        else:
            v=v.transpose(1,2)
            for conv in self.temporal:v=nn.functional.gelu(conv(nn.functional.pad(v,(2*conv.dilation[0],0))))
            v=v[:,:,-1]
        return self.head(torch.cat([self.current(current),v],dim=1))


def train(config,data,labels,days,features,next_ns):
    """内部顺序早停后重训；重加权概率在推理前进行先验修正。"""
    torch.set_num_threads(2);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    device="cuda" if torch.cuda.is_available() else "cpu"
    exits=labels[["exit_long","exit_short"]].max(axis=1).fillna(0).to_numpy(np.int64)
    mask=data.trade_date.isin(days).to_numpy()&eligible(data).to_numpy()&labels.filled.to_numpy()
    mask&=np.isfinite(labels[["net_long","net_short"]]).all(axis=1).to_numpy()
    mask&=(exits<next_ns)&(data.ts_ns.to_numpy()+int(10e9)<next_ns)
    rows=np.flatnonzero(mask);split=int(len(rows)*.8)
    inner,valid=rows[:split],rows[split:]
    cutoff=int(data.ts_ns.iloc[valid[0]])
    inner=inner[(data.ts_ns.iloc[inner].to_numpy()+int(10e9)<cutoff)&(exits[inner]<cutoff)]
    ix,age=indexes(data,config["steps"])
    truth=(labels[["net_long","net_short"]].to_numpy()>0).astype(np.float32)

    def phase(fit_rows,validation,epochs):
        """缩放与类别权重都只由本次拟合行计算，内部验证也不参与预处理。"""
        torch.manual_seed(2026)
        if torch.cuda.is_available():torch.cuda.manual_seed_all(2026)
        d=data.iloc[fit_rows];names=[f for f in features if d[f].std()>1e-9]
        pre=fitted_scale(d,names);seqpre=fitted_scale(d,SEQUENCE)
        x=torch.as_tensor(transform(data,pre),device=device)
        frames=torch.as_tensor(transform(data,seqpre),device=device)
        lookup=torch.as_tensor(np.maximum(ix,0),device=device,dtype=torch.long)
        missing=torch.as_tensor(ix<0,device=device)
        ages=torch.as_tensor(age,device=device)
        y=torch.as_tensor(truth,device=device)
        positives=truth[fit_rows].sum(axis=0)
        factor=np.minimum(np.sqrt((len(fit_rows)-positives)/np.maximum(positives,1)),20).astype(np.float32)
        pw=torch.as_tensor(factor,device=device)
        model=Model(config["kind"],len(names)).to(device)
        rate=np.clip(truth[fit_rows].mean(axis=0),1e-5,1-1e-5)
        with torch.no_grad():model.head[-1].bias.copy_(torch.as_tensor(np.log(rate/(1-rate))+np.log(factor),device=device))
        optimizer=torch.optim.AdamW(model.parameters(),lr=.0006,weight_decay=.03)
        sample_weight=torch.as_tensor(weights(d),device=device,dtype=torch.float32)
        best=float("inf");chosen=1;stale=0;log=[]

        def batch_loss(batch):
            """使用正例加权损失，最终概率将减去log权重修正训练先验。"""
            seq=frames[lookup[batch]].masked_fill(missing[batch,:,None],0)
            seq=torch.cat([seq,ages[batch,:,None],missing[batch,:,None].float()],dim=-1)
            logits=model(x[batch],seq)
            return nn.functional.binary_cross_entropy_with_logits(logits,y[batch],pos_weight=pw,reduction="none").mean(1)

        for epoch in range(1,epochs+1):
            model.train();total=0.
            for start in range(0,len(fit_rows),1024):
                batch=fit_rows[start:start+1024];optimizer.zero_grad(set_to_none=True)
                loss=(batch_loss(batch)*sample_weight[start:start+len(batch)]).mean()
                loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2.);optimizer.step()
                total+=float(loss.detach())*len(batch)
            value=None
            if validation is not None:
                model.eval()
                with torch.inference_mode():value=sum(float(batch_loss(validation[i:i+2048]).sum()) for i in range(0,len(validation),2048))/len(validation)
                if value<best-1e-5:best=value;chosen=epoch;stale=0
                else:stale+=1
            log.append(dict(epoch=epoch,train=total/len(fit_rows),validation=value))
            print(f"{config['id']} {'早停' if validation is not None else '重训'} {epoch}/{epochs} loss={total/len(fit_rows):.5f}",flush=True)
            if validation is not None and stale>=3:break
        bundle=dict(preprocess=pre,sequence_preprocess=seqpre,state={k:v.detach().cpu() for k,v in model.state_dict().items()},positive_weight=factor)
        del x,frames,lookup,missing,ages,y,model,optimizer
        if torch.cuda.is_available():torch.cuda.empty_cache()
        return bundle,chosen,log

    _,epochs,early=phase(inner,valid,10)
    bundle,_,full=phase(rows,None,epochs)
    bundle.update(config=config,dates=days,training_rows=len(rows),next_ns=int(next_ns),last_decision_ns=int(data.ts_ns.iloc[rows].max()),
                  last_exit_ns=int(exits[rows].max()),inner_last_ns=int(data.ts_ns.iloc[inner].max()),inner_last_exit_ns=int(exits[inner].max()),
                  inner_validation_ns=cutoff,epochs=epochs,early_log=early,full_log=full)
    return bundle


def infer(bundle,data,rows,tree_scores,device="cpu"):
    """只替换成交后盈利概率；成交概率和幅度沿用同折已冻结树模型。"""
    torch.set_num_threads(2)
    c=bundle["config"];x=transform(data,bundle["preprocess"])
    f=transform(data,bundle["sequence_preprocess"]);ix,ages=indexes(data,c["steps"])
    model=Model(c["kind"],x.shape[1]).to(device);model.load_state_dict(bundle["state"]);model.eval()
    result=[]
    with torch.inference_mode():
        for start in range(0,len(rows),1024):
            b=rows[start:start+1024];lookup=ix[b];missing=lookup<0
            seq=f[np.maximum(lookup,0)].copy();seq[missing]=0
            seq=np.concatenate([seq,ages[b,:,None],missing[:,:,None].astype(np.float32)],axis=2)
            logits=model(torch.as_tensor(x[b],device=device),torch.as_tensor(seq,device=device))
            result.append(torch.sigmoid(logits-torch.as_tensor(np.log(bundle["positive_weight"]),device=device)).cpu().numpy())
    p=np.concatenate(result);s=tree_scores.copy()
    np.testing.assert_array_equal(s.ts_ns,data.ts_ns.iloc[rows])
    s["p_long"],s["p_short"]=p[:,0],p[:,1]
    return compose(s)
