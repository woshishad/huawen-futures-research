"""小型多任务网络：当前分支加过去序列，同时学习幅度概率和净收益。"""

import numpy as np
import torch
from torch import nn
from env_v9 import *
from data_v9 import sequence_index,sequence_batch
from model_v9 import preprocessing


class LeftConv(nn.Module):
    """仅左侧补零，时序卷积无法读取右侧时间。"""
    def __init__(self,dim,dilation):
        super().__init__()
        self.pad=2*dilation
        self.conv=nn.Conv1d(dim,dim,3,dilation=dilation)

    def forward(self,x):
        return self.conv(nn.functional.pad(x,(self.pad,0)))


class Network(nn.Module):
    """参数量受控，避免用复杂大网络拟合仅七日的重复样本。"""
    def __init__(self,kind,current_dim):
        super().__init__()
        self.kind=kind
        self.current=nn.Sequential(nn.Linear(current_dim,64),nn.LayerNorm(64),nn.GELU(),nn.Dropout(.15),nn.Linear(64,32),nn.GELU())
        self.embed=nn.Linear(len(SEQUENCE)+2,32)
        if kind=="gru":
            self.temporal=nn.GRU(32,32,batch_first=True)
        elif kind=="tcn":
            self.temporal=nn.Sequential(*[layer for dilation in (1,2,4,8,16) for layer in (LeftConv(32,dilation),nn.GELU())])
        elif kind=="attention":
            layer=nn.TransformerEncoderLayer(32,4,dim_feedforward=64,dropout=.1,batch_first=True,norm_first=False)
            self.temporal=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        self.head=nn.Sequential(nn.Linear(32 if kind=="mlp" else 64,48),nn.GELU(),nn.Linear(48,len(HS)*9))

    def forward(self,x,seq=None):
        now=self.current(x)
        if self.kind!="mlp":
            history=self.embed(seq)
            if self.kind=="gru":
                history=self.temporal(history)[0][:,-1]
            elif self.kind=="tcn":
                history=self.temporal(history.transpose(1,2))[:,:,-1]
            else:
                # 年龄字段提供相对时刻，额外的因果掩码限制注意力只回看。
                mask=torch.triu(torch.ones(seq.shape[1],seq.shape[1],device=x.device,dtype=torch.bool),diagonal=1)
                history=self.temporal(history,mask=mask)[:,-1]
            now=torch.cat([now,history],dim=1)
        output=self.head(now).reshape(-1,len(HS),9)
        return output[:,:,:7],output[:,:,7:]


def purge(data,rows):
    """最后20%作顺序早停，所有拟合标签的实际退出时间早于验证起点。"""
    cut=int(len(rows)*.8)
    train,valid=rows[:cut],rows[cut:]
    latest=data.ts_ns.iloc[train].to_numpy(np.int64)+int(62e9)
    for h in HS:
        exits=data.iloc[train][f"target_{h}_exit_ns"].fillna(0).to_numpy(np.int64)
        latest=np.maximum(latest,exits)
    train=train[latest<int(data.ts_ns.iloc[valid[0]])]
    assert min(len(train),len(valid))>=100
    return train,valid


def train_network(config,data,rows,plan,threads):
    """内部早停后按冻结轮数重训整个过去段，内部预处理也不读验证段。"""
    device=plan["device"]
    torch.set_num_threads(threads)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    inner,validation=purge(data,rows)
    yall=targets(data)
    zall=classes(yall)
    window=config["window"]
    ix,age=sequence_index(data,window,1 if window<=32 else window//32) if window else (None,None)

    def stage(fit_rows,check_rows,epochs):
        """一次完整阶段，打乱与随机时间切分均不使用。"""
        torch.manual_seed(2026)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(2026)
        d=data.iloc[fit_rows]
        pre=preprocessing(config,d,plan)
        current=transform(data,pre["current"])
        frames=transform(data,pre["sequence"])
        weight=weights(d)
        mean=np.average(yall[fit_rows],axis=0,weights=weight)
        scale=np.maximum(np.sqrt(np.average((yall[fit_rows]-mean)**2,axis=0,weights=weight)),1.)
        normalized=((yall-mean)/scale).astype(np.float32)
        network=Network(config["kind"],current.shape[1]).to(device)
        optimizer=torch.optim.AdamW(network.parameters(),lr=.0007,weight_decay=.01)
        best,best_epoch,stale=float("inf"),1,0
        history=[]
        def forward(batch):
            x=torch.from_numpy(current[batch]).to(device)
            seq=None if not window else torch.from_numpy(sequence_batch(frames,ix,age,batch,window)).to(device)
            logits,net=network(x,seq)
            label=torch.from_numpy(zall[batch]).to(device)
            target=torch.from_numpy(normalized[batch]).to(device)
            ce=nn.functional.cross_entropy(logits.reshape(-1,7),label.reshape(-1),reduction="none").reshape(-1,len(HS)).mean(1)
            mse=((net-target)**2).mean((1,2))
            return ce+.3*mse
        for epoch in range(1,epochs+1):
            network.train()
            total=0.
            for start in range(0,len(fit_rows),512):
                batch=fit_rows[start:start+512]
                optimizer.zero_grad(set_to_none=True)
                loss=(forward(batch)*torch.as_tensor(weight[start:start+512],dtype=torch.float32,device=device)).mean()
                assert torch.isfinite(loss)
                loss.backward()
                nn.utils.clip_grad_norm_(network.parameters(),3.)
                optimizer.step()
                total+=float(loss.detach())*len(batch)
            val=None
            if check_rows is not None:
                network.eval()
                with torch.inference_mode():
                    val=sum(float(forward(check_rows[i:i+1024]).sum()) for i in range(0,len(check_rows),1024))/len(check_rows)
                if val<best-1e-4:
                    best,best_epoch,stale=val,epoch,0
                else:
                    stale+=1
            history.append({"epoch":epoch,"training_loss":total/len(fit_rows),"validation_loss":val})
            print(f"{config['id']} {'内部早停' if check_rows is not None else '重训'} {epoch}/{epochs} loss={total/len(fit_rows):.4f}",flush=True)
            if check_rows is not None and stale>=3:
                break
        return {"state":{k:v.detach().cpu() for k,v in network.state_dict().items()},"preprocess":pre,"target_mean":mean,"target_scale":scale},best_epoch,history
    _,chosen,early_history=stage(inner,validation,plan["epochs"])
    bundle,_,full_history=stage(rows,None,chosen)
    bundle.update({"epochs":chosen,"early_history":early_history,"full_history":full_history,"device_trained":device,
                   "inner_fit_last_ns":int(data.ts_ns.iloc[inner].max()),"inner_check_first_ns":int(data.ts_ns.iloc[validation].min())})
    return bundle


def infer(bundle,data,rows,device="cpu"):
    """只读冻结权重；训练后默认统一CPU保存预测，避开跨设备边界漂移。"""
    torch.set_num_threads(3)
    config,pre=bundle["config"],bundle["preprocess"]
    current,frames=transform(data,pre["current"]),transform(data,pre["sequence"])
    window=config["window"]
    ix,age=sequence_index(data,window,1 if window<=32 else window//32) if window else (None,None)
    model=Network(config["kind"],current.shape[1]).to(device)
    model.load_state_dict(bundle["state"])
    model.eval()
    probabilities,values=[],[]
    with torch.inference_mode():
        for start in range(0,len(rows),1024):
            batch=rows[start:start+1024]
            seq=None if not window else torch.from_numpy(sequence_batch(frames,ix,age,batch,window)).to(device)
            logits,net=model(torch.from_numpy(current[batch]).to(device),seq)
            probabilities.append(logits.softmax(-1).cpu().numpy())
            values.append(net.cpu().numpy()*bundle["target_scale"]+bundle["target_mean"])
    return normalize(np.concatenate(probabilities)),np.concatenate(values)
