"""Preregistered follow-up: explicit full-history pooling and centered return heads.

This is retrospective follow-up after the original v24 results, not new unseen data.
The original plan, code, checkpoints and strategy selection remain frozen.
"""
from common24 import *
import model24 as neural
import run24 as runner
from execution24 import simulate
from audit24 import replay
import torch
from torch import nn
from sklearn.metrics import log_loss
from dataclasses import replace
import time,gc

class MultiScale(nn.Module):
    def __init__(self,means=None,prior=None):
        super().__init__()
        self.project=nn.Sequential(nn.Linear(441,32),nn.LayerNorm(32),nn.GELU())
        self.combine=nn.Sequential(nn.Linear(160,32),nn.GELU())
        self.direction=nn.Linear(32,3);self.value=nn.Linear(32,3)
        nn.init.zeros_(self.value.weight)
        if means is not None:
            with torch.no_grad():self.value.bias.copy_(torch.as_tensor(means/5.,dtype=torch.float32))
        if prior is not None:
            with torch.no_grad():self.direction.bias.copy_(torch.as_tensor(np.log(prior),dtype=torch.float32))
    def forward(self,x,lengths):
        z=self.project(x);age=x[:,:,-3]*120.;present=x[:,:,-1]>0
        end=z[torch.arange(len(x),device=x.device),lengths.to(x.device)-1]
        states=[end]
        for left,right in ((-1.,8.),(8.,30.),(30.,60.),(60.,120.001)):
            mask=(age>left)&(age<=right)&present
            states.append((z*mask[:,:,None]).sum(1)/mask.sum(1).clamp(min=1)[:,None])
        h=self.combine(torch.cat(states,dim=1))
        return self.direction(h),self.value(h)

def freeze_extension():
    path=OUT/'multiscale_plan.json'
    plan=dict(model='MultiScale120',architecture='All438+3 snapshots; shared441->32; last+mean embeddings in age bins0-8/8-30/30-60/60-120;160->32;direction3/value3',
        initialization='value head starts at historical weighted target means; direction bias historical prior',
        reason='v24 GRU long-history ablation nearly invariant and 8s net MAE worse than constant; explicit history path and centered return heads address both jointly',
        rounds='same3 chronological folds; same inner120s purge; epoch selection uses direction logloss; same 30-policy June18 search, then frozen June22-24',
        uncertainty='Follow-up was designed after seeing original v24 retrospective final results. All7 days already researched. Not independent confirmation.',
        selected_model='single predeclared pooling architecture, no final-date model selection',
        source_hash=digest(Path(__file__)),parent_plan_hash=digest(OUT/'plan.json'),independent_unseen=False)
    if path.exists():assert read(path)==plan
    else:dump(path,plan)

def fit_phase(b,y,rows,valid,epochs,phase):
    w=day_weights(b.data.iloc[rows]);means=np.average(y.iloc[rows][['net8_long','net8_short','range8']],weights=w,axis=0)
    prior=np.bincount(y.direction.iloc[rows].to_numpy(int),weights=w,minlength=3)/w.sum()
    neural.Model=lambda:MultiScale(means,prior)
    return neural.fit(b,y,rows,valid,120,epochs,phase)

def train(phase):
    stem=f'multiscale120_{phase}';checkpoint=OUT/'models'/f'{stem}.json'
    if checkpoint.exists():
        r=read(checkpoint)
        assert r['plan_hash']==digest(OUT/'multiscale_plan.json')
        for p,h in r['files'].items():assert digest(OUT/p)==h
        return r
    torch.set_num_threads(4);torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_tf32=True
    torch.cuda.reset_peak_memory_stats();started=time.monotonic()
    b,_,ready=context();y=pd.read_parquet(OUT/'labels.parquet')
    # Exact same historical anchors and validation boundary as the frozen GRU.
    original=joblib.load(OUT/'models'/f'gru120_{phase}.joblib')
    rows=original['training_rows'];inner=original['inner_rows'];valid=original['inner_validation_rows']
    early,epochs=fit_phase(b,y,inner,valid,NEURAL['epochs'],phase)
    bundle,_=fit_phase(b,y,rows,None,epochs,phase)
    bundle.update(seconds=120,features=FEATURES,training_rows=rows,inner_rows=inner,inner_validation_rows=valid,
        epochs=epochs,early_history=early['history'],class_prior=original['class_prior'],target_means=original['target_means'],next_ns=original['next_ns'])
    test=np.flatnonzero(b.data.trade_date.isin(FOLDS[phase][1]).to_numpy()&ready)
    neural.Model=MultiScale;p=neural.infer(bundle,b,test)
    scores=b.data.iloc[test][META].copy().reset_index(drop=True)
    scores[['p_down','p_flat','p_up','pred_net8_long','pred_net8_short','pred_range8']]=p;scores['pred_range8']=scores.pred_range8.clip(lower=0)
    for name in EXIT_FACTORS:scores[name]=np.asarray(b.values[test,FEATURES.index(name)])
    scores['factor_row']=test
    scores.to_parquet(OUT/'predictions'/f'{stem}.parquet',index=False);joblib.dump(bundle,OUT/'models'/f'{stem}.joblib')
    r=dict(model='MultiScale120',phase=phase,epochs=epochs,training_rows=len(rows),prediction_rows=len(test),parameters=bundle['parameters'],
        elapsed_seconds=time.monotonic()-started,gpu_peak_gib=torch.cuda.max_memory_allocated()/1024**3,
        last_label_ns=int(max(y.last_label_ns.iloc[rows].max(),y.net_exit_ns.iloc[rows].max())),next_ns=bundle['next_ns'],
        metrics=neural.metrics(scores,y,original['class_prior'],original['target_means']),plan_hash=digest(OUT/'multiscale_plan.json'),
        files={f'{folder}/{stem}.{ext}':digest(OUT/folder/f'{stem}.{ext}') for folder,ext in [('models','joblib'),('predictions','parquet')]})
    dump(checkpoint,r);print('MULTISCALE TRAIN',r,flush=True);return r

def scores(phase):return pd.read_parquet(OUT/'predictions'/f'multiscale120_{phase}.parquet')

def strategy(f,threshold,vol,vt,policy,tag,books,scenario='base'):
    s=runner.signals(f,threshold,vol,vt)
    ex=replace(EX,latency=.5) if scenario=='latency500ms' else replace(EX,slip_ticks=EX.slip_ticks+1) if scenario=='extra_tick' else EX
    fee=40. if scenario=='extra_fee40' else 0.
    t,a=simulate(s,POLICIES[policy],books,f,ex,fee)
    csv(OUT/'trades'/f'{tag}.csv',t);dump(OUT/'trades'/f'{tag}.json',a)
    other,a2=replay(s,f,books,POLICIES[policy],ex,fee)
    assert a==a2 and len(other)==len(t)
    for actual,expected in zip(t.itertuples(index=False),other):
        for name in ('decision_ns','direction','entry_ns','exit_ns','trigger_ns','net_cny','path_min','path_max'):
            assert getattr(actual,name)==expected[name],(tag,name)
        assert actual.exit_reason==expected['reason']
    return dict(tag=tag,threshold=threshold,volatility=vol,vol_threshold=vt,policy=policy,scenario=scenario,**statistics(t,a))

def main():
    freeze_extension();metrics=[]
    for phase in (DATES[2],DATES[3]):
        r=train(phase);metrics.append(dict(model=r['model'],phase=phase,**r['metrics']))
    f=scores(DATES[2]);f=f[eligible(f)].copy();f['second']=f.ts_ns//10**9
    vt=float(f.drop_duplicates(['session_id','second']).pred_range8.quantile(.75))
    books=joblib.load(ROOT/OLD['books_path']);f=scores(DATES[3]);grid=[]
    for threshold in (.4,.5,.6):
        for vol in (False,True):
            for policy in POLICIES:
                grid.append(strategy(f,threshold,vol,vt,policy,f'ms_tune_p{threshold}_v{int(vol)}_{policy}',books))
    grid=pd.DataFrame(grid);csv(OUT/'多尺度前日参数搜索.csv',grid)
    eligible_grid=grid[grid.trades.ge(3)&grid.unresolved_positions.eq(0)]
    candidate=(eligible_grid if len(eligible_grid) else grid).sort_values(['utility','tag'],ascending=[False,True]).iloc[0]
    selection=dict(threshold=float(candidate.threshold),volatility=bool(candidate.volatility),vol_threshold=vt,policy=candidate.policy,
        early_trades=int(candidate.trades),early_net=float(candidate.net_cny),early_pass=bool(candidate.trades>=3 and candidate.net_cny>0),
        production_policy='cash',independent_unseen=False)
    path=OUT/'multiscale_selection.json'
    if path.exists():assert read(path)==selection
    else:dump(path,selection)
    print('MULTISCALE FROZEN',selection,flush=True)
    r=train('final');metrics.append(dict(model=r['model'],phase='final',**r['metrics']));csv(OUT/'多尺度模型预测得分.csv',pd.DataFrame(metrics))
    f=scores('final');final=[]
    for policy in dict.fromkeys(['base60',selection['policy'],'fast60','patient120']):
        final.append(strategy(f,selection['threshold'],selection['volatility'],vt,policy,f'ms_final_{policy}',books))
    csv(OUT/'多尺度最终策略结果.csv',pd.DataFrame(final))
    stress=[]
    for scenario in ('latency500ms','extra_tick','extra_fee40'):
        stress.append(strategy(f,selection['threshold'],selection['volatility'],vt,selection['policy'],f'ms_stress_{scenario}',books,scenario))
    csv(OUT/'多尺度执行压力测试.csv',pd.DataFrame(stress))
    dump(OUT/'multiscale_audit.json',dict(passed=True,independent_replays=len(grid)+len(final)+len(stress),
        independent_trade_records=int(grid.trades.sum()+sum(r['trades'] for r in final+stress)),models=3,independent_unseen=False))
    print('MULTISCALE FINAL\n'+pd.DataFrame(final).to_string(index=False),flush=True)

if __name__=='__main__':main()
