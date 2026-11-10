"""Historical economic selection, frozen positive-value entries, and controls."""
from common25 import *
from model25 import train
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits
import multiprocessing

def forecast(name,phase):return pd.read_parquet(OUT/'predictions'/f'{name}_{phase}.parquet')

def signals(f,h,buffer,profit_gate,mode='net',rank=None):
    s=f[META].copy();winner=f[['p_down','p_flat','p_up']].to_numpy().argmax(1)
    for side,code,p in [('long',2,f.p_up),('short',0,f.p_down)]:
        allowed=(winner==code)&p.gt(.4).to_numpy()
        if mode=='net':allowed &= f[f'ev_{side}{h}'].gt(buffer).to_numpy()&f[f'profit_{side}{h}'].gt(profit_gate).to_numpy()
        elif mode=='rank':allowed &= f[f'ev_{side}{h}'].gt(rank[side]).to_numpy()
        # Ranking only resolves simultaneous candidates; the direction winner is unique.
        s[f'pred_{side}']=np.where(allowed,p-.4,-1.)
    return s[eligible(s)&s[['pred_long','pred_short']].max(axis=1).gt(0)].reset_index(drop=True)

def reference_rank(name,h):
    f=forecast(name,DATES[3]);f=f[eligible(f)].copy();f['second']=f.ts_ns//10**9
    f=f.drop_duplicates(['session_id','second'])
    return {side:float(f[f'ev_{side}{h}'].quantile(.99)) for side in SIDES}

def run_job(task):
    threadpool_limits(3)
    name,phase,h,buffer,profit_gate,cooldown,mode,scenario,tag=task
    f=forecast(name,phase);rank=reference_rank(name,h) if mode=='rank' else None
    s=signals(f,h,buffer,profit_gate,mode,rank);books=joblib.load(ROOT/OLD['books_path'])
    ex=replace(EX,cooldown=cooldown)
    if scenario=='latency500ms':ex=replace(ex,latency=.5)
    if scenario=='extra_tick':ex=replace(ex,slip_ticks=ex.slip_ticks+1)
    extra=40. if scenario=='extra_fee40' else 0.
    if mode=='factor':
        from execution24 import simulate as simulate_factor
        policy=dict(horizon=h,take=4.,stop=10.,confirm=2.,mode='factor')
        s=signals(f,h,buffer,profit_gate,'net')
        t,a=simulate_factor(s,policy,books,f,ex,extra)
    else:t,a=simulate(s,POLICIES[h],books=books,ex=ex,extra_fee=extra)
    csv(OUT/'trades'/f'{tag}.csv',t);dump(OUT/'trades'/f'{tag}.json',a)
    r=dict(tag=tag,model=name,phase=phase,horizon=h,buffer=buffer,profit_gate=profit_gate,cooldown=cooldown,mode=mode,scenario=scenario,
        candidates=len(s),long_candidates=int(s.pred_long.gt(0).sum()),short_candidates=int(s.pred_short.gt(0).sum()),rank=rank,**statistics(t,a))
    return r

def run_jobs(tasks):
    with ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('spawn')) as pool:return list(pool.map(run_job,tasks))

def main():
    freeze();metrics=[];target_metrics=[];records=[]
    for phase in (DATES[2],DATES[3]):
        r=[train(name,phase) for name in MODELS];records.extend(r)
        if phase==DATES[2]:
            selected=min(r,key=lambda v:(v['metrics']['economic_score'],v['model']))
            choice=dict(model=selected['model'],selection_date=phase,economic_score=selected['metrics']['economic_score'])
            path=OUT/'model_selection.json'
            if path.exists():assert read(path)==choice
            else:dump(path,choice)
    model=read(OUT/'model_selection.json')['model'];tasks=[]
    for buffer in (0.,.5,1.):
        for prob in (0.,.25):
            for h in (60,120):
                for cooldown in (2.,15.):
                    tag=f'tune_ev{buffer}_p{prob}_h{h}_cd{cooldown}'
                    tasks.append((model,DATES[3],h,buffer,prob,cooldown,'net','base',tag))
    early=pd.DataFrame(run_jobs(tasks));csv(OUT/'前日经济参数搜索.csv',early.drop(columns='rank'))
    qualified=early[early.trades.ge(3)&early.unresolved_positions.eq(0)]
    best=(qualified if len(qualified) else early).sort_values(['utility','trades','tag'],ascending=[False,False,True]).iloc[0]
    choice=dict(model=model,horizon=int(best.horizon),buffer=float(best.buffer),profit_gate=float(best.profit_gate),cooldown=float(best.cooldown),
        early_trades=int(best.trades),early_net=float(best.net_cny),early_pass=bool(best.trades>=3 and best.net_cny>0 and best.unresolved_positions==0),
        production_policy='cash',independent_unseen=False)
    path=OUT/'frozen_selection.json'
    if path.exists():assert read(path)==choice
    else:dump(path,choice)
    print('FROZEN',choice,flush=True)
    records.extend(train(name,'final') for name in MODELS)
    for r in records:
        m=dict(r['metrics']);target_metrics.extend(dict(model=r['model'],phase=r['phase'],**t) for t in m.pop('targets'))
        metrics.append(dict(model=r['model'],phase=r['phase'],**m))
    csv(OUT/'模型方向与经济得分.csv',pd.DataFrame(metrics));csv(OUT/'多空净收益预测得分.csv',pd.DataFrame(target_metrics))
    tasks=[]
    for name in MODELS:
        for mode in ('net','direction','rank','factor'):
            tasks.append((name,'final',choice['horizon'],choice['buffer'],choice['profit_gate'],choice['cooldown'],mode,'base',f'final_{name}_{mode}'))
    final=pd.DataFrame(run_jobs(tasks));csv(OUT/'最终策略结果.csv',final.drop(columns='rank'))
    dump(OUT/'历史排序门槛.json',{r['model']:r['rank'] for r in final.to_dict('records') if r['mode']=='rank'})
    stress=[]
    for mode in ('net','direction'):
        for scenario in ('latency500ms','extra_tick','extra_fee40'):
            stress.append((model,'final',choice['horizon'],choice['buffer'],choice['profit_gate'],choice['cooldown'],mode,scenario,f'stress_{mode}_{scenario}'))
    csv(OUT/'执行压力测试.csv',pd.DataFrame(run_jobs(stress)).drop(columns='rank'))
    dump(OUT/'complete.json',dict(completed=True,new_model_bundles=9,early_strategy_searches=24,final_replays=12,stress_replays=6,independent_unseen=False))
    print('FINAL\n'+final[['model','mode','candidates','trades','net_cny']].to_string(index=False),flush=True)

if __name__=='__main__':main()
