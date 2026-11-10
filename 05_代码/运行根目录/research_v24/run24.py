"""Select model on June17, policy on June18, then evaluate frozen later dates."""
from common24 import *
from model24 import train
from execution24 import simulate
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits
import multiprocessing

def load_scores(seconds,phase):return pd.read_parquet(OUT/'predictions'/f'gru{seconds}_{phase}.parquet')

def signals(f,threshold,volatility,vol_threshold):
    s=f[META].copy();winner=f[['p_down','p_flat','p_up']].to_numpy().argmax(1)
    gate=f.pred_range8.ge(vol_threshold).to_numpy() if volatility else np.ones(len(f),bool)
    s['pred_long']=np.where((winner==2)&gate,f.p_up-threshold,-1.)
    s['pred_short']=np.where((winner==0)&gate,f.p_down-threshold,-1.)
    return s[eligible(s)&s[['pred_long','pred_short']].max(axis=1).gt(0)].reset_index(drop=True)

def one_job(task):
    threadpool_limits(3)
    phase,seconds,threshold,volatility,vol_threshold,policy,tag,kind,scenario=task
    f=load_scores(seconds,phase)
    if kind=='model':s=signals(f,threshold,volatility,vol_threshold)
    else:
        s=pd.read_parquet(PRIOR/'signals'/f'{kind}_{phase}.parquet')
        s=s[eligible(s)&s[['pred_long','pred_short']].max(axis=1).gt(0)]
    ex=replace(EX,latency=.5) if scenario=='latency500ms' else replace(EX,slip_ticks=EX.slip_ticks+1) if scenario=='extra_tick' else EX
    fee=40. if scenario=='extra_fee40' else 0.
    books=joblib.load(ROOT/OLD['books_path'])
    trades,audit=simulate(s,POLICIES[policy],books,f,ex,fee)
    csv(OUT/'trades'/f'{tag}.csv',trades);dump(OUT/'trades'/f'{tag}.json',audit)
    stats=statistics(trades,audit)
    return dict(tag=tag,phase=phase,seconds=seconds,threshold=threshold,volatility=volatility,vol_threshold=vol_threshold,
        policy=policy,kind=kind,scenario=scenario,**stats)

def jobs(tasks):
    with ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('spawn')) as pool:
        return list(pool.map(one_job,tasks))

def main():
    freeze();metrics=[]
    for phase in (DATES[2],DATES[3]):
        phase_records=[]
        for seconds in WINDOWS:
            r=train(seconds,phase);phase_records.append(r);metrics.append(dict(model=r['model'],phase=phase,**r['metrics']))
        if phase==DATES[2]:
            best=min(phase_records,key=lambda r:(r['metrics']['logloss'],r['model']))
            window=int(best['model'].removeprefix('GRU'))
            ref=load_scores(window,phase);ref=ref[eligible(ref)].copy();ref['second']=ref.ts_ns//10**9
            ref=ref.drop_duplicates(['session_id','second']);vol_threshold=float(ref.pred_range8.quantile(.75))
            selected_model=dict(seconds=window,selection_date=phase,logloss=best['metrics']['logloss'],vol_threshold=vol_threshold)
            path=OUT/'model_selection.json'
            if path.exists():assert read(path)==selected_model
            else:dump(path,selected_model)
    selected_model=read(OUT/'model_selection.json');window=selected_model['seconds'];vol_threshold=selected_model['vol_threshold']
    tasks=[]
    for threshold in (.4,.5,.6):
        for vol in (False,True):
            for policy in POLICIES:
                tag=f'tune_p{threshold}_v{int(vol)}_{policy}'
                tasks.append((DATES[3],window,threshold,vol,vol_threshold,policy,tag,'model','base'))
    early=pd.DataFrame(jobs(tasks));csv(OUT/'前日参数搜索.csv',early)
    eligible_grid=early[early.trades.ge(3)&early.unresolved_positions.eq(0)]
    candidates=eligible_grid if len(eligible_grid) else early
    chosen=candidates.sort_values(['utility','tag'],ascending=[False,True]).iloc[0]
    selected=dict(seconds=window,threshold=float(chosen.threshold),volatility=bool(chosen.volatility),vol_threshold=vol_threshold,
        policy=chosen.policy,early_trades=int(chosen.trades),early_net=float(chosen.net_cny),early_pass=bool(chosen.trades>=3 and chosen.net_cny>0 and chosen.unresolved_positions==0),
        production_policy='cash',independent_unseen=False,selection_date=DATES[3])
    path=OUT/'frozen_selection.json'
    if path.exists():assert read(path)==selected
    else:dump(path,selected)
    print('FROZEN POLICY',selected,flush=True)
    for seconds in WINDOWS:
        r=train(seconds,'final');metrics.append(dict(model=r['model'],phase='final',**r['metrics']))
    csv(OUT/'模型预测得分.csv',pd.DataFrame(metrics))
    tasks=[]
    # Fixed selected settings applied to both windows; alternative is sensitivity only.
    for seconds in WINDOWS:
        for policy in dict.fromkeys(['base60',selected['policy'],'fast60','patient120']):
            tag=f'final_gru{seconds}_{policy}'
            tasks.append(('final',seconds,selected['threshold'],selected['volatility'],vol_threshold,policy,tag,'model','base'))
    for kind in ('legacy_rules_direction','direction_only'):
        for policy in ('base60','fast60','patient120'):
            tasks.append(('final',window,0.,False,vol_threshold,policy,f'final_{kind}_{policy}',kind,'base'))
    final=pd.DataFrame(jobs(tasks));csv(OUT/'最终策略结果.csv',final)
    stress=[]
    for kind,policy in [('model',selected['policy']),('legacy_rules_direction','fast60')]:
        for scenario in ('latency500ms','extra_tick','extra_fee40'):
            stress.append(('final',window,selected['threshold'],selected['volatility'],vol_threshold,policy,f'stress_{kind}_{scenario}',kind,scenario))
    csv(OUT/'执行压力测试.csv',pd.DataFrame(jobs(stress)))
    print('FINAL\n'+final[['tag','trades','net_cny','mtm_drawdown']].to_string(index=False),flush=True)
    dump(OUT/'complete.json',dict(completed=True,models=6,early_grid=30,final_replays=len(final),stress_replays=6,independent_unseen=False))

if __name__=='__main__':main()
