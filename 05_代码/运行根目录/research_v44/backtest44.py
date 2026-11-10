"""Past-only EV bins/frequency levels, early freeze, full-policy stresses."""
from common44 import *
from execution44 import prepare_sessions,simulate
import argparse

def specifications(stage):
    if stage=='S1':return [dict(id=f'S1_{k}',stage='S1',family=k,branch='S1') for k in ['catboost','xgboost','lightgbm']]
    from train44 import core,reduced
    if stage in ['L1','L2']:return [c for c in core() if c['stage']==stage]
    if stage=='F1':return reduced()
    return [dict(id='M1_equal',stage='M1',branch=read(OUT/'label_selection.json')['selected']['branch']),dict(id='M1_routed',stage='M1',branch=read(OUT/'label_selection.json')['selected']['branch'])]

def frames(cfg,phase,meta,y,z):
    if cfg['stage']=='S1':
        f=pd.read_parquet(BASE/'predictions'/f"{cfg['family']}_{phase}.parquet")
        f['label_row']=np.flatnonzero(meta.trade_date.isin(FOLDS[phase][1]))
        c=pd.read_parquet(BASE/'predictions'/f"{cfg['family']}_{phase}_cal.parquet")
        yy=y.copy();yy['last_ns']=np.maximum(y.last_ns,z.last_ns);_,_,policy,_=partitions(meta,yy,phase);c=c[c.label_row.isin(policy)].reset_index(drop=True)
    else:
        f=pd.read_parquet(OUT/'predictions'/f"{cfg['id']}_{phase}.parquet");c=pd.read_parquet(OUT/'predictions'/f"{cfg['id']}_{phase}_cal.parquet")
    return f,c

def ev_calibration(cal,z):
    maps={}
    # Outcome values are from pre-test policy-calibration rows, not new trades.
    for side in ['short','long']:
        target=z['net_'+side+'_10'].iloc[cal.label_row].to_numpy();status=z['status_'+side+'_10'].iloc[cal.label_row].to_numpy()
        q=cal['p_cost_'+side].to_numpy();c=cal.known_cost_cny.to_numpy();good=np.isfinite(target)&(status==1)
        cuts=np.unique(np.quantile(q[good],[0,.5,.75,.9,.97,1.]));cuts[0]=-np.inf;cuts[-1]=np.inf
        bounded=np.clip(target/c,-3.5,3.5);prior=float(np.mean(bounded[good]));means=[];counts=[]
        for lo,hi in zip(cuts[:-1],cuts[1:]):
            mask=good&(q>=lo)&(q<hi);n=int(mask.sum());means.append(float((bounded[mask].sum()+5*prior)/(n+5)) if n>=8 else min(prior,0.));counts.append(n)
        maps[side]=dict(cuts=cuts,means=means,counts=counts,prior=prior)
    return maps

def apply_ev(frame,maps):
    f=frame.copy()
    for side in ['short','long']:
        m=maps[side];idx=np.searchsorted(m['cuts'][1:-1],f['p_cost_'+side].to_numpy(),side='right');ev=np.array(m['means'])[idx]*f.known_cost_cny.to_numpy()
        if 'model_ev_'+side in f:ev=np.minimum(ev,f['model_ev_'+side].to_numpy())
        f['ev_'+side]=ev
    return f

def event_count(f,threshold):
    p=f[PRED_COLS].to_numpy();winner=p[:,:3].argmax(1);sign=np.where(winner==2,1,np.where(winner==0,-1,0));q=np.where(sign==1,p[:,4],p[:,3]);ev=np.where(sign==1,f.ev_long,f.ev_short)
    good=(sign!=0)&(p[np.arange(len(f)),winner]>=.45)&(q>=threshold)&(f.spread.to_numpy()<=3)&(f.close_ns.to_numpy()-f.ts_ns.to_numpy()>30*NS)
    n=0;last=-2**63
    for stamp in f.ts_ns.to_numpy()[good]:
        now=int(stamp)
        if now-last>=20*NS:n+=1;last=now
    return n

def calibrate(cfg,phase,cal,meta,z):
    maps=ev_calibration(cal,z);c=apply_ev(cal,maps)
    # Exposure fraction uses observed historical anchors per historical date.
    full=meta[['trade_date','session_id','ts_ns']].copy();full['bucket']=full.ts_ns//(2*NS);full=full.drop_duplicates(['session_id','bucket'])
    counts=full.groupby('trade_date').size();exposure=sum(len(g)/counts.loc[day] for day,g in cal.groupby('trade_date'))
    grid=np.round(np.arange(.15,.951,.025),3);rates=[event_count(c,q)/max(exposure,.01) for q in grid]
    thresholds={str(target):float(grid[min(range(len(grid)),key=lambda j:(abs(rates[j]-target),-grid[j]))]) for target in [8,12,15]}
    # Infinite bin edges are stored with finite sentinels in strict JSON.
    serial={s:dict(m,cuts=np.nan_to_num(m['cuts'],posinf=2.,neginf=-1.)) for s,m in maps.items()}
    dump(OUT/'checkpoints'/f"{cfg['id']}_{phase}_policy.json",dict(maps=serial,thresholds=thresholds,exposure_days=float(exposure),cal_rows=cal.label_row.to_numpy(),frequency_grid=[dict(q=float(q),events_per_day=float(r)) for q,r in zip(grid,rates)]))
    return maps,thresholds

def recipe(cfg,target,threshold,guard=True):
    mode='economic' if guard else 'diagnostic'
    return dict(id=f"{cfg['id']}_{mode}_budget{target}",model=cfg['id'],stage=cfg['stage'],mode=mode,require_ev=guard,gate='classifier',direction_p=.45,cost_p=threshold,policy='matched60',spacing=20,daily_cap=15,adverse=.5,take_multiple=.5,weak_exit=True,dedup=True,budget=target)

def replay(r,phase,sessions,stress='base'):
    name=f"{r['id']}_{phase}_{stress}";cp=OUT/'runs'/f'{name}.json'
    if cp.exists():return read(cp)['result']
    trades,stats,daily,curve=simulate(sessions,r,slip=1. if stress=='slip1' else .5,latency=.5 if stress=='latency500' else .1,trace=False)
    daily['net_per_lot']=daily.net_cny/daily.trades.replace(0,np.nan);daily['in_8_12']=daily.entries.between(8,12);daily['fixed_extra100_net']=daily.net_cny-100*daily.trades
    for k,v in dict(model=r['model'],stage=r['stage'],mode=r['mode'],phase=phase,stress=stress,recipe=r['id']).items():daily[k]=v
    tp=OUT/'runs'/f'{name}.parquet';dp=OUT/'runs'/f'{name}_daily.csv';trades.to_parquet(tp,index=False);csv(dp,daily)
    result=dict(**r,phase=phase,stress=stress,**stats,net_per_lot=float(stats['net_cny']/stats['trades']) if stats['trades'] else None,
        in_8_12_days=int(daily.in_8_12.sum()),days=len(daily),min_day_net=float(daily.net_cny.min()),max_day_net=float(daily.net_cny.max()),
        entries_by_day='/'.join(daily.entries.astype(str)),fixed_extra100_net=stats['net_cny']-100*stats['trades'])
    dump(cp,dict(result=result,files={str(p.relative_to(OUT)):digest(p) for p in [tp,dp]}));print('REPLAY',name,stats['trades'],stats['net_cny'],flush=True)
    return result

def run(stage,part):
    meta,y,z=load();books=joblib.load(ROOT/OLD['books_path']);rows=[]
    specs=specifications(stage)
    selection=OUT/f'{stage}_strategy_selection.json'
    if part=='early':
        for cfg in specs:
            for phase in PHASES[:2]:
                f,c=frames(cfg,phase,meta,y,z);maps,thresholds=calibrate(cfg,phase,c,meta,z);sessions=prepare_sessions(apply_ev(f,maps),books)
                for target in [8,12,15]:
                    for guard in [True,False]:rows.append(replay(recipe(cfg,target,thresholds[str(target)],guard),phase,sessions))
        df=pd.DataFrame(rows);csv(OUT/f'{stage}_early.csv',df)
        rank=df.groupby(['id','model','mode','budget'],as_index=False).agg(net_cny=('net_cny','sum'),trades=('trades','sum'),drawdown=('max_drawdown','sum'),min_day_net=('min_day_net','min'),in_8_12_days=('in_8_12_days','sum'),unresolved=('unresolved','sum'))
        rank['qualified']=rank['mode'].eq('economic')&rank.in_8_12_days.eq(2)&rank.min_day_net.gt(0)&rank.unresolved.eq(0)
        rank['active']=rank.trades.gt(0)&rank.unresolved.eq(0);rank['score']=rank.net_cny-.25*rank.drawdown
        rank=rank.sort_values(['qualified','active','score','id'],ascending=[False,False,False,True]);csv(OUT/f'{stage}_ranking.csv',rank)
        obj=dict(per_model=rank.groupby(['model','mode'],sort=False).head(1)[['model','mode','budget']].to_dict('records'),diagnostic=rank.iloc[0].id,qualified_ids=rank.loc[rank.qualified,'id'].tolist(),selection_dates=PHASES[:2])
        if selection.exists():assert read(selection)==obj
        else:dump(selection,obj)
        # Stress each selected early candidate, making every step comparable.
        for sel in obj['per_model']:
            cfg=next(c for c in specs if c['id']==sel['model'])
            for phase in PHASES[:2]:
                f,c=frames(cfg,phase,meta,y,z);maps,thresholds=calibrate(cfg,phase,c,meta,z);sessions=prepare_sessions(apply_ev(f,maps),books)
                for stress in ['slip1','latency500']:rows.append(replay(recipe(cfg,sel['budget'],thresholds[str(sel['budget'])],sel['mode']=='economic'),phase,sessions,stress))
        csv(OUT/f'{stage}_early_with_stress.csv',pd.DataFrame(rows))
    else:
        obj=read(selection)
        for sel in obj['per_model']:
            cfg=next(c for c in specs if c['id']==sel['model']);f,c=frames(cfg,'final',meta,y,z);maps,thresholds=calibrate(cfg,'final',c,meta,z)
            pred=apply_ev(f,maps);pred.to_parquet(OUT/'predictions'/f"{cfg['id']}_final_strategy.parquet",index=False);sessions=prepare_sessions(pred,books)
            for stress in ['base','slip1','latency500']:rows.append(replay(recipe(cfg,sel['budget'],thresholds[str(sel['budget'])],sel['mode']=='economic'),'final',sessions,stress))
        csv(OUT/f'{stage}_final.csv',pd.DataFrame(rows))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['S1','L1','L2','F1','M1']);p.add_argument('part',choices=['early','final']);a=p.parse_args();run(a.stage,a.part)
