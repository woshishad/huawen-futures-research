"""Early-only model routing, causal strategy search and frozen later-date replay."""
from common38 import *
from metrics38 import score
from execution38 import prepare,simulate
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import replace
import argparse


def prediction(model,phase):
    return pd.read_parquet(OUT/'predictions'/f'{model}_{phase}.parquet')


def model_selection():
    scores=pd.concat([pd.read_csv(OUT/'checkpoints'/f'{m}_{p}_scores.csv') for m in CONFIGS for p in PHASES[:2]],ignore_index=True)
    g=scores[scores.day.eq('all')].copy()
    g['loss']=np.where(g.target.eq('direction'),g.logloss/g.baseline_logloss,g.relative_rmse)
    means=g.groupby(['model','target']).loss.mean().unstack()
    overall=means.mean(axis=1).sort_values()
    tree=overall.loc[[c['id'] for c in TREE]].idxmin();neural=overall.loc[[c['id'] for c in NEURAL]].idxmin()
    route={t:means[t].idxmin() for t in ['direction',*TARGETS]}
    data=dict(tree=tree,neural=neural,route=route,blend=[tree,neural],
              strategy_models=list(dict.fromkeys(['cat438',tree,neural,'blend','route'])),
              selection='Equal-day normalized task loss June17/18 only',early_scores_hash=digest(OUT/'plan.json'))
    path=OUT/'model_selection.json'
    if path.exists():assert read(path)==data
    else:dump(path,data)
    csv(OUT/'model_ranking_early.csv',means.assign(overall=overall).reset_index())
    return data


def ensembles(phase,selection):
    meta,labels,_,_=load();test=np.flatnonzero(meta.trade_date.isin(FOLDS[phase][1]))
    bundle=joblib.load(OUT/'models'/f'cat438_{phase}.joblib')
    cache={m:prediction(m,phase) for m in set(selection['route'].values())|set(selection['blend'])}
    for name in ['blend','route']:
        frame=next(iter(cache.values())).copy()
        if name=='blend':
            columns=PROBS+TARGETS+['raw_'+n for n in TARGETS]
            frame[columns]=sum(cache[m][columns].to_numpy() for m in selection['blend'])/len(selection['blend'])
        else:
            for target,model in selection['route'].items():
                columns=PROBS if target=='direction' else [target,'raw_'+target]
                frame[columns]=cache[model][columns].to_numpy()
        frame.to_parquet(OUT/'predictions'/f'{name}_{phase}.parquet',index=False)
        csv(OUT/'checkpoints'/f'{name}_{phase}_scores.csv',score(frame,labels.iloc[test].reset_index(drop=True),bundle,name,phase))


def recipes(models):
    rows=[]
    stages=[('direction','price',0.),('net','price',0.),('space','price',1.25),
            ('space_strict','price',2.),('reverse','reverse',1.25),('value','value',1.25)]
    for m in models:
        for p in [.45,.55,.65]:
            for stage,manage,space in stages:
                for h in [60,120]:
                    for spacing in [30,120]:
                        rows.append(dict(id=f'{m}_p{p:g}_{stage}_h{h}_s{spacing}',model=m,probability=p,
                            stage=stage,manage=manage,space=space,horizon=h,spacing=spacing,daily_limit=20))
    return rows


def policy(recipe):
    return dict(horizon=recipe['horizon'],take=500. if recipe['horizon']==60 else 800.,
                stop=400. if recipe['horizon']==60 else 500.,manage=recipe['manage'],
                spacing=recipe['spacing'],daily_limit=recipe['daily_limit'])


def signals(pred,recipe):
    f=pred.copy();p=f[PROBS].to_numpy();winner=p.argmax(1)
    sign=np.where(winner==2,1,np.where(winner==0,-1,0))
    active=(winner!=1)&(p.max(1)>recipe['probability'])
    long=sign==1
    selected=np.where(long,f.net8_long_bps,f.net8_short_bps)
    raw=np.where(long,f.raw_net8_long_bps,f.raw_net8_short_bps)
    if recipe['stage']!='direction':active&=(selected>0)&(raw>0)
    if recipe['space']>0:
        roundtrip=(f.spread.to_numpy()*TICK_VALUE+COST.fee+COST.slippage)/f.notional_cny.to_numpy()*10000
        active&=f.range60_bps.to_numpy()>recipe['space']*roundtrip
        active&=f.rv60_bps.to_numpy()>(1. if recipe['space']<2 else 2.)*roundtrip
    f['entry_sign']=np.where(active,sign,0)
    return f


def terms(stress):
    cost=replace(COST,open_cny=40) if stress=='fee40' else replace(COST,slip_ticks=1) if stress=='slip1' else COST
    return cost,.5 if stress=='latency500' else .1,1 if stress=='cap1' else 10


def run_group(model,phase,items,stress='base',trace=False):
    books=joblib.load(ROOT/OLD['books_path']);pred=prediction(model,phase);results=[]
    cost,latency,cap=terms(stress)
    for number,r in enumerate(items):
        tag=f"{r['id']}_{phase}_{stress}";cp=OUT/'runs'/f'{tag}.json'
        if cp.exists():
            saved=read(cp);assert saved['plan_hash']==digest(OUT/'execution_plan.json')
            assert saved['trades_hash']==digest(OUT/'runs'/f'{tag}.parquet')
            results.append(saved['result']);continue
        sessions=prepare(signals(pred,r),books)
        t,stats,daily,curve=simulate(sessions,policy(r),cap=cap,cost=cost,latency=latency,trace=trace)
        result=dict(**r,phase=phase,stress=stress,cap=cap,tag=tag,**stats)
        result['min_day_net']=float(daily.net_cny.min())
        result['max_day_dd']=float(daily.mtm_drawdown.max())
        result['min_daily_entries']=int(daily.entries.min());result['max_daily_entries']=int(daily.entries.max())
        result['mean_daily_entries']=float(daily.entries.mean())
        result['days_10_20']=int(daily.entries.between(10,20).sum())
        result['market_episodes']=int(((t.decision_ns.diff()>120*NS)|(t.session_id!=t.session_id.shift())).sum()) if len(t) else 0
        result['long_trades']=int(t.direction.eq(1).sum());result['short_trades']=int(t.direction.eq(-1).sum())
        t.to_parquet(OUT/'runs'/f'{tag}.parquet',index=False)
        csv(OUT/'runs'/f'{tag}_daily.csv',daily)
        if trace:curve.to_parquet(OUT/'curves'/f'{tag}.parquet',index=False)
        dump(cp,dict(result=result,plan_hash=digest(OUT/'execution_plan.json'),
                     prediction_hash=digest(OUT/'predictions'/f'{model}_{phase}.parquet'),
                     trades_hash=digest(OUT/'runs'/f'{tag}.parquet')))
        results.append(result)
        if number%12==0:print('REPLAY',model,phase,stress,number,len(items),flush=True)
    return results


def choose(early,grid):
    pooled=early.groupby('id').agg(net_cny=('net_cny','sum'),trades=('trades','sum'),worst_day=('min_day_net','min'),
        max_day_dd=('max_day_dd','max'),min_daily_entries=('min_daily_entries','min'),
        max_daily_entries=('max_daily_entries','max'),unresolved=('unresolved_positions','sum')).reset_index()
    pooled['score']=pooled.net_cny-.25*pooled.max_day_dd
    pooled['pass']=(pooled.min_daily_entries>=10)&(pooled.max_daily_entries<=20)&(pooled.worst_day>0)&pooled.unresolved.eq(0)
    lookup={r['id']:r for r in grid}
    pooled['model']=pooled.id.map(lambda i:lookup[i]['model']);pooled['stage']=pooled.id.map(lambda i:lookup[i]['stage'])
    pooled=pooled.sort_values(['pass','score','id'],ascending=[False,False,True])
    active=pooled[pooled.trades.ge(10)&pooled.unresolved.eq(0)]
    if not len(active):active=pooled[pooled.trades.gt(0)&pooled.unresolved.eq(0)]
    picks=[]
    if len(active):picks.append(active.iloc[0].id)
    for key in ['model','stage']:
        picks.extend(active.drop_duplicates(key).id.tolist())
    # Freeze matched entry filters and exit ablations using the diagnostic's other settings.
    if picks:
        anchor=lookup[picks[0]]
        picks.extend([r['id'] for r in grid if r['model']==anchor['model'] and
                      r['probability']==anchor['probability'] and r['horizon']==anchor['horizon'] and r['spacing']==anchor['spacing']])
    official=pooled.loc[pooled['pass'],'id'].iloc[0] if pooled['pass'].any() else 'cash'
    value=dict(official=official,diagnostic=picks[0] if picks else None,ids=list(dict.fromkeys(picks)),
               recipes=[lookup[k] for k in dict.fromkeys(picks)],
               reason='June17/18 only; each day10-20fills, both profitable, no unresolved required for deployment',
               early_hash=digest(OUT/'strategies_early.csv'),model_selection_hash=digest(OUT/'model_selection.json'))
    path=OUT/'selection.json'
    if path.exists():assert read(path)==value
    else:dump(path,value)
    csv(OUT/'strategy_ranking_early.csv',pooled)
    return value


def main(phase):
    freeze()
    selection=model_selection() if phase=='early' else read(OUT/'model_selection.json')
    phases=PHASES[:2] if phase=='early' else ['final']
    for ph in phases:ensembles(ph,selection)
    grid=recipes(selection['strategy_models'])
    ep=dict(recipes=grid,model_selection=digest(OUT/'model_selection.json'),
            code={n:digest(SOURCE/n) for n in ['execution38.py','evaluate38.py']},
            design_hash=digest(OUT/'plan.json'))
    path=OUT/'execution_plan.json'
    if path.exists():assert read(path)==ep
    else:dump(path,ep)
    chosen=read(OUT/'selection.json') if phase=='final' else None
    items=grid if phase=='early' else chosen['recipes']
    results=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(run_group,m,ph,[r for r in items if r['model']==m],stress,phase=='final')
                 for ph in phases for m in sorted(set(r['model'] for r in items))
                 for stress in (['base'] if phase=='early' else ['base','cap1','fee40','slip1','latency500'])]
        for f in as_completed(futures):results.extend(f.result())
    frame=pd.DataFrame(results).sort_values('tag');csv(OUT/f'strategies_{phase}.csv',frame)
    if phase=='early':print('SELECTION',choose(frame,grid),flush=True)
    else:print('FINAL_REPLAYS',len(frame),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['early','final']);main(p.parse_args().phase)
