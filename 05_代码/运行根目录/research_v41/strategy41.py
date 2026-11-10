"""All-model matched strategy replay with the mandatory two-cost gate."""
from common41 import *
from evaluate41 import prediction
from metrics41 import decisions
from execution41 import prepare,simulate
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse

POLICIES={
 'fixed10':dict(horizon=10,take=None,stop=None,manage='price'),
 'take2c10':dict(horizon=10,take=None,stop=500,manage='price',take_multiple=2.),
 'take2c60':dict(horizon=60,take=None,stop=500,manage='price',take_multiple=2.),
 'fixed60':dict(horizon=60,take=None,stop=None,manage='price'),
 'price60':dict(horizon=60,take=500,stop=400,manage='price'),
 'reverse60':dict(horizon=60,take=500,stop=400,manage='reverse'),
 'value120':dict(horizon=120,take=800,stop=500,manage='value'),
 'trail120':dict(horizon=120,take=None,stop=600,manage='price',arm=400,back=300),
}
BOOKS=None


def init_worker():
    global BOOKS
    BOOKS=joblib.load(ROOT/OLD['books_path'])


def recipes():
    return [dict(**g,id=f"{g['model']}_{g['mode']}_p{g['threshold']:g}_{hold}_s{spacing}",hold=hold,spacing=spacing)
            for g in read(OUT/'selection.json')['gates'] for hold in POLICIES for spacing in [0,30,120]]


def policy(r):
    return dict(POLICIES[r['hold']],spacing=r['spacing'],daily_limit=20)


def terms(stress):
    return (replace(COST,slip_ticks=1.) if stress=='slip1' else COST,
            .5 if stress=='latency500' else .1, 1 if stress=='cap1' else 10)


def signals(pred,r,cost=COST):
    selected,side,_=decisions(pred,r['mode'],r['threshold'],cost=cost)
    f=pred.copy();f['entry_sign']=np.where(selected,np.where(side==0,1,-1),0)
    return f


def run_group(model,phase,items,stresses):
    books=BOOKS if BOOKS is not None else joblib.load(ROOT/OLD['books_path'])
    pred=prediction(model,phase);sessions={};results=[]
    for stress in stresses:
        cost,latency,cap=terms(stress)
        for r in items:
            tag=f"{r['id']}_{phase}_{stress}";cp=OUT/'runs'/f'{tag}.json'
            if cp.exists():
                record=read(cp)
                assert record['trades_hash']==digest(OUT/'runs'/f'{tag}.parquet')
                results.append(record['result']);continue
            key=(r['mode'],r['threshold'],stress)
            if key not in sessions:sessions[key]=prepare(signals(pred,r,cost),books)
            trades,stats,daily,_=simulate(sessions[key],policy(r),cap=cap,cost=cost,latency=latency)
            result=dict(**r,phase=phase,stress=stress,tag=tag,cap=cap,**stats,
                min_day_net=float(daily.net_cny.min()),max_day_dd=float(daily.mtm_drawdown.max()),
                min_daily_entries=int(daily.entries.min()),max_daily_entries=int(daily.entries.max()))
            trades.to_parquet(OUT/'runs'/f'{tag}.parquet',index=False)
            csv(OUT/'runs'/f'{tag}_daily.csv',daily)
            dump(cp,dict(result=result,trades_hash=digest(OUT/'runs'/f'{tag}.parquet')))
            results.append(result)
        print('BACKTEST_MODEL',model,phase,stress,len(items),flush=True)
    return results


def choose(early,items):
    a=early.groupby(['id','model']).agg(trades=('trades','sum'),net=('net_cny','sum'),
        worst=('min_day_net','min'),dd=('max_day_dd','max'),unresolved=('unresolved_positions','sum'),
        min_entries=('min_daily_entries','min')).reset_index()
    a['score']=a.net-.25*a.dd
    a['pass']=(a.worst>0)&a.unresolved.eq(0)&a.min_entries.ge(10)
    a=a.sort_values(['pass','score','id'],ascending=[False,False,True])
    official=a.loc[a['pass'],'id'].iloc[0] if a['pass'].any() else 'cash'
    active=a[a.trades.ge(10)&a.unresolved.eq(0)]
    diagnostic=active.id.iloc[0] if len(active) else None
    # For every model preserve an early-selected representative even if it is
    # cash-like, making all model/strategy outcomes reviewable after the run.
    representatives=a.groupby('model',sort=False).head(1).id.tolist()
    if diagnostic is not None and diagnostic not in representatives:representatives.append(diagnostic)
    result=dict(official=official,diagnostic=diagnostic,representatives=representatives,
                recipes=items,selection_dates=FOLDS[PHASES[0]][1]+FOLDS[PHASES[1]][1],
                early_sha256=digest(OUT/'strategies_early.csv'))
    dump(OUT/'strategy_selection.json',result);csv(OUT/'strategy_ranking_early.csv',a)
    return result


def main(phase):
    freeze();items=recipes();records=[]
    if phase=='final':assert read(OUT/'strategy_selection.json')['recipes']==items
    with ProcessPoolExecutor(max_workers=2,initializer=init_worker) as pool:
        tasks=[pool.submit(run_group,model,ph,[r for r in items if r['model']==model],['base'])
            for ph in (PHASES[:2] if phase=='early' else ['final']) for model in [*CONFIGS,'blend']]
        for task in as_completed(tasks):records.extend(task.result())
        if phase=='final':
            selected=set(read(OUT/'strategy_selection.json')['representatives'])
            tasks=[pool.submit(run_group,model,'final',[r for r in items if r['model']==model and r['id'] in selected],
                               ['slip1','latency500','cap1']) for model in [*CONFIGS,'blend']]
            for task in as_completed(tasks):records.extend(task.result())
    frame=pd.DataFrame(records).sort_values('tag');csv(OUT/f'strategies_{phase}.csv',frame)
    if phase=='early':
        selected=choose(frame,items);print('SELECTION',selected['official'],selected['diagnostic'],flush=True)
    print('DONE',phase,len(frame),'replays',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['early','final']);main(p.parse_args().phase)
