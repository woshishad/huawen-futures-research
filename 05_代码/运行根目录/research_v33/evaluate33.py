"""Forward-selected strategies using matched eight-second direction and returns."""
from common33 import *
import argparse


def recipes():
    result=[]
    for config in CONFIGS:
        for mode in ['direction','net','joint']:
            for probability in ([.5,.6] if mode!='net' else [0.]):
                for net_cny in ([0.,50.,100.] if mode!='direction' else [0.]):
                    result.append(dict(id=f"{config['id']}_{mode}_p{probability:g}_n{net_cny:g}",
                        model=config['id'],history_seconds=config['seconds'],mode=mode,
                        probability=probability,net_threshold_cny=net_cny))
    return result


def signals(pred,recipe):
    s=pred[META].copy();p=pred[['p_down','p_flat','p_up']].to_numpy()
    direction=p.argmax(1);value=pred[NET].to_numpy()*pred.notional_cny.to_numpy()[:,None]/10000
    preferred=value.argmax(1)
    for j,side in enumerate(SIDES):
        cls=2 if side=='long' else 0
        confirmed=(direction==cls)&(p[:,cls]>recipe['probability'])
        positive=(preferred==j)&(value[:,j]>recipe['net_threshold_cny'])
        if recipe['mode']=='direction':v=np.where(confirmed,p[:,cls]-recipe['probability'],-1.)
        else:
            allowed=positive if recipe['mode']=='net' else positive&confirmed
            v=np.where(allowed,(value[:,j]-recipe['net_threshold_cny'])/100,-1.)
        s[f'pred_{side}']=v
    return s


def evaluate(phases):
    books=joblib.load(ROOT/OLD['books_path']);rows=[];days=[];cache={}
    selected=set(read(OUT/'selection.json')['ids']) if phases==['final'] else set()
    for phase in phases:
        for recipe in recipes():
            key=f"{recipe['model']}_{phase}"
            if key not in cache:cache[key]=pd.read_parquet(OUT/'predictions'/f'{key}.parquet')
            pred=cache[key];s=signals(pred,recipe);active=s[s[['pred_long','pred_short']].max(axis=1)>0]
            for stress in ['base']+(['latency500','extra_half_tick','extra_fee20'] if recipe['id'] in selected else []):
                tag=f"{recipe['id']}_{phase}_{stress}";p=OUT/'trades'/f'{tag}.json'
                if p.exists():item=read(p)
                else:
                    ex,cost=scenarios(stress)
                    trades,audit=simulate(active,policy(),books,ex=ex,cost=cost)
                    csv(OUT/'trades'/f'{tag}.csv',trades)
                    record=dict(**recipe,phase=phase,stress=stress,tag=tag,**statistics(trades,audit))
                    daily=[dict(id=recipe['id'],model=recipe['model'],phase=phase,stress=stress,day=d,
                        **statistics(trades[trades.trade_date.eq(d)],{})) for d in pred.trade_date.unique()]
                    item=dict(record=record,daily=daily,audit=audit);dump(p,item)
                rows.append(item['record']);days.extend(item['daily'])
        print('REPLAY',phase,len(rows),flush=True)
    suffix='final' if phases==['final'] else 'early'
    csv(OUT/f'strategies_{suffix}.csv',pd.DataFrame(rows));csv(OUT/f'daily_{suffix}.csv',pd.DataFrame(days))
    return pd.DataFrame(rows)


def choose(early):
    rank=early.groupby(['id','model','history_seconds','mode'],as_index=False).agg(net_cny=('net_cny','sum'),
        trades=('trades','sum'),min_day_net=('net_cny','min'),max_day_drawdown=('mtm_drawdown','max'),
        unresolved=('unresolved_positions','sum'))
    rank['gate_pass']=(rank.trades>=10)&(rank.min_day_net>0)&(rank.unresolved==0)
    rank['utility']=rank.net_cny-.25*rank.max_day_drawdown
    def best(g):
        active=g[(g.trades>=10)&(g.unresolved==0)]
        if not len(active):active=g[g.unresolved==0]
        return active.sort_values(['gate_pass','utility','id'],ascending=[False,False,True]).iloc[0].to_dict()
    choices=[best(g) for _,g in rank.groupby('model')];global_choice=best(rank)
    selection=dict(choices=choices,global_choice=global_choice,ids=sorted({r['id'] for r in choices}),
        decision='candidate_for_new_dates' if global_choice['gate_pass'] else 'cash',independent_unseen=False)
    path=OUT/'selection.json'
    if path.exists():assert read(path)==selection
    else:dump(path,selection)
    csv(OUT/'early_ranking.csv',rank.sort_values(['gate_pass','utility'],ascending=False))
    dump(OUT/'selection_hash.json',dict(sha256=digest(path),plan_sha256=digest(OUT/'plan.json')))
    print('SELECTED',selection,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['early','final'])
    a=p.parse_args();freeze()
    result=evaluate(PHASES[:2] if a.phase=='early' else ['final'])
    if a.phase=='early':choose(result)
