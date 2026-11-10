"""Matched-horizon strategies and early-only threshold selection."""
from common32 import *
import argparse


def recipes():
    rows=[]
    for config in SPECS:
        for h in HORIZONS:
            for mode in ['direction','net','joint']:
                for p in ([.5,.6] if mode!='net' else [0.]):
                    for threshold in ([0.,.5,1.] if mode!='direction' else [0.]):
                        key=f"{config['id']}_h{h}_{mode}_p{p:g}_e{threshold:g}"
                        rows.append(dict(id=key,model=config['id'],view=config['view'],horizon=h,
                            mode=mode,probability=p,net_threshold_ticks=threshold))
    return rows


def signals(pred,recipe):
    result=pred[META].copy()
    probabilities=pred[['p_down','p_flat','p_up']].to_numpy()
    direction=probabilities.argmax(1)
    values=pred[['ev_long','ev_short']].to_numpy()
    preferred=values.argmax(1)
    for j,side in enumerate(SIDES):
        prob=probabilities[:,2 if side=='long' else 0]
        confirmed=(direction==(2 if side=='long' else 0))&(prob>recipe['probability'])
        positive=(preferred==j)&(values[:,j]>recipe['net_threshold_ticks'])
        if recipe['mode']=='direction':score=np.where(confirmed,prob-recipe['probability'],-1.)
        elif recipe['mode']=='net':score=np.where(positive,values[:,j]-recipe['net_threshold_ticks'],-1.)
        else:score=np.where(confirmed&positive,values[:,j]-recipe['net_threshold_ticks'],-1.)
        result[f'pred_{side}']=score
    return result


def evaluate(phases):
    books=joblib.load(ROOT/OLD['books_path'])
    selected=set(read(OUT/'selection.json')['ids']) if phases==['final'] else set()
    rows=[];days=[];cache={}
    for phase in phases:
        for recipe in recipes():
            key=f"{recipe['model']}_h{recipe['horizon']}_{phase}"
            if key not in cache:cache[key]=pd.read_parquet(OUT/'predictions'/f'{key}.parquet')
            pred=cache[key];s=signals(pred,recipe)
            active=s[s[['pred_long','pred_short']].max(axis=1)>0]
            for stress in ['base']+(['latency500','extra_half_tick','extra_fee20'] if recipe['id'] in selected else []):
                ex,cost=scenarios(stress);tag=f"{recipe['id']}_{phase}_{stress}"
                checkpoint=OUT/'trades'/f'{tag}.json'
                if checkpoint.exists():
                    result=read(checkpoint)
                else:
                    trades,audit=simulate(active,policy(recipe['horizon']),books,ex=ex,cost=cost)
                    csv(OUT/'trades'/f'{tag}.csv',trades)
                    record=dict(**recipe,phase=phase,stress=stress,tag=tag,**statistics(trades,audit))
                    daily=[dict(id=recipe['id'],model=recipe['model'],horizon=recipe['horizon'],
                        phase=phase,stress=stress,day=d,**statistics(trades[trades.trade_date.eq(d)],{}))
                        for d in pred.trade_date.unique()]
                    result=dict(record=record,daily=daily,audit=audit)
                    dump(checkpoint,result)
                rows.append(result['record']);days.extend(result['daily'])
        print('REPLAYED',phase,len(rows),flush=True)
    suffix='final' if phases==['final'] else 'early'
    csv(OUT/f'strategies_{suffix}.csv',pd.DataFrame(rows))
    csv(OUT/f'daily_{suffix}.csv',pd.DataFrame(days))
    return pd.DataFrame(rows)


def choose(early):
    rank=early.groupby(['id','model','view','horizon','mode'],as_index=False).agg(
        net_cny=('net_cny','sum'),trades=('trades','sum'),min_day_net=('net_cny','min'),
        max_day_drawdown=('mtm_drawdown','max'),unresolved=('unresolved_positions','sum'))
    rank['gate_pass']=(rank.min_day_net>0)&(rank.trades>=10)&(rank.unresolved==0)
    rank['utility']=rank.net_cny-.25*rank.max_day_drawdown
    def best(g):
        active=g[(g.trades>=10)&(g.unresolved==0)]
        if not len(active):active=g[g.unresolved==0]
        return active.sort_values(['gate_pass','utility','id'],ascending=[False,False,True]).iloc[0].to_dict()
    choices=[best(g) for _,g in rank.groupby(['model','horizon'])]
    global_choice=best(rank)
    selected=dict(choices=choices,global_choice=global_choice,
        decision='candidate_for_new_dates' if global_choice['gate_pass'] else 'cash',
        ids=sorted({r['id'] for r in choices}),independent_unseen=False)
    path=OUT/'selection.json'
    if path.exists():assert read(path)==selected
    else:dump(path,selected)
    csv(OUT/'early_ranking.csv',rank.sort_values(['gate_pass','utility'],ascending=False))
    dump(OUT/'selection_hash.json',dict(sha256=digest(path),plan_sha256=digest(OUT/'plan.json')))
    print('SELECTED',global_choice,'decision',selected['decision'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['early','final'])
    args=p.parse_args();freeze()
    result=evaluate(PHASES[:2] if args.phase=='early' else ['final'])
    if args.phase=='early':choose(result)
