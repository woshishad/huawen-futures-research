from common43 import *
from execution43 import *
import argparse

def recipes(model):
    rows=[]
    gates=[('classifier',d,q) for d in [.45,.55] for q in [.5,.65]]+[('regression',.45,0.)]
    for gate,d,q in gates:
        for policy in POLICIES:
            for spacing in [0,20]:
                rows.append(dict(id=f'{model}_{gate}_d{d:g}_q{q:g}_{policy}_s{spacing}',model=model,gate=gate,direction_p=d,cost_p=q,policy=policy,spacing=spacing))
    return rows

def replay(r,phase,sessions,stress='base',trace=False):
    tag=f"{r['id']}_{phase}_{stress}";cp=OUT/'runs'/f'{tag}.json'
    if cp.exists():
        obj=read(cp)
        for p,h in obj['files'].items():assert digest(OUT/p)==h
        return obj['result']
    slip=1. if stress=='slip1' else .5;latency=.5 if stress=='latency500' else .1
    override=None
    if stress=='fixed10':override=dict(POLICIES[r['policy']],horizon=10,reverse=False,trail=False)
    if stress=='no_reverse':override=dict(POLICIES[r['policy']],reverse=False)
    t,stats,daily,curve=simulate(sessions,r,slip=slip,latency=latency,trace=trace,policy_override=override,cap=1 if stress=='cap1' else 10)
    result=dict(**r,phase=phase,stress=stress,**stats,min_day_net=float(daily.net_cny.min()),max_day_drawdown=float(daily.mtm_drawdown.max()))
    tp=OUT/'runs'/f'{tag}.parquet';dp=OUT/'runs'/f'{tag}_daily.csv';t.to_parquet(tp,index=False);csv(dp,daily)
    files=[tp,dp]
    if trace:
        ep=OUT/'runs'/f'{tag}_equity.parquet';curve.to_parquet(ep,index=False);files.append(ep)
    dump(cp,dict(result=result,files={str(p.relative_to(OUT)):digest(p) for p in files},prediction_hash=digest(OUT/'predictions'/f"{r['model']}_{phase}.parquet")))
    print('REPLAY',tag,'trades',len(t),'net',stats['net_cny'],flush=True)
    return result

def main(stage):
    books=joblib.load(ROOT/OLD['books_path']);rows=[];models=FAMILIES+['blend_equal','blend_stacked']
    if stage=='early':
        for model in models:
            for phase in PHASES[:2]:
                pred=pd.read_parquet(OUT/'predictions'/f'{model}_{phase}.parquet');sessions=prepare_sessions(pred,books)
                for r in recipes(model):rows.append(replay(r,phase,sessions))
        frame=pd.DataFrame(rows);csv(OUT/'strategies_early.csv',frame)
        agg=frame.groupby(['id','model']).agg(trades=('trades','sum'),net_cny=('net_cny','sum'),worst_day=('min_day_net','min'),drawdown=('max_day_drawdown','max'),unresolved=('unresolved','sum')).reset_index()
        agg['qualified']=(agg.trades>=10)&(agg.worst_day>0)&agg.unresolved.eq(0)
        agg['active']=agg.trades.gt(0)&agg.unresolved.eq(0);agg['score']=agg.net_cny-.25*agg.drawdown
        agg=agg.sort_values(['qualified','active','score','id'],ascending=[False,False,False,True]);csv(OUT/'strategy_ranking.csv',agg)
        selected=agg.groupby('model',sort=False).head(1);ids=selected.id.tolist()
        recipe_map={r['id']:r for m in models for r in recipes(m)}
        obj=dict(official=agg.loc[agg.qualified,'id'].iloc[0] if agg.qualified.any() else 'cash',diagnostic=agg.iloc[0].id,
            per_model=[recipe_map[k] for k in ids],selection_dates=PHASES[:2],ranking_hash=digest(OUT/'strategy_ranking.csv'))
        p=OUT/'strategy_selection.json'
        if p.exists():assert read(p)==obj
        else:dump(p,obj)
        print('STRATEGY_SELECTED',obj['official'],obj['diagnostic'],flush=True)
    else:
        sel=read(OUT/'strategy_selection.json')
        for r in sel['per_model']:
            pred=pd.read_parquet(OUT/'predictions'/f"{r['model']}_final.parquet");sessions=prepare_sessions(pred,books)
            stresses=['base','slip1','latency500']
            if r['id'] in [sel['diagnostic'],sel['official']]:stresses+=['fixed10','no_reverse','cap1']
            for stress in stresses:rows.append(replay(r,'final',sessions,stress,trace=r['id'] in [sel['diagnostic'],sel['official']]))
        csv(OUT/'strategies_final.csv',pd.DataFrame(rows))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['early','final']);main(p.parse_args().stage)
