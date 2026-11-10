"""Reprice full strategy paths and freeze early exit choices before later evaluation."""
from common29 import *
from execution29 import simulate,resolve


def evaluate(phase):
    books=joblib.load(ROOT/OLD['books_path']);cache={};forecasts={};rows=[];daily=[]
    for recipe in recipes():
        mid,source,variant,policy=[recipe[k] for k in ['model','source','variant','policy']]
        key=f'{source}_{mid}_{variant}_{phase}'
        if key not in cache:
            cache[key]=signals(source,mid,variant,phase)
            cache[key].to_parquet(OUT/'signals'/f'{key}.parquet',index=False)
        s=cache[key]
        if mid!='none' and mid not in forecasts:forecasts[mid]=forecast(mid,phase)
        obs=forecasts.get(mid)
        for stress in (['base'] if phase!='final' else ['base','latency500','extra_half_tick','extra_fee20']):
            ex,cost=scenarios(stress)
            t,audit=simulate(s,POLICIES[policy],books,obs,ex,cost)
            tag=f"{recipe['id']}_{phase}_{stress}"
            csv(OUT/'trades'/f'{tag}.csv',t);dump(OUT/'trades'/f'{tag}.json',audit)
            rows.append(dict(**recipe,phase=phase,stress=stress,tag=tag,model_exits=int(t.prediction_ns.notna().sum()),
                slippage_cny=float(t.slippage_cny.sum()),**statistics(t,audit)))
            if stress=='base':
                for day in s.trade_date.unique():
                    g=t[t.trade_date.eq(day)]
                    daily.append(dict(**recipe,day=day,slippage_cny=float(g.slippage_cny.sum()),**statistics(g,{})))
    result=pd.DataFrame(rows)
    csv(OUT/f'strategy_results_{phase}.csv',result);csv(OUT/f'daily_results_{phase}.csv',pd.DataFrame(daily))
    print(phase,result.query("stress=='base'")[['id','trades','model_exits','net_cny','mtm_drawdown']].to_string(index=False),flush=True)
    return result


def paired():
    books=joblib.load(ROOT/OLD['books_path']);rows=[];summary=[];legacy=[]
    for mid in models():
        s=signals('stack_rules',mid,'direction','final').set_index('ts_ns');obs=forecast(mid,'final')
        for base,new in PAIRS:
            old=pd.read_csv(OUT/'trades'/f'stack_rules_{mid}_direction_{base}_final_base.csv')
            values=[]
            for r in old.itertuples(index=False):
                row=s.loc[r.decision_ns].copy();row['ts_ns']=r.decision_ns
                q=resolve(row,book_arrays(books[r.session_id]),'long' if r.direction==1 else 'short',POLICIES[new],obs[obs.session_id.eq(r.session_id)])
                assert q['filled'] and q['entry_ns']==r.entry_ns
                np.testing.assert_allclose(q['entry_price'],r.entry_price,atol=1e-10,rtol=0)
                values.append(q['net_cny'])
                rows.append(dict(model=mid,base=base,new=new,decision_ns=r.decision_ns,entry_ns=r.entry_ns,
                    old_exit_ns=r.exit_ns,new_exit_ns=q['exit_ns'],base_net=r.net_cny,new_net=q['net_cny'],reason=q['reason']))
            full=pd.read_csv(OUT/'trades'/f'stack_rules_{mid}_direction_{new}_final_base.csv')
            a=float(old.net_cny.sum());b=float(sum(values));c=float(full.net_cny.sum())
            summary.append(dict(model=mid,base=base,new=new,base_trades=len(old),base_net=a,same_entry_net=b,
                exit_effect=b-a,full_strategy_net=c,entry_set_effect=c-b))
        old=pd.read_csv(V27/'trades'/f'{mid}_direction_final_base.csv')
        full=pd.read_csv(OUT/'trades'/f'stack_rules_{mid}_direction_fixed60_final_base.csv')
        matched=[]
        for r in old.itertuples(index=False):
            row=s.loc[r.decision_ns].copy();row['ts_ns']=r.decision_ns
            q=resolve(row,book_arrays(books[r.session_id]),'long' if r.direction==1 else 'short',POLICIES['fixed60'])
            matched.append(q['net_cny'])
        legacy.append(dict(model=mid,old_trades=len(old),old_net=float(old.net_cny.sum()),
            same_fill_new_cost=float(old.net_cny.sum()+len(old)*360),
            same_entry_new_exit=float(sum(matched)),full_trades=len(full),full_net=float(full.net_cny.sum())))
    csv(OUT/'paired/individual.csv',pd.DataFrame(rows));csv(OUT/'paired/summary.csv',pd.DataFrame(summary))
    csv(OUT/'旧新成本分解.csv',pd.DataFrame(legacy))


def main():
    freeze();early=evaluate(EARLY[-1]);chosen=[]
    for mid in models():
        g=early[early.model.eq(mid)&early.variant.eq('direction')&early.policy.ne('fixed8')]
        valid=g[g.trades.ge(3)&g.unresolved_positions.eq(0)].sort_values(['utility','policy'],ascending=[False,True])
        r=valid.iloc[0] if len(valid) else None
        chosen.append(dict(model=mid,policy=r.policy if r is not None else 'cash',
            early_net=float(r.net_cny) if r is not None else None,early_pass=bool(r is not None and r.net_cny>0)))
    selection=dict(candidates=chosen,independent_unseen=False,production_policy='cash')
    path=OUT/'frozen_selection.json'
    if path.exists():assert read(path)==selection
    else:dump(path,selection)
    print('EARLY_SELECTION',selection,flush=True)
    evaluate('final');paired()
    dump(OUT/'complete.json',dict(completed=True,strategy_recipes=len(recipes()),newly_trained_models=0,independent_unseen=False))


if __name__=='__main__':main()
