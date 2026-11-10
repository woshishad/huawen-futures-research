"""Freeze exit candidates before final evaluation and isolate same-entry value."""
from common28 import *
from execution28 import simulate,resolve
from evaluate26 import stress_settings


def evaluate(phase):
    books=joblib.load(ROOT/OLD['books_path']);records=[];daily=[];side_rows=[]
    for mid in models():
        scores=pd.read_parquet(V27/'signals'/f'{mid}_direction_{phase}.parquet')
        obs=forecast(mid,phase)[META+['p_down','p_flat','p_up']]
        obs.to_parquet(OUT/'observations'/f'{mid}_{phase}.parquet',index=False)
        for name,policy in POLICIES.items():
            for stress in (['base','latency500','extra_tick','extra_fee40'] if phase=='final' else ['base']):
                ex,fee=stress_settings(stress)
                t,audit=simulate(scores,policy,books,obs,ex,fee)
                tag=f'{mid}_{name}_{phase}_{stress}'
                csv(OUT/'trades'/f'{tag}.csv',t);dump(OUT/'trades'/f'{tag}.json',audit)
                records.append(dict(model=mid,policy=name,phase=phase,stress=stress,tag=tag,
                    model_exits=int(t.exit_reason.isin(['预测反向','预测反向确认']).sum()),**statistics(t,audit)))
                if stress=='base':
                    for day in scores.trade_date.unique():
                        g=t[t.trade_date.eq(day)];daily.append(dict(model=mid,policy=name,day=day,**statistics(g,{})))
                    for side,sign in [('long',1),('short',-1)]:
                        g=t[t.direction.eq(sign)];side_rows.append(dict(model=mid,policy=name,side=side,trades=len(g),net_cny=float(g.net_cny.sum())))
                    if name=='fixed60':
                        old=pd.read_csv(V27/'trades'/f'{mid}_direction_{phase}_base.csv')
                        pd.testing.assert_frame_equal(t[old.columns],old,check_dtype=False,atol=1e-7,rtol=1e-12)
    for name,rows in [('strategy_results',records),('daily_results',daily),('side_results',side_rows)]:csv(OUT/f'{name}_{phase}.csv',pd.DataFrame(rows))
    print(pd.DataFrame(records).query("stress=='base'")[['model','policy','trades','model_exits','net_cny','mtm_drawdown']].to_string(index=False),flush=True)
    return pd.DataFrame(records)


def paired_entries():
    books=joblib.load(ROOT/OLD['books_path']);records=[];summaries=[]
    for mid in models():
        scores=pd.read_parquet(V27/'signals'/f'{mid}_direction_final.parquet').set_index('ts_ns')
        obs=forecast(mid,'final')
        for base,new in PAIRS:
            trades=pd.read_csv(OUT/'trades'/f'{mid}_{base}_final_base.csv')
            net=[]
            for r in trades.itertuples(index=False):
                row=scores.loc[r.decision_ns].copy();row['ts_ns']=r.decision_ns
                q=resolve(row,book_arrays(books[r.session_id]),'long' if r.direction==1 else 'short',
                    POLICIES[new],obs[obs.session_id.eq(r.session_id)])
                assert q['filled'] and q['entry_ns']==r.entry_ns
                np.testing.assert_allclose(q['entry_price'],r.entry_price,atol=1e-10,rtol=0)
                net.append(q['net_cny'])
                records.append(dict(model=mid,base=base,new=new,decision_ns=r.decision_ns,entry_ns=r.entry_ns,
                    baseline_exit_ns=r.exit_ns,new_exit_ns=q['exit_ns'],base_net=r.net_cny,new_net=q['net_cny'],
                    improvement=q['net_cny']-r.net_cny,reason=q['reason']))
            full=pd.read_csv(OUT/'trades'/f'{mid}_{new}_final_base.csv')
            old_net=float(trades.net_cny.sum());same_net=float(sum(net));full_net=float(full.net_cny.sum())
            summaries.append(dict(model=mid,base=base,new=new,base_trades=len(trades),base_net=old_net,
                same_entry_net=same_net,exit_effect=same_net-old_net,full_strategy_net=full_net,
                entry_set_effect=full_net-same_net))
    csv(OUT/'paired/individual.csv',pd.DataFrame(records));csv(OUT/'paired/summary.csv',pd.DataFrame(summaries))


def main():
    freeze();early=evaluate(EARLY[-1]);chosen=[]
    for mid,g in early.groupby('model'):
        valid=g[g.trades.ge(3)&g.unresolved_positions.eq(0)].sort_values(['utility','policy'],ascending=[False,True])
        r=valid.iloc[0] if len(valid) else None
        chosen.append(dict(model=mid,policy=r.policy if r is not None else 'cash',
            early_net=float(r.net_cny) if r is not None else None,early_pass=bool(r is not None and r.net_cny>0)))
    selection=dict(candidates=chosen,independent_unseen=False,production_policy='cash')
    p=OUT/'frozen_selection.json'
    if p.exists():assert read(p)==selection
    else:dump(p,selection)
    print('FROZEN_EXIT_SELECTION',selection,flush=True)
    evaluate('final');paired_entries()
    dump(OUT/'complete.json',dict(completed=True,models=models(),policies=list(POLICIES),independent_unseen=False))


if __name__=='__main__':main()
