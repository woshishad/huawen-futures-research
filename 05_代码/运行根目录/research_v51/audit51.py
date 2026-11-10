"""Saved-result checks, prefix invariance and exact-entry attribution."""
from common51 import *
from execution51 import resolve

def main():
    completion=read(OUT/'completion.json');assert completion['passed']
    selection=read(OUT/'selection_frozen.json');plan=read(OUT/'plan.json')
    assert selection['selection_dates']==INTERNAL and selection['test_outcomes_used'] is False
    assert selection['plan_hash']==digest(OUT/'plan.json')
    for path,h in plan['inputs'].items():assert digest(Path(path))==h,path
    books=joblib.load(ROOT/OLD['books_path']);frames={'points22':frame('2026-06-22'),'final':frame('final')}
    indexed={phase:f.set_index('ts_ns',drop=False) for phase,f in frames.items()}
    grouped={phase:{sid:g for sid,g in f.groupby('session_id',sort=False)} for phase,f in frames.items()}
    policies={p['id']:p for p in grid()};pairs=pd.read_csv(OUT/'paired_78_36_results.csv');final=pd.read_csv(OUT/'final_results.csv')
    runs=[read(p) for p in (OUT/'runs').glob('*.json')]
    assert len(runs)==completion['account_replays']
    assert all(r['independent_matched'] and r['audit']['unresolved_positions']==0 for r in runs)
    prefix_checks=0;state_checks=0;candidate_groups=0;control_checks=0
    for (threshold,scenario),group in pairs.groupby(['threshold','scenario']):
        previous=None
        for r in group.itertuples():
            t=pd.read_parquet(OUT/'paired'/f'{r.id}_{scenario}.parquet')
            key=t[['decision_ns','entry_ns','side','filled']]
            if previous is None:previous=key
            else:pd.testing.assert_frame_equal(previous,key)
            assert len(t)==(78 if threshold==0 else 36)
        candidate_groups+=1
    # Price-only results match historical execution under every scenario, not merely total net.
    previous_final=pd.read_csv(REV50/'final_results.csv')
    for r in final[final.family.eq('off')].itertuples():
        oldrun=previous_final[(previous_final.threshold==r.threshold)&previous_final.family.eq('original')&previous_final['mode'].eq('off')&previous_final.scenario.eq(r.scenario)].iloc[0]
        a=pd.read_parquet(OUT/'runs'/f'{r.id}_{r.scenario}_trades.parquet')
        b=pd.read_parquet(REV50/'runs'/f'{oldrun.id}_{r.scenario}_trades.parquet')
        exact_trades(a,b);control_checks+=1
    # Every base paired path and every actual final path is invariant to truncating unseen data.
    for phase,table,folder in [('points22',pairs[pairs.scenario.eq('base')],'paired'),('final',final,'runs')]:
        for r in table.itertuples():
            p=effective(policies[r.policy]);ex,cost=old.scenarios(SCENARIOS[r.scenario])
            suffix='' if folder=='paired' else '_trades'
            detail=pd.read_parquet(OUT/folder/f'{r.id}_{r.scenario}{suffix}.parquet')
            if folder=='paired':detail=detail[detail.filled]
            for t in detail.itertuples():
                row=indexed[phase].loc[int(t.decision_ns)];arrays=old.book_arrays(books[t.session_id])
                obs=grouped[phase][t.session_id];side=t.side if folder=='paired' else 'long' if t.direction==1 else 'short'
                q=resolve(row,arrays,side,p,obs,ex,cost);assert q['exit_ns']==t.exit_ns and q['net_cny']==t.net_cny
                x=np.searchsorted(arrays[0],q['exit_ns'])
                prefix=resolve(row,tuple(v[:x+1] for v in arrays),side,p,obs[obs.ts_ns<=q['trigger_ns']],ex,cost)
                for c in ['trigger_ns','exit_ns','prediction_ns','confirmation_start_ns','net_cny','reason']:
                    assert q[c]==prefix[c],(r.id,c)
                prefix_checks+=1
                if q['prediction_ns'] is None:continue
                h=q['exit_state'];sign=1 if side=='long' else -1
                streak=obs[(obs.ts_ns>=q['confirmation_start_ns'])&(obs.ts_ns<=q['prediction_ns'])]
                assert len(streak)==h['count']>=p['min_count']>=2
                assert (streak['p_down' if sign==1 else 'p_up']>p['probability']).all()
                assert streak.ts_ns.diff().dropna().max()<=p['max_gap']*NS
                assert q['prediction_ns']-q['confirmation_start_ns']>=p['confirm']*NS
                e=np.searchsorted(arrays[0],q['entry_ns']);k=np.searchsorted(arrays[0],q['prediction_ns'],side='right')-1
                assert q['prediction_ns']-int(arrays[0][k])<=p['quote_fresh']*NS
                mark=arrays[1] if sign==1 else arrays[2];opening=arrays[2][e] if sign==1 else arrays[1][e]
                path=sign*(mark[e:k+1]-opening)*100-cost.fee-cost.slippage
                np.testing.assert_allclose([h['initial_net'],h['current_net'],h['past_peak']],[path[0],path[-1],max(path)],rtol=0,atol=1e-8)
                if p['state']:
                    assert ((path[-1]<=-p['loss_cny'] and path[0]-path[-1]>=p['deterioration_cny']) or
                            (max(path)>=p['profit_arm_cny'] and max(path)-path[-1]>=p['giveback_cny']))
                    if p['require_book']:assert h['book_votes']>=p['book_votes']
                state_checks+=1
    # Counterfactual attribution is descriptive, after all selections were frozen.
    attribution=[];summaries=[]
    historical_pairs=pd.read_csv(REV50/'paired_78_36_results.csv')
    for threshold in [0,50]:
        current=pairs[(pairs.threshold==threshold)&pairs.scenario.eq('base')]
        off=current[current.role.eq('price_only')].iloc[0]
        original=pd.read_parquet(OUT/'paired'/f'{off.id}_base.parquet')
        allvariants=[(r.role,pd.read_parquet(OUT/'paired'/f'{r.id}_base.parquet')) for r in current.itertuples()]
        for mode in ['instant','confirm2']:
            r=historical_pairs[(historical_pairs.threshold==threshold)&historical_pairs.family.eq('original')&historical_pairs['mode'].eq(mode)&historical_pairs.scenario.eq('base')].iloc[0]
            allvariants.append(('historical_'+mode,pd.read_parquet(REV50/'paired'/f'{r.id}_base.parquet')))
        for role,detail in allvariants:
            pd.testing.assert_frame_equal(detail[['decision_ns','entry_ns','side','filled']],original[['decision_ns','entry_ns','side','filled']],check_dtype=False)
            a=original[original.filled].set_index('decision_ns');b=detail[detail.filled].set_index('decision_ns')
            np.testing.assert_array_equal(a.index.to_numpy(np.int64),b.index.to_numpy(np.int64))
            an=a.net_cny.to_numpy(float);bn=b.net_cny.to_numpy(float)
            comparisons=pd.DataFrame(dict(decision_ns=a.index,threshold=threshold,role=role,
                original_net=an,new_net=bn,delta=bn-an,
                original_exit_ns=a.exit_ns.to_numpy(),new_exit_ns=b.exit_ns.to_numpy(),reason=b.exit_reason.to_numpy(),
                lost_original_winner=(an>0)&(bn<=0),
                reduced_original_loss=(an<0)&(bn>an)))
            attribution.append(comparisons)
            summaries.append(dict(threshold=threshold,role=role,**stats(detail[detail.filled]),
                reverse_exits=int(detail.exit_reason.str.contains('反向').sum()),
                lost_original_winners=int(comparisons.lost_original_winner.sum()),
                reduced_original_losses=int(comparisons.reduced_original_loss.sum()),
                net_change=float(comparisons.delta.sum()),
                single_blips_ignored=int(detail.single_blips_ignored.sum()) if 'single_blips_ignored' in detail else None,
                confirmed_state_held=int(detail.confirmed_state_held.sum()) if 'confirmed_state_held' in detail else None))
    pd.concat(attribution,ignore_index=True).to_parquet(OUT/'entry_attribution.parquet',index=False)
    csv(OUT/'entry_attribution_summary.csv',pd.DataFrame(summaries))
    # An outer join must retain nanoseconds exactly on unmatched/new account trades.
    changes=[]
    for threshold in [0,50]:
        relevant=final[(final.threshold==threshold)&final.scenario.eq('base')]
        byrole={r.role:pd.read_parquet(OUT/'runs'/f'{r.id}_base_trades.parquet') for r in relevant.itertuples()}
        for f in byrole.values():
            for col in f.columns:
                if col.endswith('_ns'):f[col]=pd.array(f[col],dtype='Int64')
        merged=byrole['price_only'].merge(byrole['state_selected'],on='decision_ns',how='outer',suffixes=('_old','_new'),indicator=True)
        keep=merged._merge.ne('both')|merged.net_cny_old.ne(merged.net_cny_new)|merged.exit_ns_old.ne(merged.exit_ns_new)
        m=merged[keep].copy();m['threshold']=threshold;m['delta_net']=m.net_cny_new.fillna(0)-m.net_cny_old.fillna(0)
        assert np.isclose(m.delta_net.sum(),byrole['state_selected'].net_cny.sum()-byrole['price_only'].net_cny.sum())
        changes.append(m)
    changed=pd.concat(changes,ignore_index=True);changed.to_parquet(OUT/'account_changed_trades.parquet',index=False)
    assert all(str(changed[c].dtype)=='Int64' for c in changed.columns if '_ns' in c)
    audit=dict(passed=True,account_replays=len(runs),paired_replays=len(pairs),
        behavior_tests=read(OUT/'behavior_tests.json')['count'],independent_event_and_account_replay=True,
        prefix_checks=prefix_checks,causal_confirmation_state_checks=state_checks,
        original_price_control_exact=control_checks,matched_entry_groups=candidate_groups,
        ledger_points=sum(r['ledger_points'] for r in runs),historical_inputs_unchanged=True,
        exact_nanosecond_outer_join=True,all_orders_one_lot=True,actual_plus_pending_limit=1,
        train_dates=TRAIN,test_dates=TEST,selection_dates=INTERNAL,same_frozen_models=True,
        new_models_fitted=False,model_metrics='Unchanged v49 metrics copied into report; training convergence provenance in v49/audit.json')
    dump(OUT/'audit.json',audit);print('AUDIT',audit,flush=True)

if __name__=='__main__':main()
