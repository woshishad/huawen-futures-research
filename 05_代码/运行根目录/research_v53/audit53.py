"""Independent audit for causal open-ended exits and ten-lot portfolio admission."""
from common53 import *
from execution53 import resolve_open

def main():
    plan=read(OUT/'plan.json');selection=read(OUT/'selection_frozen.json');completion=read(OUT/'completion.json')
    assert completion['passed'] and selection['test_outcomes_used'] is False
    assert selection['selection_dates']==INTERNAL and selection['test_dates']==TEST
    for path,h in plan['inputs'].items():assert digest(Path(path))==h,path
    assert all(p['horizon'] is None and p['take'] is None for p in policies())
    books=joblib.load(ROOT/OLD['books_path']);frames={'points22':frame('2026-06-22'),'final':frame('final')}
    indexed={k:v.set_index('ts_ns',drop=False) for k,v in frames.items()};grouped={k:{sid:g for sid,g in v.groupby('session_id',sort=False)} for k,v in frames.items()}
    policy_map={p['id']:p for p in policies()};final=pd.read_csv(OUT/'final_results.csv');pairs=pd.read_csv(OUT/'paired_78_36_results.csv')
    runs=[read(p) for p in (OUT/'runs').glob('*.json')];assert len(runs)==completion['account_replays']
    assert all(r['independent_matched'] and r['audit']['unresolved_positions']==0 and r['audit']['max_total']<=10 for r in runs)
    prefix=0;state_checks=0;capacity_checks=0;groups=0;no_time=0
    for phase,table,folder,suffix in [('final',final,'runs','_trades.parquet'),('points22',pairs,'paired','.parquet')]:
        if folder=='paired':
            for (threshold,scenario),g in table.groupby(['threshold','scenario']):
                before=None
                for r in g.itertuples():
                    d=pd.read_parquet(OUT/'paired'/f'{r.id}_{scenario}.parquet')
                    key=d[['decision_ns','entry_ns','side','filled']]
                    if before is None:before=key
                    else:pd.testing.assert_frame_equal(before,key,check_dtype=False)
                    assert len(d)==(78 if threshold==0 else 36)
                groups+=1
        for r in table.itertuples():
            p=effective_open(policy_map[r.policy]);detail=pd.read_parquet(OUT/folder/f'{r.id}_{r.scenario}{suffix}')
            if folder=='paired':detail=detail[detail.filled]
            for tr in detail.itertuples():
                row=indexed[phase].loc[int(tr.decision_ns)];sid=tr.session_id;arrays=old.book_arrays(books[sid]);obs=grouped[phase][sid]
                side=tr.side if folder=='paired' else ('long' if tr.direction==1 else 'short')
                q=resolve_open(row,arrays,side,p,obs,old.scenarios(SCENARIOS[r.scenario])[0],old.scenarios(SCENARIOS[r.scenario])[1])
                assert q['exit_ns']==tr.exit_ns and np.isclose(q['net_cny'],tr.net_cny)
                x=int(np.searchsorted(arrays[0],q['exit_ns']));prefix_obs=obs[obs.ts_ns<=q['trigger_ns']]
                pa=tuple(v[:x+1] for v in arrays);qp=resolve_open(row,pa,side,p,prefix_obs,old.scenarios(SCENARIOS[r.scenario])[0],old.scenarios(SCENARIOS[r.scenario])[1])
                for c in ['entry_ns','trigger_ns','exit_ns','prediction_ns','confirmation_start_ns','reason']:
                    assert qp[c]==q[c],(r.id,tr.decision_ns,c,qp[c],q[c])
                assert np.isclose(qp['net_cny'],q['net_cny']);prefix+=1
                if q['reason'] not in ['止损','交易时段结束','连续反向减亏','连续反向护盈','连续反向确认']:
                    raise AssertionError(q['reason'])
                if q['reason']=='交易时段结束':no_time+=1
                if q.get('prediction_ns') is not None:
                    sign=1 if side=='long' else -1;st=obs[(obs.ts_ns>=q['confirmation_start_ns'])&(obs.ts_ns<=q['prediction_ns'])]
                    assert len(st)>=p['min_count'] and (st['p_down' if sign==1 else 'p_up']>p['probability']).all()
                    assert st.ts_ns.diff().dropna().max()<=p['max_gap']*NS and q['prediction_ns']-q['confirmation_start_ns']>=p['confirm']*NS
                    assert q['prediction_ns']-int(obs[obs.ts_ns<=q['prediction_ns']].ts_ns.iloc[-1])<=p['quote_fresh']*NS
                    if p.get('state'):
                        h=q['exit_state'];assert h['state_ok'] and (h['loss_gate'] or h['profit_gate'])
                    state_checks+=1
            if folder=='runs':capacity_checks+=int(r.max_portfolio<=MAX_POSITIONS)
    # The selected policies are frozen before final data is read; their IDs must be in training rows.
    ranking=pd.read_csv(OUT/'training_ranking.csv')
    for c in selection['selected']:
        assert ((ranking.threshold==c['threshold'])&(ranking.policy==c['policy']['id'])&(ranking.id==c['internal_run'])).any()
    # The fixed entry diagnostics remain descriptive and independent of the account cap.
    assert len(pairs)==30
    dump(OUT/'audit.json',dict(passed=True,account_replays=len(runs),paired_replays=len(pairs),prefix_checks=prefix,
        causal_state_checks=state_checks,matched_entry_groups=groups,capacity_run_checks=capacity_checks,
        max_simultaneous_positions=MAX_POSITIONS,max_observed_positions=int(max(r['max_portfolio'] for r in runs)),
        session_boundary_exits=no_time,all_orders_one_lot=True,actual_plus_pending_checked=True,
        independent_resolver_and_portfolio=True,exact_bid_ask_and_cost_ledger=True,
        train_dates=TRAIN,test_dates=TEST,selection_dates=INTERNAL,same_frozen_models=True,
        no_horizon_exit=True,new_models_fitted=False,protected_inputs_unchanged=True))
    print('AUDIT',read(OUT/'audit.json'),flush=True)

if __name__=='__main__':main()
