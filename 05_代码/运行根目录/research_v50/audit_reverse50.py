"""Audit dynamic reversal exits and attribute saved losses / premature exits."""
from common50 import *
from reverse50 import REV

def main():
    completion=read(REV/'completion.json');assert completion['passed']
    books=joblib.load(ROOT/OLD['books_path']);selection=read(REV/'selection_frozen.json')
    configs={c['policy']['id']:c['policy'] for c in selection['all_tests']}
    final=frame('final');day22=frame('2026-06-22');byphase={'final':final,'points22':day22}
    bysid={phase:{sid:g for sid,g in f.groupby('session_id',sort=False)} for phase,f in byphase.items()}
    indexed={phase:f.set_index('ts_ns',drop=False) for phase,f in byphase.items()}
    comparisons=[];prefix_checks=0;opposite_checks=0
    pairs=pd.read_csv(REV/'paired_78_36_results.csv');result=pd.read_csv(REV/'final_results.csv')
    for r in pairs[pairs.scenario.eq('base')].itertuples():
        policy=configs[r.policy];p=effective(policy)
        if not policy['reverse']:continue
        details=pd.read_parquet(REV/'paired'/f'{r.id}_base.parquet')
        for t in details[details.filled].itertuples():
            row=indexed['points22'].loc[t.decision_ns];ar=old.book_arrays(books[t.session_id]);obs=bysid['points22'][t.session_id]
            q=execution.resolve(row,ar,t.side,p,obs)
            original=execution.resolve(row,ar,t.side,dict(p,reverse=False,confirm=0.),None)
            assert q['entry_ns']==original['entry_ns']==t.entry_ns
            x=int(np.searchsorted(ar[0],q['exit_ns']))
            prefix_obs=obs[obs.ts_ns<=q['exit_ns']]
            earlier=execution.resolve(row,tuple(a[:x+1] for a in ar),t.side,p,prefix_obs)
            assert earlier['exit_ns']==q['exit_ns'] and earlier['net_cny']==q['net_cny'];prefix_checks+=1
            if q['prediction_ns'] is not None:
                assert q['entry_ns']<q['prediction_ns']==q['trigger_ns']<q['exit_ns']
                assert q['exit_opposite_probability']>.5
                signal=obs.set_index('ts_ns').loc[q['prediction_ns']]
                probability=float(signal.p_down if t.side=='long' else signal.p_up)
                assert probability==q['exit_opposite_probability'];opposite_checks+=1
                assert q['prediction_ns']-q['confirmation_start_ns']>=int(policy['confirm']*NS)
            comparisons.append(dict(id=r.id,threshold=r.threshold,policy=r.policy,mode=r.mode,base_id=r.base_id,
                decision_ns=t.decision_ns,side=t.side,entry_ns=t.entry_ns,
                reverse_exit_ns=q['exit_ns'],price_only_exit_ns=original['exit_ns'],
                reverse_reason=q['reason'],price_only_reason=original['reason'],
                reverse_net=q['net_cny'],price_only_net=original['net_cny'],delta_net=q['net_cny']-original['net_cny'],
                reverse_worst_net=q['path_min'],price_only_worst_net=original['path_min'],
                reduced_excursion=q['path_min']-original['path_min'],
                reverse_triggered=q['prediction_ns'] is not None,
                reduced_final_loss=bool(original['net_cny']<0 and q['net_cny']>original['net_cny']),
                lost_eventual_winner=bool(original['net_cny']>0 and q['net_cny']<=0),
                loss_to_win=bool(original['net_cny']<0 and q['net_cny']>0)))
    detail=pd.DataFrame(comparisons);detail.to_parquet(REV/'reverse_attribution_details.parquet',index=False)
    attribution=detail.groupby(['id','threshold','base_id','mode']).agg(points=('decision_ns','size'),reverse_exits=('reverse_triggered','sum'),
        improved_points=('delta_net',lambda a:int((a>0).sum())),worsened_points=('delta_net',lambda a:int((a<0).sum())),
        sum_net_change=('delta_net','sum'),mean_net_change=('delta_net','mean'),reduced_losses=('reduced_final_loss','sum'),
        lost_eventual_winners=('lost_eventual_winner','sum'),loss_to_win=('loss_to_win','sum'),
        improved_drawdown_points=('reduced_excursion',lambda a:int((a>0).sum()))).reset_index()
    csv(REV/'reverse_attribution_summary.csv',attribution)
    # Every final reversed exit must reference a forecast already available at submission.
    exitreasons=[]
    for r in result.itertuples():
        t=pd.read_parquet(REV/'runs'/f'{r.id}_{r.scenario}_trades.parquet')
        for reason,n in t.exit_reason.value_counts().items():exitreasons.append(dict(id=r.id,threshold=r.threshold,mode=r.mode,scenario=r.scenario,reason=reason,trades=n))
        for row in t[t.prediction_ns.notna()].itertuples():
            f=indexed['final'].loc[int(row.prediction_ns)];probability=float(f.p_down if row.direction==1 else f.p_up)
            assert probability>.5 and probability==row.exit_opposite_probability
            assert row.entry_ns<int(row.prediction_ns)==row.trigger_ns<row.exit_ns;opposite_checks+=1
    csv(REV/'final_exit_reasons.csv',pd.DataFrame(exitreasons))
    # Exact input candidate/entry sets remain equal across all compared exit modes.
    groups=0
    for key,g in pairs.groupby(['threshold','scenario']):
        before=None
        for r in g.itertuples():
            a=pd.read_parquet(REV/'paired'/f'{r.id}_{r.scenario}.parquet')[['decision_ns','entry_ns','side','filled']]
            if before is None:before=a
            else:pd.testing.assert_frame_equal(before,a)
        groups+=1
    plan=read(REV/'plan.json')
    for path,h in plan['inputs'].items():assert digest(Path(path))==h,path
    runs=[read(p) for p in (REV/'runs').glob('*.json')]
    assert all(r['independent_matched'] and r['audit']['unresolved_positions']==0 for r in runs)
    assert len(runs)==completion['new_training_replays']+completion['internal_stress_replays']+completion['final_replays']
    audit=dict(passed=True,restored_rule='v35 opposite_probability>.5, immediate or2s confirmation; fixed stops and profit exits retained',
        account_replays=len(runs),reused_price_only_training=completion['reused_no_reverse_training'],paired_replays=len(pairs),
        all_replays_independently_verified=True,matched_entry_groups=groups,prefix_checks=prefix_checks,
        causal_opposite_probability_checks=opposite_checks,total_ledger_points=sum(r['ledger_points'] for r in runs),
        protected_files_unchanged=True,original_no_reverse_control_exact=True,new_models_fitted=False,
        base_model_train_dates=TRAIN,test_dates=TEST,selection_dates=INTERNAL,
        notes='Fixed entry attribution is hypothetical and overlapping, not a portfolio return; old inputs and off-mode results preserved.')
    dump(REV/'audit.json',audit);print(audit,flush=True)

if __name__=='__main__':main()
