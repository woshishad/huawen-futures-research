"""Profit capture attribution, prefix-causality checks, and preservation audit."""
from common50 import *

def main():
    done=read(OUT/'completion.json');assert done['passed']
    books=joblib.load(ROOT/OLD['books_path']);selection=read(OUT/'selection_frozen.json');plan=read(OUT/'plan.json')
    grid={p['id']:p for p in policies()};byphase={phase:frame(phase) for phase in [*INTERNAL,'final']}
    witnesses=pd.read_parquet(V49/'78与36个候选的盈利兑现/point_horizon_details.parquet')
    witnesses=witnesses[witnesses.horizon_seconds.eq(120)].set_index('decision_ns')
    attribution=[];prefix_checks=0;close_depth_checks=0;paired_trades=0;timebars=[]
    for path in sorted((OUT/'paired').glob('*.json')):
        summary=read(path);policy=grid[summary['policy']];p=effective(policy)
        ex,cost=old.scenarios(SCENARIOS[summary['scenario']])
        saved=pd.read_parquet(path.with_suffix('.parquet'))
        source=byphase['2026-06-22'].set_index('ts_ns',drop=False)
        for t in saved[saved.filled].itertuples():
            r=source.loc[t.decision_ns];ar=old.book_arrays(books[t.session_id]);qt,bid,ask,bv,av=ar
            e,x=np.searchsorted(qt,[t.entry_ns,t.exit_ns]);sign=1 if t.side=='long' else -1
            # Unseen quotes after exit cannot affect the submitted exit or its fill.
            q=execution.resolve(r,tuple(a[:x+1] for a in ar),t.side,p,None,ex,cost)
            assert q['entry_ns']==t.entry_ns and q['exit_ns']==t.exit_ns and q['net_cny']==t.net_cny
            prefix_checks+=1
            assert (bv[x] if sign==1 else av[x])>=1;close_depth_checks+=1;paired_trades+=1
            if summary['scenario']!='base':continue
            w=witnesses.loc[t.decision_ns]
            event=bool(w.ever_positive);won=t.net_cny>0
            if event and won:reason='observed_opportunity_captured'
            elif event and t.exit_ns<w.first_positive_ns:reason='exited_before_first_profit'
            elif event:reason='observed_profit_not_realized'
            elif won:reason='positive_exit_outside_observation_window'
            else:reason='no_positive_witness_unknown_or_losing'
            attribution.append(dict(id=summary['id'],decision_ns=t.decision_ns,side=t.side,
                observed_positive=event,first_positive_ns=int(w.first_positive_ns),actual_exit_ns=t.exit_ns,
                actual_net=t.net_cny,exit_reason=t.exit_reason,attribution=reason))
            if policy['family']=='first_positive' and policy['stop'] is None and policy['horizon']==120:
                trigger=int(q['trigger_ns']);k=int(np.searchsorted(qt,trigger));opening=ask[e] if sign==1 else bid[e]
                before=sign*((bid[k] if sign==1 else ask[k])-opening)*100-120
                timebars.append(dict(id=summary['id'],decision_ns=t.decision_ns,entry_ns=t.entry_ns,trigger_ns=trigger,
                    exit_ns=t.exit_ns,trigger_net=before,realized_net=t.net_cny,
                    trigger_to_fill_ms=(t.exit_ns-trigger)/1e6,exit_reason=t.exit_reason,
                    first_positive_turns_loss=bool(t.exit_reason=='止盈' and before>0 and t.net_cny<=0)))
    a=pd.DataFrame(attribution);csv(OUT/'opportunity_capture_details.csv',a)
    counts=a.groupby(['id','attribution']).size().reset_index(name='points');csv(OUT/'opportunity_capture_counts.csv',counts)
    timing=pd.DataFrame(timebars);csv(OUT/'first_profit_delay_details.csv',timing)
    # Paired variants must preserve the exact entry set at a given threshold/scenario.
    paired=pd.read_csv(OUT/'paired_78_36_results.csv')
    matched_groups=0
    for (threshold,scenario),g in paired.groupby(['threshold','scenario']):
        base=None
        for r in g.itertuples():
            f=pd.read_parquet(OUT/'paired'/f'{r.id}_{scenario}.parquet')[['decision_ns','entry_ns','filled','side']]
            if base is None:base=f
            else:pd.testing.assert_frame_equal(base,f)
        matched_groups+=1
    # Verify model provenance and frozen entry predictions, with previous audit hashes preserved.
    meta=context()[0]
    for name in ['tree','gru']:
        b=joblib.load(V49/'models'/f'{name}_{ENTRY_POLICY}_final.joblib')
        assert set(meta.trade_date.iloc[b['fit']])==set(TRAIN)
    b=joblib.load(V49/'models'/f'ridge100_{ENTRY_POLICY}_final.joblib')
    assert b['fit_dates']==OOF and b['relative_gradient']<1e-8
    assert read(V49/'audit.json')['passed']
    current=[]
    for phase in [*INTERNAL,'final']:
        f=byphase[phase]
        for threshold in [0,50]:
            s=entry(f,threshold);ix=s[['pred_long','pred_short']].max(axis=1)>0
            for day,g in s[ix].groupby('trade_date'):current.append(dict(phase=phase,threshold=threshold,day=day,points=len(g)))
    csv(OUT/'unchanged_entry_counts.csv',pd.DataFrame(current))
    for p,h in plan['inputs'].items():assert digest(Path(p))==h,p
    results=pd.read_csv(OUT/'final_results.csv');records=[read(p) for p in (OUT/'runs').glob('*.json')]
    assert len(records)==done['account_replays']
    assert all(r['independent_matched'] and r['audit']['unresolved_positions']==0 for r in records)
    audit=dict(passed=True,account_replays=len(records),paired_replays=done['paired_replays'],
        paired_fill_records=paired_trades,independent_account_replays=True,independent_paired_replays=True,
        prefix_causality_checks=prefix_checks,closing_depth_checks=close_depth_checks,
        same_entry_sets_across_exits=matched_groups,total_ledger_points=sum(r['ledger_points'] for r in records),
        train_dates=TRAIN,test_dates=TEST,new_models_fitted=False,all_base_final_models_include_five_days=True,
        ridge_forward_dates=OOF,previous_model_convergence_verified=True,prior_prediction_metrics_source=str(V49/'prediction_metrics.csv'),
        original_control_exact=done['original_control_exact'],historical_files_unchanged=True,
        late_exits=sum(r['late_exits'] for r in records),gapped_trade_records=sum(r['gapped_trades'] for r in records),
        entry_scores_warning='Original-policy expected returns are reused as entry scores, not recalibrated to each new exit.',
        selection_before_final_replay=True,selection_frozen_ns=selection['time_ns'])
    dump(OUT/'audit.json',audit);print(audit,flush=True)

if __name__=='__main__':main()
