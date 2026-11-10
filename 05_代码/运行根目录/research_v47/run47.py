"""Run internal rule-policy selection, then frozen two-day validation replays."""
from common47 import *
from execution47 import prepare_sessions, simulate

def replay(frame, books, cfg, phase, scenario):
    name=f"{cfg['id']}_{phase}_{scenario}"
    cp=OUT/'runs'/f'{name}.json'
    if cp.exists(): return read(cp)['result']
    trades,stats,days,curve,orders=simulate(prepare_sessions(frame,books),cfg,
        slip=1. if scenario=='slip1' else .5,
        latency=.5 if scenario=='latency500' else .1,trace=True)
    if stats['unresolved']:
        raise RuntimeError(f'unresolved positions in {name}: {stats["unresolved"]}')
    days['net_per_lot']=days.net_cny/days.trades.replace(0,np.nan)
    for f in [trades,days,curve,orders]:
        f['phase']=phase; f['scenario']=scenario; f['run']=name
    paths=[]
    for suffix,f in [('trades',trades),('daily',days),('curve',curve),('orders',orders)]:
        p=OUT/'runs'/f'{name}_{suffix}.parquet'; f.to_parquet(p,index=False); paths.append(p)
    result=dict(**cfg,phase=phase,scenario=scenario,**stats,
        entries_by_day='/'.join(days.entries.astype(str)),
        min_day_net=float(days.net_cny.min()) if len(days) else 0.,
        sum_day_drawdown=float(days.mtm_drawdown.sum()) if len(days) else 0.,
        days_positive=int(days.net_cny.gt(0).sum()),
        fixed_extra100_net=float(stats['net_cny']-100*len(trades)))
    dump(cp,dict(result=result,files={str(p.relative_to(OUT)):digest(p) for p in paths}))
    return result

def candidates():
    out=[recipe('M1_baseline', 'none', .45, .275, 'matched60')]
    for name,mode in [('H1_direction_p05','none'),('H2_rule_hard','hard'),('H3_rule_vote3','vote3')]:
        for ex in ['matched60','historical60']:
            out.append(recipe(name+'_'+ex,mode,.50,.275,ex))
    # Cost-threshold sensitivity is frozen before validation and is useful for
    # diagnosing whether the historical rule gain only came from loose entry.
    out.extend([recipe('H3_vote3_cost225','vote3',.50,.225,'historical60'),
                recipe('H3_vote3_cost250','vote3',.50,.250,'historical60')])
    return out

def rank(df):
    d=df.copy(); d['active']=d.trades.gt(0)&d.unresolved.eq(0); d['all_positive']=d.min_day_net.gt(0)
    d['score']=d.net_cny-.25*d.sum_day_drawdown
    return d.sort_values(['all_positive','active','score','id'],ascending=[False,False,False,True])

def accuracy(frame):
    p=frame[['p_down','p_flat','p_up']].to_numpy(float); truth=None
    # The labels are kept in v44 and are merged by label_row for exact alignment.
    z=pd.read_parquet(WORKSPACE/'04_实验结果/v43_传统机器学习十秒三任务/labels.parquet'); y=z.direction.iloc[frame.label_row.to_numpy(int)].to_numpy()
    good=np.isfinite(y); pred=p.argmax(1)
    majority=pd.Series(y[good]).value_counts(normalize=True).max()
    rows=[]
    for mode in ['all','hard','vote3']:
        if mode=='all':m=np.ones(len(frame),bool)
        elif mode=='hard':m=frame.rule_hard.to_numpy(bool)
        else:m=frame.rule_vote3.to_numpy(bool)
        m &= good
        rows.append(dict(mode=mode,points=int(m.sum()),direction_accuracy=float((pred[m]==y[m]).mean()) if m.any() else None,
                         majority_baseline=float(majority),rule_coverage=float(m.sum()/good.sum()) if good.sum() else 0.))
    return pd.DataFrame(rows)

def main():
    freeze(); internal,final=load_frames(); books=joblib.load(ROOT/OLD['books_path'])
    for phase,frame in [('internal',internal),('validation',final)]:
        frame.to_parquet(OUT/f'{phase}_predictions_with_rules.parquet',index=False)
    csv(OUT/'validation_rule_accuracy.csv',accuracy(final))
    cfgs=candidates(); rows=[]
    for cfg in cfgs:
        for scenario in SCENARIOS:
            rows.append(replay(internal,books,cfg,'internal',scenario))
    internal_df=pd.DataFrame(rows); csv(OUT/'internal_selection.csv',internal_df)
    base=internal_df[internal_df.scenario.eq('base')].copy(); ranked=rank(base); csv(OUT/'internal_ranking.csv',ranked)
    # Historical admission is deliberately strict; no candidate is promoted
    # unless each of the three internal dates is positive and both stress runs
    # are positive.  A failed admission remains a diagnostic, never cash->profit.
    selected=ranked.iloc[0].to_dict() if len(ranked) else None
    admission=[]
    for cfg in cfgs:
        b=base[base.id.eq(cfg['id'])].iloc[0]
        stress=internal_df[(internal_df.id.eq(cfg['id'])) & internal_df.scenario.ne('base')]
        admission.append(dict(id=cfg['id'],internal_entries=b['entries_by_day'],internal_net=float(b.net_cny),
            internal_min_day=float(b.min_day_net),internal_days_positive=int(b.days_positive),
            stress_net_min=float(stress.net_cny.min()) if len(stress) else None,
            admitted=bool(b.days_positive==3 and b.unresolved==0 and len(stress)==2 and (stress.net_cny>0).all())))
    csv(OUT/'internal_admission.csv',pd.DataFrame(admission))
    official=next((x['id'] for x in admission if x['admitted']), 'cash')
    selection=dict(candidates=[c for c in cfgs],diagnostic=selected['id'] if selected else 'none',official=official,
                   internal_dates=OOF_DATES,validation_dates=TEST_DATES,final_results_used=False,
                   rule_features=RULE_FEATURES,source_hashes={str(p.relative_to(WORKSPACE)):digest(p) for p in [OUT/'plan.json',V44_FEATURES]})
    dump(OUT/'before_validation_freeze.json',selection)
    final_rows=[]
    for cfg in cfgs:
        for scenario in SCENARIOS:
            final_rows.append(replay(final,books,cfg,'validation',scenario))
    result=pd.DataFrame(final_rows); csv(OUT/'validation_results.csv',result)
    result[result.scenario.eq('base')].to_csv(OUT/'validation_base_summary.csv',index=False,encoding='utf-8-sig')
    dump(OUT/'completion.json',dict(version='v47',new_models=0,reused_model='v45 M1_routed',candidates=len(cfgs),internal_replays=len(internal_df),validation_replays=len(result),official=official))
    print('V47_DONE',official,flush=True)

if __name__=='__main__': main()
