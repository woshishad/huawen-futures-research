"""Restore the historical causal opposite-direction exit and compare fairly."""
from common50 import *
from run50 import replay,paired
REV=OUT/'加入预测反向提前平仓'
for p in [REV,REV/'runs',REV/'paired',REV/'plots']:p.mkdir(parents=True,exist_ok=True)

def variant(policy,mode):
    return dict(policy,id=policy['id']+'__'+mode,base_id=policy['id'],reverse=mode!='off',
                confirm=2. if mode=='confirm2' else 0.,mode=mode)

def freeze_reverse():
    sources=[OUT/'plan.json',OUT/'training_exit_ranking.csv',OUT/'selection_frozen.json',OUT/'final_results.csv',OUT/'audit.json',
             ROOT/'research_v28/execution28.py',ROOT/'research_v35/common35.py']
    p=dict(scope='User corrected omission of historical price stop + opposite-prediction early exit. Extend v50, retain original no-reverse outputs.',
        dates=dict(train=TRAIN,test=TEST,selection=INTERNAL),base_policies=73,modes=['off','instant','confirm2'],thresholds=[0,50],
        historical='Restore v35 rule: after entry opposite direction probability>.5 triggers exit immediately, or after2s uninterrupted confirmation (prediction gaps>1s reset). Price TP/SL and timeout stay active.',
        observations='Every available causal current-direction forecast, including timestamps with no entry signal. Model remains the frozen five-day current direction for23/24.',
        selection='Reuse146 off-mode internal runs; add292 reversal internal runs. Same fixed ranking on18/22 only, choose per threshold/family across modes, freeze before reverse test runs.',
        mandatory_controls='For each entry threshold evaluate original TP600 SL1000 H120 and first-positive SL1000 H120, each off/instant/confirm2. Prespecified paired comparisons, not test selection.',
        implementation='Reuse audited v29 execution and independent event replay; no new prediction models or endpoint labels. Same quotes,cost,entry,single lot,cooldown,daily risk.',
        caveat='Historical test outcomes, including no-reverse v50 results, already known; new selections remain training-only. Not untouched test data.',
        time_ns=time.time_ns(),inputs={str(p):digest(p) for p in sources},source_model_manifest=digest(V49/'models_frozen.json'))
    path=REV/'plan.json'
    if path.exists():
        oldplan=read(path);p['time_ns']=oldplan['time_ns'];assert oldplan==p
    else:dump(path,p)
    return p

def main():
    plan=freeze_reverse();books=joblib.load(ROOT/OLD['books_path']);base=policies()
    internal=pd.concat([frame(day) for day in INTERNAL],ignore_index=True)
    scores={v:entry(internal,v) for v in [0,50]};new=[]
    for threshold in [0,50]:
        for i,p in enumerate(base):
            for mode in ['instant','confirm2']:
                v=variant(p,mode);tag=f'sweep_net{threshold}_{v["id"]}'
                r=replay(scores[threshold],v,books,tag,INTERNAL,observations=internal,destination=REV)
                r.update(threshold=threshold,mode=mode,base_id=p['id'],run_root=str(REV));new.append(r)
            if i%12==0:print('REVERSE_SWEEP',threshold,i+1,len(base),flush=True)
    oldrows=pd.read_csv(OUT/'training_exit_ranking.csv').copy();oldrows['mode']='off';oldrows['base_id']=oldrows.policy
    oldrows['policy']=oldrows.policy+'__off';oldrows['run_root']=str(OUT)
    allrows=pd.concat([oldrows,pd.DataFrame(new)],ignore_index=True)
    ranked=allrows.sort_values(['active_both','score','trades','id'],ascending=[False,False,True,True]);csv(REV/'training_ranking.csv',ranked)
    byid={p['id']:p for p in base};chosen=[]
    for _,r in ranked.groupby(['threshold','family'],sort=False).head(1).iterrows():
        chosen.append(dict(threshold=int(r.threshold),policy=variant(byid[r.base_id],r['mode']),internal_run=r.id,internal_root=r.run_root))
    diagnostic=chosen[0]
    stress=[]
    for c in chosen:
        for scenario in ['slip1','latency500']:
            tag=f'chosen_net{c["threshold"]}_{c["policy"]["id"]}'
            r=replay(scores[c['threshold']],c['policy'],books,tag,INTERNAL,scenario,observations=internal,destination=REV)
            r.update(threshold=c['threshold'],mode=c['policy']['mode']);stress.append(r)
    csv(REV/'internal_chosen_stress.csv',pd.DataFrame(stress))
    official='cash'
    for c in chosen:
        r=ranked[ranked.id.eq(c['internal_run'])].iloc[0]
        st=[q for q in stress if q['threshold']==c['threshold'] and q['policy']==c['policy']['id']]
        if r.min_day_trades>=3 and r.min_day_net>0 and all(q['net_cny']>0 for q in st):official=c['policy']['id'];break
    required=[]
    benchmark=[base[0],next(p for p in base if p['family']=='first_positive' and p['stop']==1000 and p['horizon']==120)]
    for threshold in [0,50]:
        for p in benchmark:
            for mode in ['off','instant','confirm2']:required.append(dict(threshold=threshold,policy=variant(p,mode)))
    unique={(c['threshold'],c['policy']['id']):c for c in [*chosen,*required]}
    selection=dict(chosen=chosen,diagnostic=diagnostic,official=official,required=required,all_tests=list(unique.values()),
                   selection_dates=INTERNAL,test_dates=TEST,time_ns=time.time_ns(),test_outcomes_used=False)
    dump(REV/'selection_frozen.json',selection);print('REVERSE_FROZEN',diagnostic,'official',official,flush=True)
    final=frame('final');day22=frame('2026-06-22');results=[];pairs=[]
    for c in unique.values():
        threshold=c['threshold'];p=c['policy'];sf=entry(final,threshold);si=entry(day22,threshold)
        for scenario in SCENARIOS:
            r=replay(sf,p,books,f'final_net{threshold}_{p["id"]}',TEST,scenario,observations=final,destination=REV)
            r.update(threshold=threshold,mode=p['mode'],base_id=p['base_id']);results.append(r)
            if scenario=='base':print('REVERSE_FINAL',threshold,p['family'],p['mode'],r['entries_by_day'],r['net_cny'],flush=True)
            r=paired(si,p,books,f'points22_net{threshold}_{p["id"]}',scenario,observations=day22,destination=REV)
            r.update(threshold=threshold,mode=p['mode'],base_id=p['base_id']);pairs.append(r)
    csv(REV/'final_results.csv',pd.DataFrame(results));csv(REV/'paired_78_36_results.csv',pd.DataFrame(pairs))
    for path,h in plan['inputs'].items():assert digest(Path(path))==h,path
    # Original no-reversal control must still exactly reproduce the existing model.
    r=next(r for r in results if r['threshold']==50 and r['family']=='original' and r['mode']=='off' and r['scenario']=='base')
    exact_trades(pd.read_parquet(REV/'runs'/f'{r["id"]}_base_trades.parquet'),pd.read_parquet(V49/'runs/final_selected_matched_base_trades.parquet'))
    dump(REV/'completion.json',dict(passed=True,new_training_replays=len(new),reused_no_reverse_training=len(oldrows),
        internal_stress_replays=len(stress),final_replays=len(results),paired_replays=len(pairs),
        official=official,original_control_exact=True,protected_files_unchanged=True))
    print('REVERSE_DONE',REV,flush=True)

if __name__=='__main__':main()
