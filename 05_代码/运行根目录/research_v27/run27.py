"""Fine CPU grid with validation-only tree-count selection."""
from common27 import *
from catboost import CatBoostClassifier
from concurrent.futures import ProcessPoolExecutor,as_completed
from threadpoolctl import threadpool_limits
import multiprocessing
import time
import resource


def train(config,phase,counts):
    threadpool_limits(6)
    start=time.monotonic()
    stem=f'{config}_{phase}'
    ck=OUT/'checkpoints'/f'{stem}.json'
    if ck.exists():
        r=read(ck)
        assert r['plan_hash']==digest(OUT/'plan.json') and r['counts']==counts
        for name,h in r['files'].items():assert digest(OUT/name)==h,name
        return r
    b,lab,ready=load_context()
    rows,test,boundary=split_rows(b,lab,ready,phase)
    x,xt=feature_matrix(b,lab,rows),feature_matrix(b,lab,test)
    w=day_weights(b.data.iloc[rows]);y=lab.direction.iloc[rows].to_numpy(int)
    prior=np.bincount(y,weights=w,minlength=3)/w.sum()
    params={**PARAMS,**CONFIGS[config],'iterations':max(counts),'thread_count':6,'loss_function':'MultiClass'}
    model=CatBoostClassifier(**params)
    kwargs={}
    if phase in EARLY:
        valid=eligible(b.data.iloc[test]).to_numpy()&lab.resolved.iloc[test].to_numpy(bool)
        kwargs=dict(eval_set=(xt[valid],lab.direction.iloc[test].to_numpy(int)[valid]),use_best_model=False,metric_period=100)
    model.fit(x,y,sample_weight=w,**kwargs)
    assert model.tree_count_==max(counts)
    bundle=dict(model=model,config=config,params=params,phase=phase,counts=counts,training_rows=rows,
        features=FEATURES+['past_range8','past_rv8'],class_prior=prior,last_decision_ns=int(b.times[rows].max()),
        last_label_ns=int(lab.last_label_ns.iloc[rows].max()),next_ns=boundary)
    path=OUT/'models'/f'{stem}.joblib';joblib.dump(bundle,path)
    curve=OUT/'curves'/f'{stem}.json';dump(curve,model.get_evals_result())
    files=[path,curve];records=[]
    for n in counts:
        scores=b.data.iloc[test][META].copy().reset_index(drop=True)
        scores[PROB]=model.predict_proba(xt,ntree_end=n,thread_count=6)
        scores[['past_range8','past_rv8']]=lab.iloc[test][['past_range8','past_rv8']].to_numpy()
        if phase in EARLY:
            records.append(dict(config=config,rounds=n,phase=phase,**metrics(scores,lab,prior)))
        else:
            p=OUT/'predictions'/f'{model_id(config,n)}_{phase}.parquet'
            scores.to_parquet(p,index=False);files.append(p)
    p=OUT/'curves'/f'{stem}.csv';csv(p,pd.DataFrame(records));files.append(p)
    r=dict(config=config,phase=phase,counts=counts,train_rows=len(rows),test_rows=len(test),
        seconds=time.monotonic()-start,peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
        last_label_ns=bundle['last_label_ns'],next_ns=boundary,plan_hash=digest(OUT/'plan.json'),
        files={str(p.relative_to(OUT)):digest(p) for p in files})
    dump(ck,r)
    print('DONE',config,phase,counts,f"{r['seconds']:.1f}s",flush=True)
    return r


def fit_tasks(tasks):
    with ProcessPoolExecutor(max_workers=3,max_tasks_per_child=1,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures=[pool.submit(train,*args) for args in tasks]
        for f in as_completed(futures):f.result()


def save_early_predictions(selected):
    b,lab,ready=load_context()
    for phase in EARLY:
        _,test,_=split_rows(b,lab,ready,phase)
        x=feature_matrix(b,lab,test)
        for role,r in selected.items():
            p=OUT/'predictions'/f"{r['id']}_{phase}.parquet"
            if p.exists():continue
            bundle=joblib.load(OUT/'models'/f"{r['config']}_{phase}.joblib")
            scores=b.data.iloc[test][META].copy().reset_index(drop=True)
            scores[PROB]=bundle['model'].predict_proba(x,ntree_end=r['rounds'],thread_count=6)
            scores[['past_range8','past_rv8']]=lab.iloc[test][['past_range8','past_rv8']].to_numpy()
            scores.to_parquet(p,index=False)


def main():
    start=time.monotonic();freeze()
    fit_tasks([(c,p,ROUNDS) for p in EARLY for c in CONFIGS])
    scores=pd.concat([pd.read_csv(OUT/'curves'/f'{c}_{p}.csv') for p in EARLY for c in CONFIGS],ignore_index=True)
    csv(OUT/'early_scores.csv',scores)
    table=rank_early(scores);csv(OUT/'parameter_ranking.csv',table.sort_values('mean_accuracy',ascending=False))
    roles=winners(table)
    selection=dict(roles=roles,controls=list(CONTROLS),selection_dates=EARLY,
        early_scores_hash=digest(OUT/'early_scores.csv'),plan_hash=digest(OUT/'plan.json'),independent_unseen=False)
    p=OUT/'model_selection.json'
    if p.exists():assert read(p)==selection
    else:dump(p,selection)
    print('FROZEN_SELECTION',selection,flush=True)
    save_early_predictions(roles)
    from evaluate27 import evaluate
    evaluate(EARLY[-1],selection)
    pending={}
    for r in roles.values():pending.setdefault(r['config'],set()).add(r['rounds'])
    fit_tasks([(c,'final',sorted(ns)) for c,ns in pending.items()])
    evaluate('final',selection)
    records=[read(p) for p in sorted((OUT/'checkpoints').glob('*.json'))]
    csv(OUT/'resources.csv',pd.DataFrame([{k:v for k,v in r.items() if k!='files'} for r in records]))
    dump(OUT/'complete.json',dict(completed=True,training_paths=len(records),candidate_configurations=len(table),
        validation_records=len(scores),wall_seconds=time.monotonic()-start,independent_unseen=False))


if __name__=='__main__':main()
