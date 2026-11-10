"""Sequential frozen window selection, model fitting, and historical-only blends."""
from common43 import *
from data43 import prepare,features
from models43 import fit,ensembles,threadpool_limits
import argparse,gc

def windows():
    prepare();meta,y=load();scores=[]
    for sec in WINDOWS:
        tags=[OUT/'checkpoints'/f'window{sec}_{p}.json' for p in PHASES[:2]]
        x=None if all(p.exists() for p in tags) else features(sec,meta)
        for phase in PHASES[:2]:scores.append(fit('window_probe',phase,x,meta,y,screen=True,tag=f'window{sec}'))
        del x;gc.collect()
    frame=pd.DataFrame(scores);csv(OUT/'window_scores.csv',frame)
    ranking=frame.groupby('model').selection_loss.mean().sort_values();sec=int(ranking.index[0].replace('window',''))
    value=dict(seconds=sec,ranking=ranking.to_dict(),selection_dates=PHASES[:2],feature_count=515 if sec==0 else 2060,encoding='current, inclusive-window mean/std/current-minus-first; all515 factors',input_history_note='existing120/180s factor internals retained')
    p=OUT/'window_selection.json'
    if p.exists():assert read(p)==value
    else:dump(p,value)
    print('WINDOW_SELECTED',sec,flush=True)

def one_phase(phase):
    meta,y=load();sec=read(OUT/'window_selection.json')['seconds'];x=features(sec,meta);scores=[]
    with threadpool_limits(limits=4):
        for kind in FAMILIES:scores.append(fit(kind,phase,x,meta,y))
        scores+=ensembles(phase,meta,y)
    return scores

def final_worker(kind):
    meta,y,x=_FINAL_DATA
    with threadpool_limits(limits=4):return fit(kind,'final',x,meta,y)

def models(stage):
    scores=[]
    if stage=='early':
        from concurrent.futures import ProcessPoolExecutor,as_completed
        with ProcessPoolExecutor(max_workers=2) as pool:
            tasks=[pool.submit(one_phase,p) for p in PHASES[:2]]
            for t in as_completed(tasks):scores+=t.result()
    else:
        assert (OUT/'strategy_selection.json').exists(),'Freeze early strategy before final fitting'
        from concurrent.futures import ProcessPoolExecutor,as_completed
        import multiprocessing
        global _FINAL_DATA
        meta,y=load();x=features(read(OUT/'window_selection.json')['seconds'],meta);_FINAL_DATA=(meta,y,x)
        with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('fork')) as pool:
            tasks=[pool.submit(final_worker,k) for k in FAMILIES]
            for t in as_completed(tasks):scores.append(t.result())
        scores+=ensembles('final',meta,y)
        del _FINAL_DATA
    csv(OUT/f'model_scores_{stage}.csv',pd.DataFrame(scores))
    print('MODELS_COMPLETE',stage,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['windows','early','final']);a=parser.parse_args()
    with threadpool_limits(limits=4):windows() if a.stage=='windows' else models(a.stage)
