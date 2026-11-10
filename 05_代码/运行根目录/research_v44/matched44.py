"""F1 controls keep reference numerical thresholds and EV map unchanged."""
from backtest44 import *

def run(part):
    p=OUT/'factor_control_freeze.json';ref=read(OUT/'label_selection.json')['selected'];stage=ref['stage'];sel=read(OUT/f'{stage}_strategy_selection.json')
    chosen=next(r for r in sel['per_model'] if r['model']==ref['id'] and r['mode']=='diagnostic')
    if not p.exists():dump(p,dict(time_ns=time.time_ns(),reference=ref,budget=chosen['budget'],selection_dates=PHASES[:2],method='same numerical entry threshold,reference empirical EV map,spacing,risk,exit and direction/RV baseline; only opportunity predictions differ',final_results_used=False))
    frozen=read(p);assert frozen['reference']==ref and frozen['budget']==chosen['budget']
    meta,y,z=load();books=joblib.load(ROOT/OLD['books_path']);rows=[]
    for phase in PHASES[:2] if part=='early' else ['final']:
        rf,rc=frames(ref,phase,meta,y,z);maps,thresholds=calibrate(ref,phase,rc,meta,z);threshold=thresholds[str(chosen['budget'])]
        for cfg in specifications('F1'):
            f,_=frames(cfg,phase,meta,y,z);sessions=prepare_sessions(apply_ev(f,maps),books);r=recipe(cfg,chosen['budget'],threshold,False)
            r.update(id=cfg['id']+'_matched_reference',mode='matched_control')
            for stress in ['base','slip1','latency500']:rows.append(replay(r,phase,sessions,stress))
    csv(OUT/f'F1_fixed_control_{part}.csv',pd.DataFrame(rows))
    if part=='final':
        count=read(OUT/'training_backtest_complete.json');count['runs']=len(list((OUT/'runs').glob('*.json')));dump(OUT/'training_backtest_complete.json',count)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('part',choices=['early','final']);run(p.parse_args().part)
