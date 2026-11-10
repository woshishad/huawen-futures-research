from models44 import *
import argparse

def core():return [config(stage,fam) for stage in ['L1','L2'] for fam in ['catboost','xgboost']]

def choose():
    rows=[]
    for cfg in core():
        f=pd.concat([pd.read_csv(OUT/'checkpoints'/f"{cfg['id']}_{p}_scores.csv") for p in PHASES[:2]])
        f=f[f.horizon.eq(10)&f.multiple.eq(1.5)];rows.append(dict(**cfg,normalized_logloss=float((f.logloss/f.baseline_logloss).mean())))
    rank=pd.DataFrame(rows).sort_values(['normalized_logloss','id']);csv(OUT/'label_model_early_ranking.csv',rank)
    best=rank.iloc[0].to_dict();obj=dict(selected={k:best[k] for k in core()[0]},selection_dates=PHASES[:2],ranking_hash=digest(OUT/'label_model_early_ranking.csv'))
    p=OUT/'label_selection.json'
    if p.exists():assert read(p)==obj
    else:dump(p,obj)
    return obj['selected']

def reduced():
    best=read(OUT/'label_selection.json')['selected'];out=[]
    for count,cross,fam in [(32,False,best['family']),(64,False,best['family']),(64,True,best['family']),(64,False,'sparse')]:
        c=config('F1',fam,best['branch'],count,cross);c['base_family']=best['family'];out.append(c)
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['early','features','final']);args=ap.parse_args();freeze()
    meta,y,z=load();x=matrix()
    configs=core() if args.stage=='early' else reduced() if args.stage=='features' else core()+reduced()
    phases=['final'] if args.stage=='final' else PHASES[:2]
    for cfg in configs:
        for phase in phases:fit(cfg,phase,x,meta,y,z)
    if args.stage=='early':choose()
