from models44 import *

def routes():
    p=OUT/'routing_selection.json'
    if p.exists():return read(p)
    f=pd.read_csv(BASE/'model_scores_early.csv');f=f[f.model.isin(['catboost','xgboost','lightgbm'])]
    rank=f.groupby('model')[['direction_logloss','rv10_bps_rmse']].mean()
    best=read(OUT/'label_selection.json')['selected']
    obj=dict(branch=best['branch'],opportunity=best['family'],direction=rank.direction_logloss.idxmin(),volatility=rank.rv10_bps_rmse.idxmin(),selection_dates=PHASES[:2],weights=[.5,.5])
    dump(p,obj);return obj

def build(phase):
    route=routes();meta,y,z=load();yy=y.copy();yy['last_ns']=np.maximum(y.last_ns,z.last_ns);fit,prob,policy,test=partitions(meta,yy,phase)
    for name in ['M1_equal','M1_routed']:
        cfg=dict(id=name,stage='M1',branch=route['branch'])
        for suffix in ['','_cal']:
            ff=[pd.read_parquet(OUT/'predictions'/f"{route['branch']}_{fam}_515_{phase}{suffix}.parquet") for fam in ['catboost','xgboost']]
            assert np.array_equal(ff[0].label_row,ff[1].label_row)
            f=ff[0].copy();cols=[c for c in f.columns if c in PRED_COLS or c.startswith(('path_','win_','value_','model_ev_'))]
            if name=='M1_equal':f[cols]=(ff[0][cols].to_numpy()+ff[1][cols].to_numpy())/2
            else:
                f=ff[0 if route['opportunity']=='catboost' else 1].copy()
                for task,family in [('direction',route['direction']),('volatility',route['volatility'])]:
                    old=pd.read_parquet(BASE/'predictions'/f'{family}_{phase}{suffix}.parquet').set_index('ts_ns')
                    cols=['p_down','p_flat','p_up'] if task=='direction' else ['rv10_bps'];f[cols]=old.loc[f.ts_ns,cols].to_numpy()
            f.to_parquet(OUT/'predictions'/f'{name}_{phase}{suffix}.parquet',index=False)
            if not suffix:csv(OUT/'checkpoints'/f'{name}_{phase}_scores.csv',scores(f,z,y,fit,cfg,phase))
        dump(OUT/'models'/f'{name}_{phase}.json',dict(config=cfg,route=route,phase=phase))
    print('ENSEMBLES',phase,route,flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('part',choices=['early','final']);a=p.parse_args()
    for phase in PHASES[:2] if a.part=='early' else ['final']:build(phase)
