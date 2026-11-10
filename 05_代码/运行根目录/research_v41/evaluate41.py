"""Evaluate every model; choose gate thresholds and blend on early dates only."""
from common41 import *
from metrics41 import recognition, metrics
import argparse


def prediction(model,phase):
    return pd.read_parquet(OUT/'predictions'/f'{model}_{phase}.parquet')


def blend_selection():
    scores=pd.concat([pd.read_csv(OUT/'checkpoints'/f'{m}_{p}_scores.csv') for m in CONFIGS for p in PHASES[:2]])
    s=scores[scores.day.eq('all')&scores.target.isin(BINARY[:2])]
    ap=s.groupby(['model','phase']).average_precision.mean().groupby('model').mean()
    result=dict(tree=ap.loc[[c['id'] for c in TREE]].idxmax(),neural=ap.loc[[c['id'] for c in NEURAL]].idxmax())
    dump(OUT/'blend_selection.json',result)
    return result


def ensemble(phase,blend,meta,labels):
    a=prediction(blend['tree'],phase);b=prediction(blend['neural'],phase)
    np.testing.assert_array_equal(a.ts_ns,b.ts_ns)
    cols=PROBS+TARGETS+OPROB+['raw_'+c for c in TARGETS+OPROB]
    a[cols]=(a[cols].to_numpy()+b[cols].to_numpy())/2
    a.to_parquet(OUT/'predictions'/f'blend_{phase}.parquet',index=False)
    bundle=joblib.load(OUT/'models'/f"{blend['tree']}_{phase}.joblib")
    y=labels.loc[meta.trade_date.isin(FOLDS[phase][1])].reset_index(drop=True)
    csv(OUT/'checkpoints'/f'blend_{phase}_scores.csv',metrics(a,y,bundle,'blend',phase))


def select(scores):
    s=scores[scores.domain.eq('all_points')&scores.day.eq('all')]
    g=s.groupby(['model','mode','threshold']).agg(precision=('precision','mean'),min_precision=('precision','min'),
        recall=('recall','mean'),f05=('f05','mean'),signals=('scored_signals','sum'),min_signals=('scored_signals','min')).reset_index()
    gates=[]
    for model in [*CONFIGS,'blend']:
        for mode in ['net','directed','direction']:
            candidates=g[g.model.eq(model)&g['mode'].eq(mode)]
            eligible=candidates[candidates.min_signals.ge(10)&candidates.min_precision.ge(.6)]
            eligible=eligible.sort_values(['min_precision','f05','threshold'],ascending=[False,False,False])
            threshold=0. if mode=='net' else float(eligible.threshold.iloc[0]) if len(eligible) else .5
            gates.append(dict(model=model,mode=mode,threshold=threshold,qualified_recognition=bool(len(eligible))))
    value=dict(gates=gates,rule='min10 known signals and >=60pct directed precision on each early day; else predeclared .5 diagnostic gate, never loosen 2x-cost magnitude gate',
               early_hash=digest(OUT/'recognition_early.csv'))
    dump(OUT/'selection.json',value);csv(OUT/'early_model_ranking.csv',g)
    return value


def main(phase):
    freeze();meta,labels,_,_=load()
    blend=blend_selection() if phase=='early' else read(OUT/'blend_selection.json')
    records=[]
    for ph in (PHASES[:2] if phase=='early' else ['final']):
        ensemble(ph,blend,meta,labels)
        truth=labels.loc[meta.trade_date.isin(FOLDS[ph][1])].reset_index(drop=True)
        for model in [*CONFIGS,'blend']:
            records.append(recognition(prediction(model,ph),truth,model,ph))
            print('SCORED',model,ph,flush=True)
    scores=pd.concat(records,ignore_index=True);csv(OUT/f'recognition_{phase}.csv',scores)
    if phase=='early':select(scores)
    else:
        rows=[]
        for gate in read(OUT/'selection.json')['gates']:
            x=scores[scores.model.eq(gate['model'])&scores['mode'].eq(gate['mode'])&np.isclose(scores.threshold,gate['threshold'])].copy()
            x['qualified_recognition']=gate['qualified_recognition'];rows.append(x)
        csv(OUT/'selected_final.csv',pd.concat(rows,ignore_index=True))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['early','final']);main(p.parse_args().phase)
