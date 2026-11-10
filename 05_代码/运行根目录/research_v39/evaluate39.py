"""Freeze recognition thresholds on early dates; distinguish timing from side hits."""
from common39 import *
from metrics39 import recognition,metrics
import argparse

def prediction(model,phase):return pd.read_parquet(OUT/'predictions'/f'{model}_{phase}.parquet')

def blend_selection():
 scores=pd.concat([pd.read_csv(OUT/'checkpoints'/f'{m}_{p}_scores.csv') for m in CONFIGS for p in PHASES[:2]])
 s=scores[scores.day.eq('all')&scores.target.isin(BINARY[:2])].groupby('model').average_precision.mean()
 value=dict(tree=s.loc[[c['id'] for c in TREE]].idxmax(),neural=s.loc[[c['id'] for c in NEURAL]].idxmax(),criterion='Mean side AP June17/18')
 path=OUT/'blend_selection.json'
 if path.exists():assert read(path)==value
 else:dump(path,value)
 return value

def ensemble(phase,blend,meta,labels):
 a=prediction(blend['tree'],phase);b=prediction(blend['neural'],phase);np.testing.assert_array_equal(a.ts_ns,b.ts_ns)
 cols=PROBS+TARGETS+OPROB+['raw_'+c for c in TARGETS+OPROB];a[cols]=(a[cols].to_numpy()+b[cols].to_numpy())/2
 a.to_parquet(OUT/'predictions'/f'blend_{phase}.parquet',index=False)
 bundle=joblib.load(OUT/'models'/f"{blend['tree']}_{phase}.joblib")
 truth=labels[meta.trade_date.isin(FOLDS[phase][1])].reset_index(drop=True)
 csv(OUT/'checkpoints'/f'blend_{phase}_scores.csv',metrics(a,truth,bundle,'blend',phase))

def select_early(scores):
 s=scores[scores.domain.eq('all_points')&scores.day.eq('all')]
 a=s.groupby(['model','mode','threshold']).agg(precision=('precision','mean'),recall=('recall','mean'),f1=('f1','mean'),f05=('f05','mean'),
    min_signals=('scored_signals','min'),min_precision=('precision','min'),scored_signals=('scored_signals','sum'),hits=('true_positive','sum')).reset_index()
 rows={}
 for role,mode,metric in [('directed_f1','directed','f1'),('directed_f05','directed','f05'),('event_f1','event','f1'),('direction_f1','direction','f1')]:
  eligible=a[a['mode'].eq(mode)&a.min_signals.ge(20)].sort_values([metric,'precision','recall','model','threshold'],ascending=[False,False,False,True,False])
  rows[role]=eligible.iloc[0].to_dict() if len(eligible) else None
 h=a[a['mode'].eq('directed')&a.min_signals.ge(20)&a.min_precision.ge(.5)].sort_values(['recall','precision','model'],ascending=[False,False,True])
 rows['precision50']=h.iloc[0].to_dict() if len(h) else None
 value=dict(roles=rows,criterion='Early-only equal-fold metrics; fixed paired denominator; min20signals each fold.',early_hash=digest(OUT/'recognition_early.csv'))
 path=OUT/'selection.json'
 if path.exists():assert read(path)==value
 else:dump(path,value)
 csv(OUT/'early_ranking.csv',a.sort_values(['mode','f1'],ascending=[True,False]))
 return value

def main(phase):
 freeze();meta,labels,_,_=load();blend=blend_selection() if phase=='early' else read(OUT/'blend_selection.json');rows=[]
 for ph in (PHASES[:2] if phase=='early' else ['final']):
  ensemble(ph,blend,meta,labels);truth=labels[meta.trade_date.isin(FOLDS[ph][1])].reset_index(drop=True)
  for m in [*CONFIGS,'blend']:
   rows.append(recognition(prediction(m,ph),truth,m,ph));print('SCORED',m,ph,flush=True)
 scores=pd.concat(rows,ignore_index=True);csv(OUT/f'recognition_{phase}.csv',scores)
 if phase=='early':print('SELECTION',select_early(scores),flush=True)
 else:
  pieces=[]
  for role,r in read(OUT/'selection.json')['roles'].items():
   if r is None:continue
   g=scores[scores.model.eq(r['model'])&scores['mode'].eq(r['mode'])&np.isclose(scores.threshold,r['threshold'])].copy();g.insert(0,'role',role);pieces.append(g)
  chosen=pd.concat(pieces,ignore_index=True);csv(OUT/'selected_final.csv',chosen)
  print(chosen[chosen.day.eq('all')&chosen.domain.eq('all_points')].to_string(index=False),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['early','final']);main(p.parse_args().phase)
