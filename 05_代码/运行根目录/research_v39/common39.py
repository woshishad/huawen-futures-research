"""Strictly frozen ten-second forecasts and opportunity recognition."""
from pathlib import Path
import sys,json,time
from dataclasses import asdict
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'research_v38'))
from common38 import (WORKSPACE,np,pd,joblib,read,dump,digest,csv,COST,EX,TICK,TICK_VALUE,
                      OLD,v33,FOLDS,PHASES,NS,day_weights,book_arrays,OUT as V38)
SOURCE=Path(__file__).parent
OUT=WORKSPACE/'04_实验结果/v39_十秒统一标签'
DOC=WORKSPACE/'02_研究文档/v39'
LOG=WORKSPACE/'06_运行日志/v39'
SEED=20260922
WINDOWS=[0,5,10,15,20,30,45,60]
TARGETS=['net10_long_bps','net10_short_bps','range60_bps','rv60_bps','carry10_long_bps','carry10_short_bps']
PROBS=['p10_down','p10_flat','p10_up']
BINARY=['opp10_long','opp10_short','opp10_either']
OPROB=['p_profit10_long','p_profit10_short','p_profit10_either']
TREE=[dict(id='cat438',kind='cat',view='base',depth=4,iterations=900,lr=.02),
 dict(id='cat_expanded',kind='cat',view='full',depth=4,iterations=900,lr=.02),
 dict(id='cat_top96',kind='cat',view='top96',depth=3,iterations=1600,lr=.008),
 dict(id='lgb_shallow',kind='lgb',view='full',depth=3,iterations=1200,lr=.015),
 dict(id='lgb_deep',kind='lgb',view='full',depth=5,iterations=1200,lr=.01)]
NEURAL=[dict(id=f'gru_{s}s',kind='gru',seconds=s,width=32,lr=.0005,epochs=30,patience=5) for s in WINDOWS]
NEURAL += [dict(id='tcn_60s',kind='tcn',seconds=60,width=32,lr=.0005,epochs=30,patience=5),
 dict(id='gru_60s_slow',kind='gru',seconds=60,width=64,lr=.0002,epochs=45,patience=7)]
CONFIGS={c['id']:c for c in TREE+NEURAL}
THRESHOLDS=[.05,.075,.1,.125,.15,.2,.25,.3,.4,.5,.6,.7,.8,.9]

def folders():
 for p in [OUT,DOC,LOG,*[OUT/n for n in ['models','predictions','checkpoints','runs','curves','plots']]]:p.mkdir(parents=True,exist_ok=True)

def freeze():
 folders()
 inputs=[V38/n for n in ['factors.npy','metadata.parquet','full_metadata.parquet','feature_catalog.csv','labels.parquet']]
 inputs += [V38/'label_5to10_study/labels_5to10.parquet',ROOT/OLD['books_path']]
 inputs += [ROOT/'research_v38'/n for n in ['data38.py','neural38.py']]
 inputs += [ROOT/'research_v37/execution37.py']
 names=['common39.py','data39.py','train39.py','neural39.py','metrics39.py','evaluate39.py','execution39.py','strategy39.py']
 plan=dict(version='v39',horizon_seconds=10,costs=asdict(COST),targets=TARGETS,binary=BINARY,configs=CONFIGS,
  windows=WINDOWS,thresholds=THRESHOLDS,folds=FOLDS,seed=SEED,
  inputs='Unchanged515 causal factors and identical180512 decision points; current438/top96 controls; full snapshot sequence windows.',
  labels='Recompute10s midpoint direction and fixed10s delayed bid/ask net; verify exactly against prior14.26559percent study. Separate long/short/either profit classification;10s incremental carry. Retain60s range/RV from v38. No8s forecast targets or8s position timers.',
  quality='Fixed10s study: no quote gaps>2s, endpoint observed within1s stale/2s witness, close latency100ms and<=2s wait; cancellation0. Separate masks. Carry10 no gaps>5s, deadline10.1s observed within2s. Quality never filters live predictions.',
  fitting='First2s causal anchors before labels; historical last20percent calibration/early stop with120s and actual label completion+10s purge. Fit-only scaling/day weights/top96 ranking. No full refit after calibration.',
  calibration='Historical temperature for direction, additive regression bias, binary logistic calibration on raw logit (no balancing,negative slope clamped to constant). Save raw and calibrated predictions.',
  recognition='Fixed paired-valid denominator: either true profit side. Directed hit requires correct profitable side; event detection without side reported separately. Unknown labels excluded and counted. Report precision,recall,F1,F0.5,AP,signal counts and causal13s nonoverlap anchors.',
  selection='June17/18 only. Best directedF1 and bestF0.5 with>=20scored signals each day; highprecision optional precision>=.5 each day with>=20signals. Event F1 separately. Equal blend best tree/neural by side AP. Final every model descriptive; frozen choices never reselected.',
  strategy='Frozen recognition candidates: fixed10 exit or60/120s price/value management;20filled+pending/day;30/120s spacing;10gross lots,hedged.10s carry and minimum age10. Keep real depth and latency; compare net>0 gate. Choose early only; daily10-20 and both positive or cash.',
  independent_unseen=False,
  input_hashes={str(p.resolve().relative_to(WORKSPACE)):digest(p) for p in inputs},
  code={n:digest(SOURCE/n) for n in names})
 plan=json.loads(json.dumps(plan));p=OUT/'plan.json'
 if p.exists():assert read(p)==plan,'Frozen v39 design/input/code changed'
 else:dump(p,plan)
 return plan

def load():
 return pd.read_parquet(OUT/'metadata.parquet'),pd.read_parquet(OUT/'labels.parquet'),pd.read_parquet(OUT/'full_metadata.parquet'),np.load(OUT/'factors.npy',mmap_mode='r')

def split(meta,labels,phase):
 past,future=FOLDS[phase];test=np.flatnonzero(meta.trade_date.isin(future));boundary=int(meta.ts_ns.iloc[test].min())
 cand=meta.loc[meta.trade_date.isin(past),['session_id','ts_ns']].copy();cand['bucket']=cand.ts_ns//(2*NS)
 anchors=cand.drop_duplicates(['session_id','bucket']).index.to_numpy()
 anchors=anchors[labels.last_ns.iloc[anchors].to_numpy()+10*NS<boundary]
 cut=int(.8*len(anchors));fit,cal=anchors[:cut],anchors[cut:];start=int(meta.ts_ns.iloc[cal[0]])
 keep=(meta.ts_ns.iloc[fit].to_numpy()+120*NS<start)&(labels.last_ns.iloc[fit].to_numpy()+10*NS<start)
 fit=fit[keep];assert len(fit)>100 and len(cal)>100
 return fit,cal,test,boundary

def constants(meta,labels,fit):
 w=day_weights(meta.iloc[fit]);y=labels.direction10.iloc[fit].to_numpy(int);p=np.bincount(y[y>=0],weights=w[y>=0],minlength=3);p/=p.sum()
 a=labels[TARGETS].iloc[fit].to_numpy(float)
 mean=np.array([np.average(a[np.isfinite(a[:,j]),j],weights=w[np.isfinite(a[:,j])]) for j in range(len(TARGETS))])
 scale=np.maximum(np.nanstd(a,axis=0),.1)
 binary=np.nanmean(labels[BINARY].iloc[fit].to_numpy(),axis=0)
 return p,mean,scale,binary

def calibrate(raw,labels):
 from sklearn.metrics import log_loss
 from sklearn.linear_model import LogisticRegression
 y=labels.direction10.to_numpy(int);good=y>=0;logits=np.log(np.maximum(raw[:,:3],1e-8));scores=[]
 for temp in [.75,1.,1.25,1.5,2.]:
  z=logits/temp;z-=z.max(1,keepdims=True);p=np.exp(z);p/=p.sum(1,keepdims=True)
  scores.append((log_loss(y[good],p[good],labels=[0,1,2]),temp))
 bias=np.nanmean(labels[TARGETS].to_numpy()-raw[:,3:9],axis=0);coef=[]
 for j,name in enumerate(BINARY):
  y=labels[name].to_numpy();good=np.isfinite(y);p=np.clip(raw[:,9+j],1e-6,1-1e-6);z=np.log(p/(1-p))
  m=LogisticRegression(C=1,max_iter=1000).fit(z[good,None],y[good])
  a=float(m.coef_[0,0]);b=float(m.intercept_[0])
  if a<0:a=0.;rate=float(y[good].mean());b=float(np.log(rate/(1-rate)))
  coef.append([a,b])
 return dict(temperature=min(scores)[1],bias=bias,binary=coef)

def calibrated(raw,c):
 from scipy.special import expit
 raw=np.asarray(raw,float);z=np.log(np.maximum(raw[:,:3],1e-8))/c['temperature'];z-=z.max(1,keepdims=True)
 p=np.exp(z);p/=p.sum(1,keepdims=True);y=raw[:,3:9]+c['bias'];y[:,2:4]=np.maximum(y[:,2:4],0)
 q=np.clip(raw[:,9:],1e-6,1-1e-6);co=np.asarray(c['binary']);q=expit(np.log(q/(1-q))*co[:,0]+co[:,1])
 return np.column_stack([p,y,q])

def save(config,phase,bundle,raw,meta,labels,test,started):
 from metrics39 import metrics
 stem=f"{config['id']}_{phase}";bundle['plan_hash']=digest(OUT/'plan.json');bundle['labels_hash']=digest(OUT/'labels.parquet')
 pred=meta.iloc[test].copy().reset_index(drop=True);pred[PROBS+TARGETS+OPROB]=calibrated(raw,bundle['calibration'])
 pred[['raw_'+n for n in TARGETS+OPROB]]=raw[:,3:]
 mp=OUT/'models'/f'{stem}.joblib';pp=OUT/'predictions'/f'{stem}.parquet';sp=OUT/'checkpoints'/f'{stem}_scores.csv'
 joblib.dump(bundle,mp,compress=1);pred.to_parquet(pp,index=False)
 csv(sp,metrics(pred,labels.iloc[test].reset_index(drop=True),bundle,config['id'],phase))
 cp=dict(model=config['id'],phase=phase,fit_rows=len(bundle['fit']),cal_rows=len(bundle['cal']),test_rows=len(test),
  iterations=bundle.get('iterations'),epochs=bundle.get('epochs'),device=bundle['device'],seconds=time.monotonic()-started,
  files={str(p.relative_to(OUT)):digest(p) for p in [mp,pp,sp]})
 dump(OUT/'checkpoints'/f'{stem}.json',cp);print('DONE',stem,round(cp['seconds'],1),flush=True)

def cached(model,phase):
 p=OUT/'checkpoints'/f'{model}_{phase}.json'
 if not p.exists():return False
 for name,h in read(p)['files'].items():assert digest(OUT/name)==h
 return True
