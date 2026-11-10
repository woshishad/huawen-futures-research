"""Full refit across five dates; historical forward calibration and frozen replay."""
from common45 import *
import models44 as m44, models43 as m43, backtest44 as b44
from sklearn.base import clone
from scipy.special import softmax,expit,logit
from sklearn.metrics import log_loss

def configs():
    c=[m44.config(s,f) for s in ['L1','L2'] for f in ['catboost','xgboost']]
    for n,cross,f in [(32,False,'xgboost'),(64,False,'xgboost'),(64,True,'xgboost'),(64,False,'sparse')]:
        d=m44.config('F1',f,'L1',n,cross);d['base_family']='xgboost';c.append(d)
    return c

def oof(model,baseline=False):
    source=V43 if baseline else V44;parts=[]
    for phase,dates in [('2026-06-17',['2026-06-17']),('2026-06-18',['2026-06-18']),('final',['2026-06-22'])]:
        f=pd.read_parquet(source/'predictions'/f'{model}_{phase}.parquet');parts.append(f[f.trade_date.isin(dates)])
    f=pd.concat(parts,ignore_index=True);assert set(f.trade_date)==set(OOF_DATES)
    if 'label_row' not in f:
        meta,_,_=load();lookup=pd.Series(meta.index,index=meta.ts_ns);f['label_row']=lookup.loc[f.ts_ns].to_numpy()
    return f

def samples(frame):
    f=frame.copy();f['bucket']=f.ts_ns//(2*NS);return f.drop_duplicates(['session_id','bucket']).drop(columns='bucket').reset_index(drop=True)

def corefit(family,x,meta,y,z):
    tag='base_'+family;cp=OUT/'checkpoints'/f'{tag}.json'
    if cp.exists():return
    started=time.monotonic();fit,test=indices(meta,y,z);fit=fit[y.valid.iloc[fit].to_numpy()];xt=np.asarray(x[fit],np.float32)
    clf,reg=m43.estimators(family);clfs=[];regs=[];target=y.iloc[fit];values=target[REG_TARGETS].to_numpy();mean=values.mean(0);scale=np.maximum(values.std(0),.05)
    for name in ['direction','opportunity_short','opportunity_long']:
        model=clone(clf);model.fit(xt,target[name].to_numpy(int));clfs.append(model)
    for j,name in enumerate(REG_TARGETS):
        model=clone(reg);model.fit(xt,(values[:,j]-mean[j])/scale[j]);regs.append(model)
    prior={'direction':(np.bincount(target.direction.to_numpy(int),minlength=3)+1)/(len(target)+3)}
    prior.update({k:float(target[k].mean()) for k in ['opportunity_short','opportunity_long',*REG_TARGETS]})
    bundle=dict(family=family,classifiers=clfs,regressors=regs,scaler=None,pca=None,ymean=mean,yscale=scale,fit=fit,test=test,baseline=prior)
    # Calibrate RAW prior models on historical OOF points, never in-sample refit predictions.
    cs=[];ys=[]
    historical=samples(oof(family,True))
    for phase,day in [('2026-06-17','2026-06-17'),('2026-06-18','2026-06-18'),('final','2026-06-22')]:
        old=joblib.load(V43/'models'/f'{family}_{phase}.joblib');rows=historical.loc[historical.trade_date.eq(day),'label_row'].to_numpy(int)
        cs.append(m43.raw_predict(old,x[rows]));ys.append(y.iloc[rows])
    bundle['calibration']=m43.calibrator(np.vstack(cs),pd.concat(ys,ignore_index=True));bundle['oof_rows']=historical.label_row.to_numpy()
    raw=m43.raw_predict(bundle,x[test]);pred=m43.apply_cal(raw,bundle['calibration']);f=meta.iloc[test].copy();f['label_row']=test;f[PRED_COLS]=pred
    mp=OUT/'models'/f'{tag}.joblib';pp=OUT/'predictions'/f'{tag}_final.parquet';joblib.dump(bundle,mp,compress=1);f.to_parquet(pp,index=False)
    dump(cp,dict(family=family,fit_dates=sorted(meta.trade_date.iloc[fit].unique()),fit_rows=len(fit),seconds=time.monotonic()-started,files={str(p.relative_to(OUT)):digest(p) for p in [mp,pp]}));print('FIT_BASE',family,round(time.monotonic()-started,1),flush=True)

def opportunity_fit(cfg,x,meta,y,z):
    tag=cfg['id'];cp=OUT/'checkpoints'/f'{tag}.json'
    if cp.exists():return
    start=time.monotonic();fit,test=indices(meta,y,z);cols,selected,importance=m44.select_columns(x,fit,z,cfg['branch'],cfg['count']);a=m44.factor_view(x,fit,cols,cfg['interactions']);scaler=None
    if cfg['family']=='sparse':scaler=m44.StandardScaler().fit(a);a=np.clip(scaler.transform(a),-8,8)
    xx=[];yy=[];vv=[]
    for side,sign in [('short',-1),('long',1)]:
        for h in HORIZONS:
            k=f'{side}_{h}';target=z[('path_' if cfg['branch']=='L1' else 'win_')+k].iloc[fit].to_numpy();good=np.isfinite(target)
            xx.append(m44.augmented(a[good],h,sign));yy.append(target[good].astype(int));vv.append(np.clip(z['net_'+k].iloc[fit].to_numpy()[good]/meta.known_cost_cny.iloc[fit].to_numpy()[good],-5,5))
    xx=np.vstack(xx);target=np.concatenate(yy);clf=m44.estimator(cfg['family']);clf.fit(xx,target);reg=None
    if cfg['branch']=='L2':reg=m44.estimator(cfg['family'],True);reg.fit(xx,np.concatenate(vv))
    b=dict(config=cfg,clf=clf,reg=reg,scaler=scaler,columns=cols,selected=selected,fit=fit,test=test,base_family=cfg.get('base_family',cfg['family']),temperature=1.,bias=0.)
    if cfg['family']=='sparse':assert clf.converged_;b['convergence']=clf.history_
    # Recompute historical raw heads: forJune22 use prior4-dayfit,never23/24.
    hist=samples(oof(tag));allraw={};allrows=[]
    for phase,day in [('2026-06-17','2026-06-17'),('2026-06-18','2026-06-18'),('final','2026-06-22')]:
        old=joblib.load(V44/'models'/f'{tag}_{phase}.joblib');rows=hist.loc[hist.trade_date.eq(day),'label_row'].to_numpy(int);raw=m44.raw_heads(old,x,rows);allrows.extend(rows.tolist())
        for k,v in raw.items():allraw.setdefault(k,[]).append(v)
    raw={k:np.concatenate(v) for k,v in allraw.items()};allrows=np.array(allrows,int);temps=[]
    for temp in [.75,1.,1.5,2.]:
        losses=[]
        for side in ['short','long']:
            for h in HORIZONS:
                k=f'{side}_{h}';truth=z[('path_' if cfg['branch']=='L1' else 'win_')+k].iloc[allrows].to_numpy();good=np.isfinite(truth);p=softmax(np.log(np.maximum(raw['class_'+k][good],1e-8))/temp,axis=1);losses.append(log_loss(truth[good].astype(int),p,labels=list(range(p.shape[1]))))
        temps.append((float(np.mean(losses)),temp))
    b['temperature']=min(temps)[1];b['oof_rows']=allrows
    if cfg['branch']=='L2':
        residual=[]
        for side in ['short','long']:
            for h in HORIZONS:
                k=f'{side}_{h}';v=z['net_'+k].iloc[allrows].to_numpy()/meta.known_cost_cny.iloc[allrows].to_numpy();v[z['status_'+k].iloc[allrows].to_numpy()!=1]=np.nan;residual.extend((np.clip(v,-5,5)-raw['value_'+k]).tolist())
        b['bias']=float(np.nanmean(residual))
    heads=m44.calibrated_heads(m44.raw_heads(b,x,test),b);f=pd.read_parquet(OUT/'predictions'/f"base_{b['base_family']}_final.parquet")
    np.testing.assert_array_equal(f.label_row,test)
    for k,v in heads.items():f[k]=v
    for side in ['short','long']:
        names=[f'path_{side}_{h}_1.5' if cfg['branch']=='L1' else f'win_{side}_{h}' for h in HORIZONS];f['p_cost_'+side]=f[names].mean(axis=1)
        if cfg['branch']=='L2':f['model_ev_'+side]=f[[f'value_{side}_{h}' for h in HORIZONS]].mean(axis=1)*f.known_cost_cny
    mp=OUT/'models'/f'{tag}.joblib';pp=OUT/'predictions'/f'{tag}_final.parquet';joblib.dump(b,mp,compress=1);f.to_parquet(pp,index=False)
    catalog=pd.read_csv(V38/'feature_catalog.csv').iloc[selected].copy();csv(OUT/'explanations'/f'{tag}_factors.csv',catalog)
    dump(cp,dict(config=cfg,fit_dates=sorted(meta.trade_date.iloc[fit].unique()),fit_rows=len(fit),seconds=time.monotonic()-start,convergence=b.get('convergence',[]),files={str(p.relative_to(OUT)):digest(p) for p in [mp,pp]}));print('FIT_OPPORTUNITY',tag,round(time.monotonic()-start,1),flush=True)

def ensembles():
    a=pd.read_parquet(OUT/'predictions'/'L1_catboost_515_final.parquet');b=pd.read_parquet(OUT/'predictions'/'L1_xgboost_515_final.parquet');np.testing.assert_array_equal(a.label_row,b.label_row)
    cols=[k for k in a if k in PRED_COLS or k.startswith('path_')];f=a.copy();f[cols]=(a[cols].to_numpy()+b[cols].to_numpy())/2;f.to_parquet(OUT/'predictions'/'M1_equal_final.parquet',index=False)
    f=b.copy();cols=['p_down','p_flat','p_up'];f[cols]=pd.read_parquet(OUT/'predictions'/'base_catboost_final.parquet')[cols];f['rv10_bps']=pd.read_parquet(OUT/'predictions'/'base_lightgbm_final.parquet').rv10_bps;f.to_parquet(OUT/'predictions'/'M1_routed_final.parquet',index=False)

def candidates():
    return [dict(id='S1_'+f,stage='S1',branch='S1',family=f) for f in ['catboost','xgboost','lightgbm']]+configs()+[dict(id='M1_'+n,stage='M1',branch='L1') for n in ['equal','routed']]

def historical(cfg):return oof(cfg['family'],True) if cfg['stage']=='S1' else oof(cfg['id'])

def calibrate(cfg,frame,meta,z):
    # Full historical inference timestamps for frequency,2s anchors for EV bins.
    maps=b44.ev_calibration(samples(frame),z);f=b44.apply_ev(frame,maps);grid=np.round(np.arange(.15,.951,.025),3)
    rates=[b44.event_count(f,q)/len(OOF_DATES) for q in grid]
    thresholds={str(t):float(grid[min(range(len(grid)),key=lambda j:(abs(rates[j]-t),-grid[j]))]) for t in [8,12,15]}
    serial={s:dict(m,cuts=np.nan_to_num(m['cuts'],neginf=-1.,posinf=2.)) for s,m in maps.items()}
    record=dict(maps=serial,thresholds=thresholds,cal_dates=OOF_DATES,cal_rows=samples(frame).label_row.to_numpy(),rates=rates,grid=grid)
    return maps,thresholds,record

def internal_select():
    cp=OUT/'selection.json'
    if cp.exists():return
    meta,y,z=load();books=joblib.load(ROOT/OLD['books_path']);results=[]
    b44.OUT=OUT
    for cfg in candidates():
        f=historical(cfg);maps,thresholds,record=calibrate(cfg,f,meta,z);dump(OUT/'checkpoints'/f"{cfg['id']}_policy.json",record);sessions=b44.prepare_sessions(b44.apply_ev(f,maps),books)
        for target in [8,12,15]:
            for guard in [True,False]:results.append(b44.replay(b44.recipe(cfg,target,thresholds[str(target)],guard),'internal_train',sessions))
    df=pd.DataFrame(results);df['qualified']=df['mode'].eq('economic')&df.in_8_12_days.eq(3)&df.min_day_net.gt(0)&df.unresolved.eq(0);df['active']=df.trades.gt(0)&df.unresolved.eq(0);df['score']=df.net_cny-.25*df.max_drawdown
    df=df.sort_values(['qualified','active','score','id'],ascending=[False,False,False,True]);csv(OUT/'internal_ranking.csv',df);selected=df.groupby(['model','mode'],sort=False).head(1)
    stress=[]
    for row in selected.to_dict('records'):
        cfg=next(c for c in candidates() if c['id']==row['model']);f=historical(cfg);rec=read(OUT/'checkpoints'/f"{cfg['id']}_policy.json");sessions=b44.prepare_sessions(b44.apply_ev(f,rec['maps']),books)
        for condition in ['slip1','latency500']:stress.append(b44.replay(b44.recipe(cfg,int(row['budget']),row['cost_p'],row['mode']=='economic'),'internal_train',sessions,condition))
    stress=pd.DataFrame(stress);csv(OUT/'internal_stress.csv',stress);qualified=df[df.qualified]
    official='cash'
    for row in qualified.to_dict('records'):
        s=stress[stress.id.eq(row['id'])]
        if len(s)==2 and (s.net_cny>0).all():official=row['id'];break
    dump(cp,dict(per_model=selected[['model','mode','budget','cost_p']].to_dict('records'),diagnostic=df.iloc[0].id,official=official,selection_dates=OOF_DATES))
    files=[cp,OUT/'internal_ranking.csv',OUT/'internal_stress.csv',*list((OUT/'checkpoints').glob('*_policy.json'))]
    dump(OUT/'before_validation_freeze.json',dict(time_ns=time.time_ns(),files={str(p.relative_to(OUT)):digest(p) for p in files}))

def final_replays():
    b44.OUT=OUT;books=joblib.load(ROOT/OLD['books_path']);results=[]
    for row in read(OUT/'selection.json')['per_model']:
        cfg=next(c for c in candidates() if c['id']==row['model']);filename='base_'+cfg['family'] if cfg['stage']=='S1' else cfg['id'];f=pd.read_parquet(OUT/'predictions'/f'{filename}_final.parquet')
        record=read(OUT/'checkpoints'/f"{cfg['id']}_policy.json");f=b44.apply_ev(f,record['maps']);f.to_parquet(OUT/'predictions'/f"{cfg['id']}_final_strategy.parquet",index=False);sessions=b44.prepare_sessions(f,books)
        for stress in ['base','slip1','latency500']:results.append(b44.replay(b44.recipe(cfg,row['budget'],row['cost_p'],row['mode']=='economic'),'final',sessions,stress))
    csv(OUT/'final_strategies.csv',pd.DataFrame(results))

def main():
    freeze();internal_select();meta,y,z=load();x=np.load(V44/'features_5s.npy',mmap_mode='r')
    for family in ['catboost','xgboost','lightgbm']:corefit(family,x,meta,y,z)
    for cfg in configs():opportunity_fit(cfg,x,meta,y,z)
    ensembles();final_replays();dump(OUT/'training_complete.json',dict(models=len(list((OUT/'models').glob('*.joblib'))),replays=len(list((OUT/'runs').glob('*.json')))))

if __name__=='__main__':main()
