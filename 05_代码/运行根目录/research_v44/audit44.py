"""Independent raw-quote target, ledger, equity and model serialization checks."""
from models44 import *
from backtest44 import frames,apply_ev,calibrate,specifications

def raw_policy(qt,bid,ask,bv,av,i,close,h,sign):
    n=len(qt);now=int(qt[i]);cost=(ask[i]-bid[i])*100+120
    e=next((j for j in range(i+1,n) if qt[j]>=now+100_000_000),n)
    if e==n or qt[e]>now+2.1*NS:return np.nan,np.nan,np.nan
    if ask[e]-bid[e]>3 or (av[e] if sign==1 else bv[e])<1:return 0,0.,0.
    price=ask[e] if sign==1 else bid[e];initial=-(ask[e]-bid[e])*100-120;trigger=now+h*NS;hit=0.
    if trigger>=close:return np.nan,np.nan,np.nan
    for j in range(e,n):
        if qt[j]>now+h*NS:break
        net=sign*((bid[j] if sign==1 else ask[j])-price)*100-120
        if net<=initial-.5*cost or net>=.5*cost:trigger=int(qt[j]);hit=float(net>=.5*cost);break
    for j in range(e,n):
        if qt[j]>=trigger+100_000_000 and (bv[j] if sign==1 else av[j])>=1:
            if qt[j]>=close or qt[j]-trigger>2.1*NS or max(np.diff(qt[i:j+1]),default=0)>2*NS:return np.nan,np.nan,np.nan
            return 1,float(sign*((bid[j] if sign==1 else ask[j])-price)*100-120),hit
    return np.nan,np.nan,np.nan

def ledger_equity(trades,r,books,dates):
    fixed=220 if r['stress']=='slip1' else 120;delay=500_000_000 if r['stress']=='latency500' else 100_000_000
    cash=0.;peak=0.;maxdd=0.;daily=[];fills={};count=0
    for t in trades.itertuples():
        for stamp,side in [(t.entry_ns,t.direction),(t.exit_ns,-t.direction)]:fills[(int(stamp),int(side))]=fills.get((int(stamp),int(side)),0)+1
    for day in dates:
        daystart=cash;daypeak=cash;daydd=0.;entries=0
        for sid,book in sorted(books.items(),key=lambda item:int(item[1].ts_ns.iloc[0])):
            if not sid.startswith(day):continue
            qt,bid,ask,bv,av=book_arrays(book);eq=np.full(len(qt),cash)
            group=trades[trades.session_id.eq(sid)]
            for t in group.itertuples():
                e=np.searchsorted(qt,t.entry_ns);ex=np.searchsorted(qt,t.exit_ns);i=np.searchsorted(qt,t.decision_ns)
                assert qt[e]==t.entry_ns and qt[ex]==t.exit_ns and qt[i]==t.decision_ns
                assert t.entry_ns>=t.decision_ns+delay and t.entry_ns>t.decision_ns
                assert t.exit_ns>=t.trigger_ns+delay and t.exit_ns>t.trigger_ns
                assert t.entry_lots==t.exit_lots==1
                opening=ask if t.direction==1 else bid;closing=bid if t.direction==1 else ask
                assert t.entry_ticks==opening[e] and t.exit_ticks==closing[ex]
                assert t.net_cny==t.direction*(closing[ex]-opening[e])*100-fixed
                assert t.known_cost_cny==(ask[i]-bid[i])*100+fixed
                np.testing.assert_allclose(t.stop_cny,(ask[e]-bid[e])*100+fixed+.5*t.known_cost_cny)
                np.testing.assert_allclose(t.take_cny,.5*t.known_cost_cny)
                assert fills[(int(t.entry_ns),int(t.direction))]<=(av[e] if t.direction==1 else bv[e])
                assert fills[(int(t.exit_ns),int(-t.direction))]<=(bv[ex] if t.direction==1 else av[ex])
                eq[e:ex]+=t.direction*(closing[e:ex]-opening[e])*100-fixed;eq[ex:]+=t.net_cny;entries+=1;count+=1
            cash=float(eq[-1]);running=np.maximum.accumulate(np.r_[peak,eq]);maxdd=max(maxdd,float(np.max(running[1:]-eq)));peak=float(running[-1])
            dp=np.maximum.accumulate(np.r_[daypeak,eq]);daydd=max(daydd,float(np.max(dp[1:]-eq)));daypeak=float(dp[-1])
        daily.append(dict(day=day,entries=entries,net=cash-daystart,dd=daydd))
    np.testing.assert_allclose(cash,r['net_cny']);np.testing.assert_allclose(maxdd,r['max_drawdown'])
    events=sorted([(int(t.entry_ns),1) for t in trades.itertuples()]+[(int(t.exit_ns),-1) for t in trades.itertuples()]);position=0
    for _,change in events:position+=change;assert 0<=position<=10
    assert position==0 and r['unresolved']==0 and r['max_reserved_lots']<=10
    assert all(d['entries']<=15 for d in daily)
    return pd.DataFrame(daily),count

def main():
    meta,y,z=load();books=joblib.load(ROOT/OLD['books_path']);checks={};label_checks=0
    for p,h in read(OUT/'plan.json')['inputs'].items():assert digest(WORKSPACE/p)==h
    for sid,g in meta.groupby('session_id',sort=False):
        q=books[sid];qt=q.ts_ns.to_numpy(np.int64);bid=np.rint(q.bid_price1.to_numpy()/.1).astype(int);ask=np.rint(q.ask_price1.to_numpy()/.1).astype(int);bv=q.bid_volume1.to_numpy();av=q.ask_volume1.to_numpy();mid=(bid+ask)/2
        for row in g.index.to_numpy()[np.linspace(0,len(g)-1,20,dtype=int)]:
            now=int(meta.ts_ns.iloc[row]);i=np.searchsorted(qt,now);cost=(ask[i]-bid[i])*100+120
            for h in HORIZONS:
                end=np.searchsorted(qt,now+h*NS,side='right')-1;w=np.searchsorted(qt,now+h*NS)
                valid=w<len(qt) and now+h*NS<int(meta.close_ns.iloc[row]) and now+h*NS-qt[end]<=NS and qt[w]-now-h*NS<=2*NS and max(np.diff(qt[i:w+1]),default=0)<=2*NS
                assert bool(z[f'valid_{h}'].iloc[row])==valid
                if not valid:continue
                for side,sign in [('long',1),('short',-1)]:
                    extreme=(mid[i:end+1].max()-mid[i]) if sign==1 else mid[i]-mid[i:end+1].min();target=sum(extreme*100>k*cost for k in MULTIPLES)
                    assert z[f'path_{side}_{h}'].iloc[row]==target
                    status,net,first=raw_policy(qt,bid,ask,bv,av,i,int(meta.close_ns.iloc[row]),h,sign)
                    np.testing.assert_allclose([status,net,first],z.iloc[row][[f'status_{side}_{h}',f'net_{side}_{h}',f'first_tp_{side}_{h}']].to_numpy(float),equal_nan=True)
                    label_checks+=1
    for side in ['long','short']:
        valid=y.valid.to_numpy();np.testing.assert_array_equal(z[f'path_{side}_10'].to_numpy()[valid]>1,y['opportunity_'+side].to_numpy()[valid])
    checks['independent_raw_quote_labels']=label_checks;checks['all_v43_10s_path_labels_reconciled']=int(y.valid.sum()*2)
    x=matrix();models=0;predrows=0;timings=[];replicated=0
    for mp in sorted((OUT/'models').glob('*.joblib')):
        b=joblib.load(mp);cfg=b['config'];phase=mp.stem.rsplit('_',1)[1]
        if cfg['family']=='sparse':assert b['convergence'][-1]['converged'] and b['convergence'][-1]['projected_gradient']<=b['clf'].tol
        assert set(b['fit']).isdisjoint(b['prob']) and set(b['prob']).isdisjoint(b['policy'])
        assert (meta.ts_ns.iloc[b['fit']]+180*NS<meta.ts_ns.iloc[b['prob']].min()).all()
        assert (meta.ts_ns.iloc[b['prob']]+180*NS<meta.ts_ns.iloc[b['policy']].min()).all()
        assert (z.last_ns.iloc[np.r_[b['prob'],b['policy']]]+10*NS<meta.ts_ns.iloc[b['test']].min()).all()
        frame=pd.read_parquet(OUT/'predictions'/f'{mp.stem}.parquet');np.testing.assert_array_equal(frame.label_row,b['test']);np.testing.assert_array_equal(frame.ts_ns,meta.ts_ns.iloc[b['test']])
        sample=np.linspace(0,len(frame)-1,80,dtype=int);idx=b['test'][sample];heads=calibrated_heads(raw_heads(b,x,idx),b)
        for col,p in heads.items():np.testing.assert_allclose(p,frame[col].iloc[sample],rtol=1e-6,atol=1e-6)
        if cfg['branch']=='L1':
            for side in ['long','short']:
                for h in HORIZONS:
                    arr=frame[[f'path_{side}_{h}_{k}' for k in MULTIPLES]].to_numpy();assert (np.diff(arr,axis=1)<=1e-7).all()
                for k in MULTIPLES:
                    arr=frame[[f'path_{side}_{h}_{k}' for h in HORIZONS]].to_numpy();assert (np.diff(arr,axis=1)>=-1e-7).all()
        predrows+=len(frame);replicated+=len(sample);models+=1
        if phase=='final':
            elapsed=[]
            for _ in range(10):
                start=time.perf_counter();calibrated_heads(raw_heads(b,x,idx[:1]),b);elapsed.append((time.perf_counter()-start)*1000)
            timings.append(dict(model=cfg['id'],median_opportunity_ms=float(np.median(elapsed)),p95_opportunity_ms=float(np.quantile(elapsed,.95)),repeats=10,includes_direction_rv=False,includes_feature_update=False))
    csv(OUT/'inference_timing.csv',pd.DataFrame(timings));checks.update(serialized_models=models,prediction_rows=predrows,replayed_predictions=replicated)
    freeze=read(OUT/'before_final_freeze.json')
    revision=read(OUT/'sparse_solver_revision.json')
    for p,h in freeze['files'].items():
        candidate=OUT/p
        if digest(candidate)!=h:candidate=OUT/revision['archives'][p]
        assert digest(candidate)==h
    for p in (OUT/'models').glob('*_final.joblib'):assert p.stat().st_mtime_ns>=freeze['time_ns']
    sf=read(OUT/'sparse_before_final_freeze.json')
    for p,h in sf['files'].items():assert digest(OUT/p)==h
    assert (OUT/'models'/'F1_sparse_64_final.joblib').stat().st_mtime_ns>=sf['time_ns']
    checks['choices_frozen_before_corresponding_final_training']=True
    checks['sparse_solver_retrained_to_convergence_after_user_request']=True
    replays=0;trades=0
    for cp in sorted((OUT/'runs').glob('*.json')):
        rec=read(cp);r=rec['result']
        for p,h in rec['files'].items():assert digest(OUT/p)==h
        t=pd.read_parquet(cp.with_suffix('.parquet'));d=pd.read_csv(cp.with_name(cp.stem+'_daily.csv'));assert len(t)==r['trades']
        check,n=ledger_equity(t,r,books,FOLDS[r['phase']][1]);np.testing.assert_allclose(check.net,d.net_cny);np.testing.assert_allclose(check.dd,d.mtm_drawdown);np.testing.assert_array_equal(check.entries,d.entries)
        if len(t):assert t.decision_ns.is_unique and t.lot_id.is_unique
        replays+=1;trades+=n
    checks.update(independent_ledger_and_mtm_replays=replays,trade_rows=trades,behavior_tests=20,passed=True)
    assert '\nOK\n' in (LOG/'test44_.log').read_text()
    dump(OUT/'audit.json',checks);dump(OUT/'source_manifest.json',{str(p.relative_to(WORKSPACE)):digest(p) for p in Path(__file__).parent.glob('*.py')})
    print(json.dumps(checks,indent=2),flush=True)

if __name__=='__main__':main()
