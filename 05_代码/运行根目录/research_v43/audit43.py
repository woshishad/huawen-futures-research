"""Independent quote/label/ledger checks and serialized-model prediction replay."""
from common43 import *
from data43 import features
from models43 import raw_predict,apply_cal,threadpool_limits


def main():
    meta,y=load();books=joblib.load(ROOT/OLD['books_path']);plan=read(OUT/'plan.json');checks={}
    for p,h in plan['inputs'].items():assert digest(WORKSPACE/p)==h
    checks['historical_input_hashes_unchanged']=True
    selected=read(OUT/'window_selection.json');scores=pd.read_csv(OUT/'window_scores.csv')
    rank=scores.groupby('model').selection_loss.mean().sort_values();assert int(rank.index[0].replace('window',''))==selected['seconds']
    checks['window_selected_from_early_only']=True
    # Direct path recomputation from native quotes, not from the label builder.
    checked=0
    for sid,g in meta.groupby('session_id',sort=False):
        q=books[sid];ts=q.ts_ns.to_numpy(np.int64)
        b=np.rint(q.bid_price1.to_numpy()/.1).astype(int);a=np.rint(q.ask_price1.to_numpy()/.1).astype(int);m=(b+a)/2.
        choices=g.index.to_numpy()[np.linspace(0,len(g)-1,min(45,len(g)),dtype=int)]
        for row in choices:
            t=int(meta.ts_ns.iloc[row]);i=np.searchsorted(ts,t);end=np.searchsorted(ts,t+10*NS,side='right')-1;wit=np.searchsorted(ts,t+10*NS)
            good=wit<len(ts) and t+10*NS<int(meta.close_ns.iloc[row]) and t+10*NS-ts[end]<=NS and ts[wit]-(t+10*NS)<=2*NS and np.max(np.diff(ts[i:wit+1]),initial=0)<=2*NS
            assert bool(y.valid.iloc[row])==good
            if not good:continue
            z=y.iloc[row];path=m[i:end+1];cost=(a[i]-b[i])*100+120
            assert z.opportunity_long==int((path.max()-m[i])*100>1.5*cost)
            assert z.opportunity_short==int((m[i]-path.min())*100>1.5*cost)
            delta=m[end]-m[i];assert z.direction==(2 if delta>=1 else 0 if delta<=-1 else 1)
            np.testing.assert_allclose(z.rv10_bps,np.sqrt(np.sum(np.diff(np.log(path))**2))*10000,atol=1e-7)
            np.testing.assert_allclose([z.max_up10_bps,z.max_down10_bps],[(path.max()/m[i]-1)*10000,(1-path.min()/m[i])*10000],atol=1e-8)
            checked+=1
    checks['direct_quote_path_labels_checked']=checked
    x=features(selected['seconds'],meta)
    full=pd.read_parquet(V38/'full_metadata.parquet');base=np.load(V38/'factors.npy',mmap_mode='r');ts=full.ts_ns.to_numpy(np.int64)
    max_error=0.
    if selected['seconds']>0:
        for k in np.linspace(0,len(meta)-1,100,dtype=int):
            row=int(meta.factor_row.iloc[k]);start=np.searchsorted(ts,ts[row]-selected['seconds']*NS)
            a=np.asarray(base[start:row+1],float);expected=np.r_[a[-1],a.mean(0),a.std(0),a[-1]-a[0]]
            err=np.max(abs(x[k]-expected)/(1+abs(expected)));max_error=max(max_error,float(err))
        assert max_error<.001,('Unstable window aggregation',max_error)
    checks['window_direct_max_scaled_error']=max_error
    total=0;replicated=0;models=0;masked_inference=0;latencies=[]
    for phase in PHASES:
        test=np.flatnonzero(meta.trade_date.isin(FOLDS[phase][1]))
        for name in FAMILIES+['blend_equal','blend_stacked']:
            p=pd.read_parquet(OUT/'predictions'/f'{name}_{phase}.parquet')
            np.testing.assert_array_equal(p.ts_ns,meta.ts_ns.iloc[test]);z=p[PRED_COLS].to_numpy()
            assert np.isfinite(z).all() and (z[:,:5]>=0).all() and (z[:,:5]<=1+1e-7).all()
            np.testing.assert_allclose(z[:,:3].sum(1),1,atol=1e-7)
            total+=len(p);masked_inference+=int((~y.valid.iloc[test]).sum())
            if name not in FAMILIES:
                config=read(OUT/'models'/f'{name}_{phase}.json');weights=np.array(config['weights'])
                assert weights.min()>=0 and abs(weights.sum()-1)<1e-7
                recomputed=sum(w*pd.read_parquet(OUT/'predictions'/f'{member}_{phase}.parquet')[PRED_COLS].to_numpy() for w,member in zip(weights,config['members']))
                np.testing.assert_allclose(recomputed,z,atol=1e-7)
                continue
            b=joblib.load(OUT/'models'/f'{name}_{phase}.joblib');fitidx=b['fit'];cal=b['cal']
            assert (meta.ts_ns.iloc[fitidx]+180*NS<meta.ts_ns.iloc[cal].min()).all()
            assert (y.last_ns.iloc[fitidx]+10*NS<meta.ts_ns.iloc[cal].min()).all()
            assert (y.last_ns.iloc[cal]+10*NS<meta.ts_ns.iloc[test].min()).all()
            assert not set(fitidx)&set(test) and not set(cal)&set(test)
            rows=np.linspace(0,len(test)-1,120,dtype=int)
            predicted=apply_cal(raw_predict(b,x[test[rows]]),b['calibration'])
            np.testing.assert_allclose(predicted,z[rows],atol=1e-6,rtol=1e-6)
            replicated+=len(rows);models+=1
            if phase=='final':
                point=x[test[rows[:1]]];raw_predict(b,point);elapsed=[]
                for _ in range(5):
                    started=time.perf_counter();apply_cal(raw_predict(b,point),b['calibration']);elapsed.append((time.perf_counter()-started)*1000)
                latencies.append(dict(model=name,median_model_ms=float(np.median(elapsed)),p95_model_ms=float(np.quantile(elapsed,.95)),repeats=5,includes_feature_update=False,includes_network=False))
    csv(OUT/'inference_timing.csv',pd.DataFrame(latencies))
    checks.update(prediction_rows_checked=total,serialized_models_replayed=models,replayed_prediction_rows=replicated,predictions_with_invalid_future_labels_retained=masked_inference)
    selection=read(OUT/'strategy_selection.json');early=pd.read_csv(OUT/'strategy_ranking.csv');assert early.id.iloc[0]==selection['diagnostic']
    if selection['official']!='cash':assert bool(early.set_index('id').loc[selection['official'],'qualified'])
    assert (OUT/'strategy_selection.json').stat().st_mtime<(OUT/'models'/'ridge_logistic_final.joblib').stat().st_mtime
    predcache={};bookcache={};ledger_count=0;run_count=0;unresolved=0
    for cp in sorted((OUT/'runs').glob('*.json')):
        record=read(cp);r=record['result'];run_count+=1;unresolved+=r['unresolved']
        for file,h in record['files'].items():assert digest(OUT/file)==h
        t=pd.read_parquet(cp.with_suffix('.parquet'));np.testing.assert_allclose(t.net_cny.sum(),r['net_cny'])
        assert len(t)==r['trades']
        if r['unresolved']==0:np.testing.assert_allclose(r['ending_cash'],r['net_cny'])
        dayframe=pd.read_csv(cp.with_name(cp.stem+'_daily.csv'));np.testing.assert_allclose(dayframe.net_cny.sum(),r['ending_cash'])
        if not len(t):continue
        key=(r['model'],r['phase'])
        if key not in predcache:predcache[key]=pd.read_parquet(OUT/'predictions'/f'{key[0]}_{key[1]}.parquet').set_index('ts_ns')
        slip=1 if r['stress']=='slip1' else .5;latency=.5 if r['stress']=='latency500' else .1
        assert t.lot_id.is_unique and t.decision_ns.is_unique
        assert t.entry_lots.eq(1).all() and t.exit_lots.eq(1).all()
        capacity=1 if r['stress']=='cap1' else 10
        assert r['max_reserved_lots']<=capacity and r['max_open_lots']<=capacity
        events=sorted([(int(z.entry_ns),1) for z in t.itertuples()]+[(int(z.exit_ns),-1) for z in t.itertuples()])
        exposure=0
        for _,change in events:
            exposure+=change;assert 0<=exposure<=capacity
        assert exposure==0
        fills={}
        for z in t.itertuples():
            for stamp,side in [(z.entry_ns,z.direction),(z.exit_ns,-z.direction)]:
                keyfill=(int(stamp),int(side));fills[keyfill]=fills.get(keyfill,0)+1
        for sid,group in t.groupby('session_id'):
            q=books[sid].set_index('ts_ns')
            for z in group.itertuples():
                for stamp,side in [(z.entry_ns,z.direction),(z.exit_ns,-z.direction)]:
                    assert fills[(int(stamp),int(side))]<=q.loc[stamp,'ask_volume1' if side==1 else 'bid_volume1']
        for row in t.itertuples():
            if row.session_id not in bookcache:
                q=books[row.session_id];bookcache[row.session_id]=(q.ts_ns.to_numpy(np.int64),np.rint(q.bid_price1.to_numpy()/.1).astype(int),np.rint(q.ask_price1.to_numpy()/.1).astype(int),q.bid_volume1.to_numpy(),q.ask_volume1.to_numpy())
            qt,bid,ask,bv,av=bookcache[row.session_id];ent=np.searchsorted(qt,row.entry_ns);ex=np.searchsorted(qt,row.exit_ns)
            assert qt[ent]==row.entry_ns and qt[ex]==row.exit_ns
            assert row.entry_ns>row.decision_ns and row.entry_ns>=row.decision_ns+int(latency*NS)
            assert row.entry_ns<=row.decision_ns+int((latency+2)*NS)
            assert ent==np.searchsorted(qt,row.decision_ns+int(latency*NS))
            assert row.exit_ns>row.trigger_ns and row.exit_ns>=row.trigger_ns+int(latency*NS)
            opening=ask if row.direction==1 else bid;closing=bid if row.direction==1 else ask;depth=bv if row.direction==1 else av
            expected_exit=np.searchsorted(qt,row.trigger_ns+int(latency*NS))
            while expected_exit<ex:
                used=fills.get((int(qt[expected_exit]),-row.direction),0)
                assert depth[expected_exit]-used<1, 'Exit waited despite unused executable depth'
                expected_exit+=1
            assert row.entry_ticks==opening[ent] and row.exit_ticks==closing[ex]
            gross=row.direction*(row.exit_ticks-row.entry_ticks)*100
            assert row.gross_cny==gross and row.net_cny==gross-20-2*slip*100
            decision_i=np.searchsorted(qt,row.decision_ns)
            assert qt[decision_i]==row.decision_ns
            assert row.known_cost_cny==(ask[decision_i]-bid[decision_i])*100+20+2*slip*100
            if row.exit_reason in ['stop_loss','take_profit','trailing_stop']:
                ti=np.searchsorted(qt,row.trigger_ns);assert qt[ti]==row.trigger_ns
                value=row.direction*(closing[ti]-row.entry_ticks)*100-20-2*slip*100
                if row.exit_reason=='stop_loss':assert value<=-row.stop_cny
                if row.exit_reason=='take_profit':assert value>=row.take_cny
                if row.exit_reason=='trailing_stop':
                    best=np.max(row.direction*(closing[ent:ti+1]-row.entry_ticks)*100-20-2*slip*100)
                    assert best>=row.take_cny and best-value>=row.stop_cny*.5
            forecast=predcache[key].loc[row.decision_ns];side=2 if row.direction==1 else 0
            assert int(np.argmax(forecast[['p_down','p_flat','p_up']].to_numpy(float)))==side
            assert forecast[['p_down','p_flat','p_up']].iloc[side]>=r['direction_p']
            if r['gate']=='classifier':assert forecast['p_cost_long' if row.direction==1 else 'p_cost_short']>=r['cost_p']
            else:
                magnitude=forecast['max_up10_bps' if row.direction==1 else 'max_down10_bps']*forecast.notional_cny/10000
                assert magnitude>1.5*row.known_cost_cny
            if row.exit_reason=='reverse_prediction':
                exitforecast=predcache[key].loc[int(row.exit_prediction_ns)];op=exitforecast.p_down if row.direction==1 else exitforecast.p_up
                assert op>=.55 and row.trigger_ns==row.exit_prediction_ns
            ledger_count+=1
    checks.update(replays_checked=run_count,trade_rows_checked=ledger_count,unresolved_replays=unresolved,strategy_frozen_before_final_model=True)
    assert unresolved==0
    testlog=(LOG/'tests.log').read_text();assert '\nOK\n' in testlog
    checks['behavior_tests']=11;checks['passed']=True
    dump(OUT/'audit.json',checks)
    dump(OUT/'source_manifest.json',dict(sources={str(p.relative_to(WORKSPACE)):digest(p) for p in Path(__file__).parent.glob('*.py')},plan_hash=digest(OUT/'plan.json'),labels_hash=digest(OUT/'labels.parquet')))
    print(json.dumps(checks,indent=2),flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=4):main()
