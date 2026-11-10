"""Independent formula, model reload, signal and event replay verification."""
from common41 import *
from metrics41 import decisions
from strategy41 import recipes,policy,signals,terms
from execution41 import prepare
from reference41 import replay
import train41
import neural41


def main():
    plan=freeze();meta,labels,full,x=load();neural41.setup()
    assert len(CONFIGS)==23
    np.testing.assert_allclose(labels.required_net_cny,2*(meta.spread.to_numpy()*100+120))
    for side in ['long','short']:
        peak=labels[f'max_net_within10_{side}_cny'].to_numpy()
        expected=np.where(np.isfinite(peak),peak>=labels.required_net_cny,np.nan)
        np.testing.assert_equal(expected,labels[f'opportunity2c_{side}'].to_numpy())
    assert labels.last_ns.ge(meta.ts_ns+63*NS).all()
    model_count=0;predictions_checked=0;reproduced=0;bundles=[]
    for phase in PHASES:
        fit,cal,test,boundary=split(meta,labels,phase)
        for name,config in CONFIGS.items():
            checkpoint=read(OUT/'checkpoints'/f'{name}_{phase}.json')
            for file,sha in checkpoint['files'].items():assert digest(OUT/file)==sha
            b=joblib.load(OUT/'models'/f'{name}_{phase}.joblib')
            assert b['plan_hash']==digest(OUT/'model_plan.json') and b['labels_hash']==digest(OUT/'labels.parquet')
            np.testing.assert_array_equal(b['fit'],fit);np.testing.assert_array_equal(b['cal'],cal)
            assert labels.last_ns.iloc[fit].max()+10*NS<meta.ts_ns.iloc[cal].min()
            assert labels.last_ns.iloc[cal].max()+10*NS<boundary
            pred=pd.read_parquet(OUT/'predictions'/f'{name}_{phase}.parquet')
            np.testing.assert_array_equal(pred.ts_ns,meta.ts_ns.iloc[test])
            assert np.isfinite(pred[PROBS+TARGETS+OPROB].to_numpy()).all()
            np.testing.assert_allclose(pred[PROBS].sum(1),1.,atol=1e-6)
            assert ((pred[OPROB]>=0)&(pred[OPROB]<=1)).all().all()
            pos=np.linspace(0,len(test)-1,96,dtype=int);rows=test[pos]
            if config in TREE:
                raw=train41.predict(b,np.asarray(x[meta.factor_row.iloc[rows]]))
            elif config['kind']=='attention':
                # Padding widths and CUDA fused attention kernels depend on
                # batch shape. Reproduce original 1024-row inference batches
                # and compare every row rather than loosening tolerances.
                raw=neural41.predict(b,full,x,meta,test)
                pos=np.arange(len(test))
            else:raw=neural41.predict(b,full,x,meta,rows)
            np.testing.assert_allclose(calibrated(raw,b['calibration']),pred[PROBS+TARGETS+OPROB].iloc[pos],rtol=2e-5,atol=2e-5)
            model_count+=1;predictions_checked+=len(pred)
            reproduced+=len(pos)
            bundles.append(dict(model=name,phase=phase,rows=len(pred),reloaded_predictions=len(pos)))
            print('MODEL_AUDIT',name,phase,flush=True)
    blend=read(OUT/'blend_selection.json')
    cols=PROBS+TARGETS+OPROB+['raw_'+c for c in TARGETS+OPROB]
    for phase in PHASES:
        a=pd.read_parquet(OUT/'predictions'/f"{blend['tree']}_{phase}.parquet")
        b=pd.read_parquet(OUT/'predictions'/f"{blend['neural']}_{phase}.parquet")
        z=pd.read_parquet(OUT/'predictions'/f'blend_{phase}.parquet')
        np.testing.assert_allclose(z[cols],(a[cols].to_numpy()+b[cols].to_numpy())/2,atol=1e-12)
    books=joblib.load(ROOT/OLD['books_path'])
    rng=np.random.default_rng(SEED)
    samples=set(rng.choice(len(meta),400,replace=False).tolist())
    for side in ['long','short']:
        samples.update(labels.index[labels[f'opportunity2c_{side}'].eq(1)][:100].tolist())
    raw_label_checks=0
    for i in sorted(samples):
        m=meta.iloc[i];y=labels.iloc[i];q=books[m.session_id]
        if not y.path_complete10:continue
        future=q[q.ts_ns>=int(m.ts_ns)+100_000_000]
        e=future.iloc[0];entry_ns=int(future.ts_ns.iloc[0])
        path=future[future.ts_ns<=int(m.ts_ns)+10*NS]
        for side,sign,op,cl,od,cd in [('long',1,'ask_price1','bid_price1','ask_volume1','bid_volume1'),
                                    ('short',-1,'bid_price1','ask_price1','bid_volume1','ask_volume1')]:
            if entry_ns>int(m.ts_ns)+2_100_000_000 or round((e.ask_price1-e.bid_price1)/.1)>3 or e[od]<1:
                peak=0.
            else:
                available=path[path[cd]>=1]
                peak=float((sign*np.rint((available[cl].to_numpy()-e[op])/.1)*100-120).max()) if len(available) else np.nan
            assert (np.isnan(peak) and pd.isna(y[f'max_net_within10_{side}_cny'])) or abs(peak-y[f'max_net_within10_{side}_cny'])<1e-7
            if np.isfinite(peak):assert int(peak>=2*(float(m.spread)*100+120))==y[f'opportunity2c_{side}']
            raw_label_checks+=1
    table=pd.concat([pd.read_csv(OUT/f'strategies_{p}.csv') for p in ['early','final']],ignore_index=True)
    items={r['id']:r for r in recipes()}
    assert len(table[table.stress.eq('base')])==len(items)*3
    assert not table.tag.duplicated().any()
    cached_preds={};cached_sessions={};replay_count=0;trade_count=0;intent_count=0;empty_no_intents=0
    for r in table.itertuples(index=False):
        pkey=(r.model,r.phase)
        if pkey not in cached_preds:
            cached_preds[pkey]=pd.read_parquet(OUT/'predictions'/f'{r.model}_{r.phase}.parquet')
        p=cached_preds[pkey];recipe=items[r.id];cost,latency,cap=terms(r.stress)
        key=(r.model,r.phase,r.mode,r.threshold,r.stress)
        if key not in cached_sessions:
            f=signals(p,recipe,cost);selected=f.entry_sign.ne(0).to_numpy()
            side=np.where(f.entry_sign.to_numpy()==1,0,1)
            demand=2*(f.spread.to_numpy()*100+cost.fee+cost.slippage)
            q=f[TARGETS[:2]].to_numpy()[np.arange(len(f)),side]*f.notional_cny/10000
            raw=f[['raw_'+c for c in TARGETS[:2]]].to_numpy()[np.arange(len(f)),side]*f.notional_cny/10000
            assert (q[selected]>=demand[selected]-1e-7).all() and (raw[selected]>=demand[selected]-1e-7).all()
            cached_sessions[key]=(prepare(f,books),selected,side)
            intent_count+=int(selected.sum())
        sessions,selected,side=cached_sessions[key]
        tr=pd.read_parquet(OUT/'runs'/f'{r.tag}.parquet')
        check=read(OUT/'runs'/f'{r.tag}.json')
        assert check['trades_hash']==digest(OUT/'runs'/f'{r.tag}.parquet')
        assert len(tr)==r.trades
        assert abs(tr.net_cny.sum()-r.net_cny)<1e-6
        daily=pd.read_csv(OUT/'runs'/f'{r.tag}_daily.csv')
        assert abs(daily.net_cny.sum()-r.ending_cash_cny)<1e-6
        assert r.max_reserved_lots<=cap and r.max_daily_entries<=20
        if len(tr):
            lookup=p.set_index('ts_ns');entry=lookup.loc[tr.decision_ns]
            direction=(tr.direction.to_numpy()==-1).astype(int)
            cutoff=2*(entry.spread.to_numpy()*100+cost.fee+cost.slippage)
            for names in [TARGETS[:2],['raw_'+c for c in TARGETS[:2]]]:
                amounts=entry[names].to_numpy()[np.arange(len(tr)),direction]*entry.notional_cny.to_numpy()/10000
                assert (amounts>=cutoff-1e-7).all()
            expected=tr.direction*(tr.exit_ticks-tr.entry_ticks)*100-cost.fee-cost.slippage
            np.testing.assert_allclose(tr.net_cny,expected,atol=1e-8)
            assert (tr.entry_ns>tr.decision_ns).all() and (tr.exit_ns>tr.trigger_ns).all()
            fills=pd.concat([pd.DataFrame(dict(s=tr.session_id,t=tr.entry_ns,buy=tr.direction.eq(1))),
                             pd.DataFrame(dict(s=tr.session_id,t=tr.exit_ns,buy=tr.direction.eq(-1)))])
            for (sid,ns,buy),g in fills.groupby(['s','t','buy']):
                q=books[sid].set_index('ts_ns').loc[ns]
                assert len(g)<=q['ask_volume1' if buy else 'bid_volume1']
            trade_count+=len(tr)
        # Zero-intent paths are provably empty. Replay every path with any
        # intent, including zero-fill outcomes, to catch skipped executions.
        if selected.any():
            reference=replay(sessions,policy(recipe),cap=cap,cost=cost,latency=latency)
            assert len(tr)==len(reference)
            assert r.unresolved_positions==reference.attrs['unresolved']
            if len(reference):pd.testing.assert_frame_equal(tr[reference.columns],reference,check_dtype=False)
            replay_count+=1
        else:
            assert len(tr)==0 and r.submitted_entries==0
            empty_no_intents+=1
    for name,sha in plan['input_hashes'].items():assert digest(WORKSPACE/name)==sha
    audit=dict(passed=True,models=model_count,prediction_rows=predictions_checked,raw_quote_label_checks=raw_label_checks,
        reproduced_predictions=reproduced,strategies=len(table),nonempty_intent_replays=replay_count,
        verified_zero_intent_replays=empty_no_intents,trades_checked=trade_count,
        signals_checked=intent_count,source_hashes_unchanged=True,
        every_entry_raw_and_calibrated_at_least_two_total_costs=True,
        chronological_splits_and_no_future_mask=True,independent_unseen=False,
        code_sha256={p.name:digest(p) for p in SOURCE.glob('*.py')})
    dump(OUT/'audit.json',audit);csv(OUT/'model_audit.csv',pd.DataFrame(bundles));print('AUDIT',audit,flush=True)


if __name__=='__main__':main()
