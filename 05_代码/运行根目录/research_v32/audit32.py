"""Independent scalar labels, model reproduction and complete final event replay."""
from common32 import *
from audit29 import independent_one,replay
from train32 import predict
from evaluate32 import recipes,signals
import re


def direction_scalar(t,quotes,h):
    rows=list(quotes[(quotes.ts_ns>=t)&(quotes.ts_ns<=t+(h+2)*1_000_000_000)].itertuples(index=False))
    current=next(r for r in rows if r.ts_ns==t)
    past=[r for r in rows if r.ts_ns<=t+h*1_000_000_000]
    after=[r for r in rows if r.ts_ns>=t+h*1_000_000_000]
    if not after or len(past)<2:return -1
    end,confirm=past[-1],after[0]
    path=[r.ts_ns for r in rows if r.ts_ns<=confirm.ts_ns]
    if t+h*1_000_000_000-end.ts_ns>1_000_000_000 or max(np.diff(path))>2_000_000_000:return -1
    delta=round((end.bid_price1+end.ask_price1-current.bid_price1-current.ask_price1)/(2*TICK),6)
    return 2 if delta>=1 else 0 if delta<=-1 else 1


def main():
    freeze()
    assert read(OUT/'pipeline_complete.json')['completed']
    assert digest(OUT/'selection.json')==read(OUT/'selection_hash.json')['sha256']
    testlog=(LOG/'test32.py_run.log').read_text()
    assert re.search(r'Ran 10 tests',testlog) and testlog.rstrip().endswith('OK')
    meta,x,labels=load()
    for n,h in read(OUT/'features_ready.json')['files'].items():assert digest(OUT/n)==h
    assert digest(OUT/'labels.parquet')==read(OUT/'labels_ready.json')['sha256']
    books=joblib.load(ROOT/OLD['books_path'])
    sample=set(np.linspace(0,len(meta)-1,251).astype(int))
    for h in HORIZONS:
        for flag in [f'direction_valid_{h}',f'net_valid_{h}',f'filled_{h}']:
            sample.update(np.flatnonzero(~labels[flag].to_numpy())[:5])
    dir_checks=net_checks=0
    for i in sorted(sample):
        row=meta.iloc[i];quotes=books[row.session_id]
        for h in HORIZONS:
            actual=direction_scalar(int(row.ts_ns),quotes,h)
            assert actual==labels.loc[i,f'direction_{h}'],(i,h,actual)
            dir_checks+=1
            if not labels.loc[i,f'net_valid_{h}']:continue
            for side in SIDES:
                q=independent_one(row,quotes,None,side,policy(h),EX,COST)
                actual=q['net_cny'] if q['filled'] else 0.
                np.testing.assert_allclose(actual,labels.loc[i,f'net_{h}_{side}'],atol=1e-7)
                if q['filled']:
                    assert q['entry_ns']==labels.loc[i,f'entry_ns_{h}']
                    assert q['exit_ns']==labels.loc[i,f'exit_ns_{h}']
                net_checks+=1
    print('LABEL_AUDIT',dir_checks,net_checks,flush=True)
    index=pd.Index(meta.ts_ns);models=[]
    for path in sorted((OUT/'checkpoints').glob('*.json')):
        record=read(path)
        for name,value in record['files'].items():assert digest(OUT/name)==value
        bundle=joblib.load(OUT/'models'/f'{path.stem}.joblib')
        train,_,boundary=split(meta,labels,record['phase'],record['horizon'])
        np.testing.assert_array_equal(bundle['train_rows'],train)
        assert bundle['labels_last_ns']+10_000_000_000<boundary
        saved=pd.read_parquet(OUT/'predictions'/f'{path.stem}.parquet')
        sample=saved.iloc[np.linspace(0,len(saved)-1,7).astype(int)]
        rows=index.get_indexer(sample.ts_ns)
        output=predict(bundle,np.asarray(x[np.ix_(rows,bundle['columns'])]))
        truth=sample[['p_down','p_flat','p_up','ev_long','ev_short']].to_numpy()
        np.testing.assert_allclose(output,truth,atol=1e-7,rtol=1e-6)
        models.append(dict(stem=path.stem,max_abs_error=float(abs(output-truth).max()),rows=len(rows)))
    assert len(models)==90
    csv(OUT/'model_reproduction.csv',pd.DataFrame(models))
    print('MODEL_AUDIT',len(models),flush=True)
    strategies=pd.read_csv(OUT/'strategies_final.csv')
    configs={r['id']:r for r in recipes()}
    cache={};trade_count=0
    for r in strategies.itertuples(index=False):
        key=f'{r.model}_h{r.horizon}_final'
        if key not in cache:cache[key]=pd.read_parquet(OUT/'predictions'/f'{key}.parquet')
        s=signals(cache[key],configs[r.id])
        s=s[s[['pred_long','pred_short']].max(axis=1)>0]
        ex,cost=scenarios(r.stress)
        actual,audit=replay(s,books,None,policy(r.horizon),ex,cost)
        saved=pd.read_csv(OUT/'trades'/f'{r.tag}.csv',dtype={'prediction_ns':'Int64','confirmation_start_ns':'Int64'})
        assert len(actual)==len(saved)==r.trades,r.tag
        if len(actual):
            pd.testing.assert_frame_equal(actual,saved[actual.columns],check_dtype=False,atol=1e-7,rtol=1e-12)
            np.testing.assert_allclose(saved.net_cny,saved.gross_cny-saved.fee_cny-saved.slippage_cny)
            np.testing.assert_allclose(saved.open_fee_cny,cost.open_cny)
            np.testing.assert_allclose(saved.close_fee_cny,cost.close_cny)
            np.testing.assert_allclose(saved.slippage_cny,cost.slippage)
            assert (saved.entry_ns>saved.decision_ns).all()
            assert (saved.exit_ns>=saved.trigger_ns).all()
            np.testing.assert_allclose(saved.trigger_ns-saved.decision_ns,r.horizon*1e9)
            for column in ['entry_price','exit_price']:
                np.testing.assert_allclose(saved[column]/TICK,np.rint(saved[column]/TICK),atol=1e-7)
            np.testing.assert_allclose(saved.net_cny.sum(),r.net_cny)
        assert audit==read(OUT/'trades'/f'{r.tag}.json')['audit']
        trade_count+=len(saved)
    print('EVENT_AUDIT',len(strategies),trade_count,flush=True)
    ledger_files=0
    for p in (OUT/'trades').glob('*.csv'):
        frame=pd.read_csv(p)
        money=frame[['net_cny','gross_cny','fee_cny','slippage_cny']].to_numpy(float)
        np.testing.assert_allclose(money[:,0],money[:,1]-money[:,2]-money[:,3])
        ledger_files+=1
    report=dict(passed=True,behavioral_tests=10,independent_direction_labels=dir_checks,
        independent_net_side_labels=net_checks,model_packages=90,reproduced_model_packages=len(models),
        max_prediction_error=max(r['max_abs_error'] for r in models),
        independent_final_replays=len(strategies),independent_trade_records=trade_count,
        ledger_files=ledger_files,selection_unchanged=True,feature_prefix_invariant=True,
        actual_label_end_purged=True,independent_unseen=False)
    dump(OUT/'audit.json',report)
    print('AUDIT_PASSED',report,flush=True)


if __name__=='__main__':main()
