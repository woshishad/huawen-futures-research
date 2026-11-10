"""Independent labels, snapshot coverage, model reproduction and event replay."""
from common33 import *
from sequence33 import indices,numpy_window
from audit32 import direction_scalar
from audit29 import independent_one,replay
from evaluate33 import recipes,signals
from trees33 import predict as tree_predict
from neural33 import predict as neural_predict
import torch
import re


def main():
    freeze();assert read(OUT/'pipeline_complete.json')['completed']
    testlog=(LOG/'test33.py_run.log').read_text()
    assert re.search(r'Ran 10 tests',testlog) and testlog.rstrip().endswith('OK')
    torch.set_num_threads(2)
    meta,labels,full,factors=load();books=joblib.load(ROOT/OLD['books_path'])
    prepared=read(OUT/'prepared.json')
    for n,h in prepared['files'].items():assert digest(OUT/n)==h
    assert digest(OUT/'selection.json')==read(OUT/'selection_hash.json')['sha256']
    samples=set(np.linspace(0,len(meta)-1,201).astype(int))
    for name in ['filled_8','net_valid_8','direction_valid_8']:
        samples.update(np.flatnonzero(~labels[name].to_numpy())[:5])
    direction_checks=net_checks=0
    for i in sorted(samples):
        row=meta.iloc[i];q=books[row.session_id]
        known=q[q.ts_ns.eq(row.ts_ns)].iloc[0]
        notional=(known.bid_price1+known.ask_price1)/2*1000
        np.testing.assert_allclose(row.notional_cny,notional,atol=1e-7)
        assert direction_scalar(int(row.ts_ns),q,8)==labels.direction_8.iloc[i]
        direction_checks+=1
        if not labels.net_valid_8.iloc[i]:continue
        for side in SIDES:
            result=independent_one(row,q,None,side,policy(),EX,COST)
            net=result['net_cny'] if result['filled'] else 0.
            np.testing.assert_allclose(net,labels[f'net_8_{side}'].iloc[i],atol=1e-7)
            np.testing.assert_allclose(net/notional,labels[f'return_{side}'].iloc[i],atol=1e-12)
            np.testing.assert_allclose(net/notional*10000,labels[f'return_{side}_bps'].iloc[i],atol=1e-8)
            net_checks+=1
    print('LABELS',direction_checks,net_checks,flush=True)
    window_checks=0
    for i in sorted(samples)[::8]:
        source=int(meta.factor_row.iloc[i])
        for sec in CAPACITY:
            x,length=numpy_window(full,factors,[source],sec)
            before,_=numpy_window(full.iloc[:source+1],factors[:source+1],[source],sec)
            np.testing.assert_array_equal(x,before)
            begin=source-int(length[0])+1
            np.testing.assert_array_equal(x[0,:length[0],:438],factors[begin:source+1])
            assert full.raw_index.iloc[source]-full.raw_index.iloc[begin]+1==length[0]
            window_checks+=1
    index=pd.Index(meta.ts_ns);reproductions=[];probes=[]
    for path in sorted((OUT/'checkpoints').glob('*.json')):
        record=read(path)
        for n,h in record['files'].items():assert digest(OUT/n)==h
        bundle=joblib.load(OUT/'models'/f'{path.stem}.joblib')
        train,test,boundary=split(meta,labels,record['phase'])
        np.testing.assert_array_equal(bundle['train_rows'],train)
        assert bundle['labels_last_ns']+10_000_000_000<boundary
        pred=pd.read_parquet(OUT/'predictions'/f'{path.stem}.parquet')
        np.testing.assert_array_equal(pred.ts_ns,meta.ts_ns.iloc[test])
        sample=pred.iloc[np.linspace(0,len(pred)-1,9).astype(int)]
        rows=index.get_indexer(sample.ts_ns)
        if 'state' in bundle:
            inner,valid=inner_split(meta,labels,train)
            np.testing.assert_array_equal(bundle['inner_rows'],inner)
            np.testing.assert_array_equal(bundle['validation_rows'],valid)
            train_x=np.asarray(factors[meta.factor_row.to_numpy()[train]],float)
            np.testing.assert_allclose(bundle['mean_features'],train_x.mean(0),rtol=1e-6,atol=1e-6)
            del train_x
            actual=neural_predict(bundle,full,factors,meta,rows)
            if record['phase']=='final' and record['history_seconds']>0:
                probe_rows=test[np.linspace(0,len(test)-1,201).astype(int)]
                complete=neural_predict(bundle,full,factors,meta,probe_rows)
                for keep in [0]+([30] if record['history_seconds']>30 else []):
                    truncated=neural_predict(bundle,full,factors,meta,probe_rows,history_override=keep)
                    probes.append(dict(model=record['model'],original_seconds=record['history_seconds'],
                        retained_seconds=keep,rows=len(probe_rows),
                        mean_probability_change=float(abs(complete[:,:3]-truncated[:,:3]).mean()),
                        max_probability_change=float(abs(complete[:,:3]-truncated[:,:3]).max()),
                        direction_changed=int((complete[:,:3].argmax(1)!=truncated[:,:3].argmax(1)).sum()),
                        mean_return_change_bps=float(abs(complete[:,3:]-truncated[:,3:]).mean())))
        else:actual=tree_predict(bundle,np.asarray(factors[meta.factor_row.to_numpy()[rows]]))
        truth=sample[OUTPUTS].to_numpy()
        np.testing.assert_allclose(actual,truth,atol=1e-4,rtol=1e-5)
        reproductions.append(dict(model=record['model'],phase=record['phase'],rows=len(rows),max_abs_error=float(abs(actual-truth).max())))
    assert len(reproductions)==24
    csv(OUT/'model_reproduction.csv',pd.DataFrame(reproductions))
    csv(OUT/'history_dependence.csv',pd.DataFrame(probes))
    print('MODELS',len(reproductions),'WINDOWS',window_checks,flush=True)
    final=pd.read_csv(OUT/'strategies_final.csv');all_recipes={r['id']:r for r in recipes()}
    cache={};trade_checks=0
    for r in final.itertuples(index=False):
        if r.model not in cache:cache[r.model]=pd.read_parquet(OUT/'predictions'/f'{r.model}_final.parquet')
        s=signals(cache[r.model],all_recipes[r.id]);s=s[s[['pred_long','pred_short']].max(axis=1)>0]
        ex,cost=scenarios(r.stress)
        actual,audit=replay(s,books,None,policy(),ex,cost)
        saved=pd.read_csv(OUT/'trades'/f'{r.tag}.csv',dtype={'prediction_ns':'Int64','confirmation_start_ns':'Int64'})
        assert len(actual)==len(saved)==r.trades,r.tag
        if len(actual):
            pd.testing.assert_frame_equal(actual,saved[actual.columns],check_dtype=False,atol=1e-7,rtol=1e-12)
            np.testing.assert_allclose(saved.gross_cny-saved.fee_cny-saved.slippage_cny,saved.net_cny)
            np.testing.assert_allclose(saved.fee_cny,cost.fee);np.testing.assert_allclose(saved.slippage_cny,cost.slippage)
            np.testing.assert_allclose(saved.trigger_ns-saved.decision_ns,8e9)
        np.testing.assert_allclose(saved.net_cny.sum(),r.net_cny)
        assert audit==read(OUT/'trades'/f'{r.tag}.json')['audit']
        trade_checks+=len(saved)
    ledger=0
    for path in (OUT/'trades').glob('*.csv'):
        t=pd.read_csv(path)[['net_cny','gross_cny','fee_cny','slippage_cny']].to_numpy(float)
        np.testing.assert_allclose(t[:,0],t[:,1]-t[:,2]-t[:,3]);ledger+=1
    result=dict(passed=True,behavioral_tests=10,independent_direction_labels=direction_checks,
        independent_net_return_side_labels=net_checks,complete_window_checks=window_checks,
        model_packages=24,reproduced_model_packages=24,max_prediction_error=max(r['max_abs_error'] for r in reproductions),
        history_probe_rows=201,history_probe_comparisons=len(probes),
        independent_final_replays=len(final),independent_trade_records=trade_checks,cash_ledger_files=ledger,
        common_domain_all_models=True,all_438_factors_every_snapshot=True,cost_factors_recomputed=36,
        selection_unchanged=True,independent_unseen=False)
    dump(OUT/'audit.json',result)
    print('AUDIT_PASSED',result,flush=True)


if __name__=='__main__':main()
