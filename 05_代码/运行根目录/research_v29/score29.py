"""Evaluate frozen profit scores against rebuilt new-cost eight-second outcomes."""
from common29 import *
from execution29 import resolve
from sklearn.metrics import average_precision_score


def main():
    freeze();books=joblib.load(ROOT/OLD['books_path'])
    template=pd.read_parquet(V20/'signals/stack_rules_positive_final.parquet')
    path=OUT/'labels/eight_second_final.parquet'
    if path.exists():labels=pd.read_parquet(path)
    else:
        rows=[]
        for sid,g in template.groupby('session_id',sort=False):
            arrays=book_arrays(books[sid])
            for r in g.itertuples(index=False):
                record=dict(ts_ns=int(r.ts_ns))
                for side in SIDES:
                    q=resolve(r,arrays,side,POLICIES['fixed8'])
                    record.update({f'net_{side}':q['net_cny']/TICK_VALUE,
                        f'filled_{side}':q['filled'],f'exit_ns_{side}':q['exit_ns']})
                rows.append(record)
        labels=pd.DataFrame(rows)
        for side in SIDES:labels[f'exit_ns_{side}']=pd.array([r[f'exit_ns_{side}'] for r in rows],dtype='Int64')
        labels=labels.set_index('ts_ns').loc[template.ts_ns].reset_index()
        labels.to_parquet(path,index=False)
    assert np.array_equal(labels.ts_ns,template.ts_ns)
    valid=eligible(template).to_numpy()&np.isfinite(labels[['net_long','net_short']]).all(axis=1).to_numpy()
    y=labels[['net_long','net_short']].to_numpy()[valid];records=[]
    frame=pd.read_parquet(WORKSPACE/'04_实验结果/v18_规则模型融合/模型输入.parquet').set_index('ts_ns').loc[template.ts_ns]
    for name in ['cat','gru','stack_rules']:
        s=pd.read_parquet(V20/'signals'/f'{name}_positive_final.parquet').set_index('ts_ns').loc[template.ts_ns]
        pred=s[['pred_long','pred_short']].to_numpy()[valid]
        if name=='stack_rules':
            p=pd.read_parquet(WORKSPACE/'04_实验结果/v18_规则模型融合/predictions/stack_rules_take2_final.parquet').set_index('ts_ns').loc[template.ts_ns]
            event=p[['event_long','event_short']].to_numpy()[valid]
        else:event=frame[[f'{name}_p_long',f'{name}_p_short']].to_numpy()[valid]*frame[f'{name}_p_fill'].to_numpy()[valid,None]
        truth=(y>0).ravel()
        records.append(dict(model=name,samples=int(valid.sum()),label='new_cost_8s_TP2_SL10',training='frozen_old_cost_no_retraining',
            profit_rate=float(truth.mean()),event_ap=float(average_precision_score(truth,event.ravel())),
            net_ap=float(average_precision_score(truth,pred.ravel())),net_rmse=float(np.sqrt(np.mean((pred-y)**2)))))
    csv(OUT/'新成本标签下原模型评分.csv',pd.DataFrame(records))
    dump(OUT/'label_score_provenance.json',dict(label_file=str(path.relative_to(WORKSPACE)),label_hash=digest(path),
        rows=len(labels),eligible_measurable=int(valid.sum()),costs=asdict(COST),newly_trained_models=0))
    print(pd.DataFrame(records).to_string(index=False),flush=True)


if __name__=='__main__':main()
