"""Two times known total cost, preserving the audited v40 path windows."""
from common41 import *


def main():
    folders()
    meta=pd.read_parquet(V38/'metadata.parquet')
    labels=pd.read_parquet(V40/'labels.parquet')
    old=pd.read_parquet(V39/'labels.parquet')
    pd.testing.assert_frame_equal(labels[['ts_ns','trade_date','session_id']],meta[['ts_ns','trade_date','session_id']])
    # Auxiliary 60s volatility and delayed carry targets also consume future
    # data; use the latest completion across ALL heads for temporal purging.
    labels['last_ns']=np.maximum(labels.last_ns,old.last_ns)
    labels['known_total_cost_cny']=cost_cny(meta)
    labels['required_net_cny']=MULTIPLE*labels.known_total_cost_cny
    labels['direction10']=old.direction10
    for name in TARGETS[2:]:labels[name]=old[name]
    for side in ['long','short']:
        peak=labels[f'max_net_within10_{side}_cny'].to_numpy()
        labels[f'opportunity2c_{side}']=np.where(np.isfinite(peak),peak>=labels.required_net_cny,np.nan)
        labels[f'max_net_within10_{side}_bps']=peak/meta.notional_cny.to_numpy()*10000
    pair=labels[BINARY[:2]].to_numpy();known=np.isfinite(pair).all(1)
    labels[BINARY[2]]=np.where(known,np.max(pair,axis=1),np.nan)
    labels.to_parquet(OUT/'labels.parquet',index=False)
    rows=[]
    for day in ['all','final',*meta.trade_date.unique()]:
        mask=np.ones(len(meta),bool) if day=='all' else meta.trade_date.isin(FOLDS['final'][1] if day=='final' else [day])
        y=labels.loc[mask];valid=y[BINARY].notna().all(axis=1)
        rows.append(dict(day=day,total=len(y),valid=int(valid.sum()),unknown=int((~valid).sum()),
            old_any_positive=int(y.loc[valid,'opportunity10_either'].sum()),
            long_positive=int(y.loc[valid,BINARY[0]].sum()),short_positive=int(y.loc[valid,BINARY[1]].sum()),
            either_positive=int(y.loc[valid,BINARY[2]].sum()),either_rate=float(y.loc[valid,BINARY[2]].mean()),
            mean_required_net_cny=float(y.loc[valid,'required_net_cny'].mean())))
    csv(OUT/'label_rates.csv',pd.DataFrame(rows))
    dump(OUT/'labels_ready.json',dict(binary_targets=BINARY,labels_sha256=digest(OUT/'labels.parquet'),
         rows=len(labels),cost_definition='current spread*100 + open20 + close0 + slippage100',
         threshold='net >= 2*known_total_cost; no additional spread subtraction from net',
         source_hashes={str(p.relative_to(WORKSPACE)):digest(p) for p in [V40/'labels.parquet',V39/'labels.parquet',V38/'metadata.parquet']},
         label_end_covers_all_auxiliary_heads=True))
    print(pd.DataFrame(rows).to_string(index=False),flush=True)


if __name__=='__main__':main()
