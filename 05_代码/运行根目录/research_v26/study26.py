"""Describe changes at frozen entry signals without selecting new thresholds."""
from common26 import *
from evaluate26 import forecast


def main():
    selection=read(OUT/'model_selection.json')
    ids=sorted({r['id'] for r in selection['roles'].values()})
    source=pd.read_parquet(SIGNALS/'signals/stack_rules_positive_final.parquet')
    known=eligible(source)&source[['pred_long','pred_short']].max(axis=1).gt(0)
    entry_rows=source.loc[known].copy()
    labels=pd.read_parquet(PRIOR/'方向振幅标签.parquet').set_index('ts_ns')
    result=[]
    for mid in ids:
        f=forecast(mid,'final').set_index('ts_ns').loc[entry_rows.ts_ns]
        for i,r in enumerate(entry_rows.itertuples(index=False)):
            is_long=r.pred_long>=r.pred_short
            pred=f.iloc[i]
            prob=float(pred.p_up if is_long else pred.p_down)
            lab=labels.loc[r.ts_ns]
            result.append(dict(model=mid,ts_ns=int(r.ts_ns),trade_date=r.trade_date,
                time=str(pd.Timestamp(r.ts_ns,unit='ns',tz='UTC').tz_convert('Asia/Shanghai')),
                side='long' if is_long else 'short',net_score=max(r.pred_long,r.pred_short),
                direction_probability=prob,passes_direction=prob>.5,label_resolved=bool(lab.resolved),
                direction_correct=bool(lab.direction==(2 if is_long else 0)) if lab.resolved else None,
                predicted_range8=float(pred.predicted_range8),past_range8=float(pred.past_range8)))
    csv(OUT/'entry_direction_diagnostics.csv',pd.DataFrame(result))
    compares=[]
    for mid in ids:
        for variant in VARIANTS:
            old=pd.read_csv(OUT/'trades'/f'base_n250_{variant}_final_base.csv')
            new=pd.read_csv(OUT/'trades'/f'{mid}_{variant}_final_base.csv')
            columns=['decision_ns','entry_ns','exit_ns','direction','entry_price','exit_price','net_cny']
            same=old[columns].equals(new[columns])
            compares.append(dict(model=mid,variant=variant,identical_trades=same,
                new_entries=len(set(new.decision_ns)-set(old.decision_ns)),
                removed_entries=len(set(old.decision_ns)-set(new.decision_ns)),
                baseline_net=float(old.net_cny.sum()),new_net=float(new.net_cny.sum())))
    csv(OUT/'same_trade_comparison.csv',pd.DataFrame(compares))
    print(pd.DataFrame(compares).to_string(index=False),flush=True)


if __name__=='__main__':main()
