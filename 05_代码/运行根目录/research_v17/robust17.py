"""Post-selection sensitivity; never changes frozen factors or thresholds."""

from common17 import *


def past_matching(d, side):
    result = []
    for sid,g in d.groupby("session_id",sort=False):
        profit_times = g.loc[g[f"opportunity_{side}"],"ts_ns"].to_numpy(np.int64)
        if not len(profit_times):
            continue
        negative = g[g.label_resolved & ~g[f"opportunity_{side}"]].copy()
        t = negative.ts_ns.to_numpy(np.int64)
        ix = np.searchsorted(profit_times,t)
        distance = np.minimum(abs(t-profit_times[np.clip(ix,0,len(profit_times)-1)]),abs(t-profit_times[np.clip(ix-1,0,len(profit_times)-1)]))
        negative = negative.loc[distance>8_000_000_000]
        for r in g[g[f"episode_first_{side}"]].itertuples():
            candidates = negative[(negative.spread_bin==r.spread_bin)&(negative.vol_bin==r.vol_bin)&
                                  (negative.ts_ns<r.ts_ns-8_000_000_000)&(negative.ts_ns>=r.ts_ns-300_000_000_000)].sort_values("ts_ns",ascending=False)
            chosen=[]
            for c in candidates.itertuples():
                if all(abs(c.ts_ns-t)>=8_000_000_000 for t in chosen):
                    chosen.append(c.ts_ns)
                    result.append(dict(side=side,date=r.trade_date,episode=int(getattr(r,f"episode_{side}")),positive_row=r.Index,control_row=c.Index,
                                       positive_ns=r.ts_ns,control_ns=c.ts_ns))
                    if len(chosen)==3:
                        break
    return pd.DataFrame(result)


def main():
    d,values=load()
    candidates=read(OUT/"冻结候选因子.json")["candidates"]
    records=[]
    all_records=[]
    for side in SIDES:
        pairs=past_matching(d,side)
        pairs.to_parquet(OUT/f"仅事件前匹配_{side}.parquet",index=False)
        assert (pairs.control_ns<pairs.positive_ns-8_000_000_000).all()
        for phase,dates in [(day,[day]) for day in DATES]+[("discovery",DISCOVERY),("check",CHECK)]:
            p=pairs[pairs.date.isin(dates)]
            xp=values[d.factor_row.iloc[p.positive_row]]
            xc=values[d.factor_row.iloc[p.control_row]]
            delta=(xp>xc).astype(float)-(xp<xc).astype(float)
            effect=pd.DataFrame(delta,columns=FEATURES).groupby(p.episode.to_numpy()).mean().mean()
            for factor,score in effect.items():
                all_records.append(dict(side=side,phase=phase,factor=factor,past_only_effect=float(score),matched_episodes=int(p.episode.nunique())))
        for c in [c for c in candidates if c["side"]==side]:
            j=FEATURES.index(c["factor"])
            for phase,dates in (("discovery",DISCOVERY),("check",CHECK)):
                p=pairs[pairs.date.isin(dates)]
                xp=values[d.factor_row.iloc[p.positive_row],j]
                xc=values[d.factor_row.iloc[p.control_row],j]
                delta=(xp>xc).astype(float)-(xp<xc).astype(float)
                ep=pd.Series(delta).groupby(p.episode.to_numpy()).mean()
                effect=float(ep.mean())
                records.append(dict(side=side,factor=c["factor"],phase=phase,matched_episodes=len(ep),past_only_effect=effect,
                                    same_direction=bool(np.sign(effect)==(1 if c["direction"]=="high" else -1)),meaning=c["meaning"]))
    csv(OUT/"仅事件前对照敏感性.csv",pd.DataFrame(records))
    csv(OUT/"全部因子仅事件前画像.csv",pd.DataFrame(all_records))
    # Entry feasibility and the alternative entry+8s horizon are outcome diagnostics, never signal filters.
    from check17 import rules,condition
    sensitivity=[]
    for rule in rules():
        pick=np.ones(len(d),bool)
        for c in rule["conditions"]:
            pick &= condition(values,d.factor_row.to_numpy(),c)
        for horizon in ("decision8","hold8"):
            resolved=d.label_resolved if horizon=="decision8" else d.hold8_resolved
            y=d[f"opportunity_{rule['side']}"] if horizon=="decision8" else d[f"hold8_opportunity_{rule['side']}"]
            for fill in (False,True):
                mask=d.trade_date.isin(CHECK)&resolved
                if fill:
                    mask &= d.entry_allowed
                selected=mask&pick
                baseline=float(y[mask].mean())
                rate=float(y[selected].mean()) if selected.any() else None
                sensitivity.append(dict(rule=rule["id"],horizon=horizon,filled_only=fill,samples=int(mask.sum()),selected=int(selected.sum()),
                                        opportunity_rate=rate,baseline=baseline,lift=rate/baseline if rate is not None and baseline else None))
    csv(OUT/"期限与成交口径敏感性.csv",pd.DataFrame(sensitivity))
    dump(OUT/"robustness_note.json",dict(role="post-selection sensitivity; no candidate or threshold changes",frozen_selection_hash=digest(OUT/"冻结候选因子.json")))
    print(pd.DataFrame(records).query("phase=='check'").to_string(index=False),flush=True)


if __name__=="__main__":
    main()
