"""Matched episode contrasts and discovery-only factor selection."""

from common17 import *
from scipy.stats import rankdata
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from threadpoolctl import threadpool_limits


def matching(d, side):
    pairs = []
    for sid, g in d.groupby("session_id", sort=False):
        positive_times = g.loc[g[f"opportunity_{side}"], "ts_ns"].to_numpy(np.int64)
        if not len(positive_times):
            continue
        negative = g[g.label_resolved & ~g[f"opportunity_{side}"]].copy()
        t = negative.ts_ns.to_numpy(np.int64)
        k = np.searchsorted(positive_times, t)
        distance = np.minimum(abs(t-positive_times[np.clip(k, 0, len(positive_times)-1)]),
                              abs(t-positive_times[np.clip(k-1, 0, len(positive_times)-1)]))
        negative = negative.loc[distance > 8_000_000_000]
        for r in g[g[f"episode_first_{side}"]].itertuples():
            candidates = negative[(negative.spread_bin == r.spread_bin) & (negative.vol_bin == r.vol_bin)
                                  & (abs(negative.ts_ns-r.ts_ns) <= 300_000_000_000)]
            candidates = candidates.assign(distance=abs(candidates.ts_ns-r.ts_ns)).sort_values(["distance", "ts_ns"], kind="stable")
            chosen = []
            for c in candidates.itertuples():
                if all(abs(c.ts_ns-t) >= 8_000_000_000 for t in chosen):
                    chosen.append(c.ts_ns)
                    pairs.append(dict(side=side, date=r.trade_date, session=sid, episode=int(getattr(r, f"episode_{side}")),
                                      positive_row=r.Index, control_row=c.Index, positive_ns=r.ts_ns, control_ns=c.ts_ns,
                                      block=int(r.ts_ns // 300_000_000_000), spread=r.spread_bin, volatility_bin=r.vol_bin))
                    if len(chosen) == 3:
                        break
    return pd.DataFrame(pairs)


def feature_profiles(side):
    threadpool_limits(4)
    d, values = load()
    pairs = matching(d, side)
    pairs.to_parquet(OUT / f"匹配对照_{side}.parquet", index=False)
    records = []
    phases = [(day, d.trade_date.eq(day).to_numpy()) for day in DATES]
    phases += [("discovery", d.trade_date.isin(DISCOVERY).to_numpy()), ("check", d.trade_date.isin(CHECK).to_numpy())]
    for phase, phase_mask in phases:
        mask = phase_mask & d.label_resolved.to_numpy()
        rows = np.flatnonzero(mask)
        x = np.asarray(values[d.factor_row.iloc[rows]], np.float64)
        y = d[f"opportunity_{side}"].iloc[rows].to_numpy(bool)
        npos, nneg = int(y.sum()), int((~y).sum())
        ranks = rankdata(x, method="average", axis=0)
        auc = (ranks[y].sum(axis=0)-npos*(npos+1)/2)/(npos*nneg) if npos and nneg else np.full(len(FEATURES), .5)
        del ranks
        qpos = np.quantile(x[y], [.25, .5, .75], axis=0) if npos else np.full((3, len(FEATURES)), np.nan)
        qneg = np.quantile(x[~y], [.25, .5, .75], axis=0)
        p = pairs[pairs.date.isin(d.loc[phase_mask, "trade_date"].unique())]
        xp = np.asarray(values[d.factor_row.iloc[p.positive_row]], np.float64)
        xc = np.asarray(values[d.factor_row.iloc[p.control_row]], np.float64)
        comparisons = (xp > xc).astype(float) - (xp < xc).astype(float)
        per_episode = pd.DataFrame(comparisons, columns=FEATURES).groupby(p.episode.to_numpy()).mean()
        effect = per_episode.mean().to_numpy() if len(p) else np.full(len(FEATURES), np.nan)
        for j, factor in enumerate(FEATURES):
            records.append(dict(side=side, phase=phase, factor=factor, points=len(rows), positives=npos,
                                auc=float(auc[j]), raw_rank_effect=float(2*auc[j]-1),
                                positive_q25=float(qpos[0,j]), positive_median=float(qpos[1,j]), positive_q75=float(qpos[2,j]),
                                negative_q25=float(qneg[0,j]), negative_median=float(qneg[1,j]), negative_q75=float(qneg[2,j]),
                                matched_episodes=len(per_episode), matched_pairs=len(p), matched_rank_effect=float(effect[j])))
        print(f"PROFILE {side} {phase}: positive={npos}, matched_episodes={len(per_episode)}", flush=True)
    frame = pd.DataFrame(records)
    csv(OUT / f"全部因子画像_{side}.csv", frame)
    return side


def select():
    d, values = load()
    descriptions = describe_factors()
    discovery_rows = d.loc[d.trade_date.isin(DISCOVERY), "factor_row"].to_numpy()
    # Sparse fixed time anchors for correlation only; no target enters sampling.
    sparse = d[d.trade_date.isin(DISCOVERY)].copy()
    sparse["bucket"] = sparse.ts_ns // 8_000_000_000
    sparse = sparse.drop_duplicates(["session_id", "bucket"])
    x = np.asarray(values[sparse.factor_row], np.float64)
    ranked = rankdata(x, method="average", axis=0)
    ranked -= ranked.mean(axis=0)
    norm = np.linalg.norm(ranked, axis=0)
    ranked = np.divide(ranked, norm, out=np.zeros_like(ranked), where=norm > 0)
    corr = ranked.T @ ranked
    selected, ranked_records = [], []
    for side in SIDES:
        profile = pd.read_csv(OUT / f"全部因子画像_{side}.csv")
        base = profile[profile.phase == "discovery"].copy().set_index("factor")
        daily = profile[profile.phase.isin(DISCOVERY)].pivot(index="factor", columns="phase", values="matched_rank_effect").reindex(FEATURES)
        base = base.reindex(FEATURES)
        sign = np.sign(base.matched_rank_effect.to_numpy())
        base["consistent_days"] = ((np.sign(daily.to_numpy()) == sign[:,None]) & (abs(daily.to_numpy()) >= .03)).sum(axis=1)
        base["direction"] = np.where(sign >= 0, "high", "low")
        base["robust_score"] = abs(base.matched_rank_effect) - .25*daily.std(axis=1)
        base["meaning"] = [descriptions.get(f, f) for f in FEATURES]
        ordered = base.sort_values(["robust_score", "factor"], ascending=[False, True]).reset_index()
        ranked_records += ordered.to_dict("records")
        chosen = []
        for r in ordered.itertuples(index=False):
            if r.consistent_days < 3 or r.matched_episodes < 20 or abs(r.matched_rank_effect) < .08:
                continue
            j = FEATURES.index(r.factor)
            if any(abs(corr[j,k]) >= .9 for k in chosen):
                continue
            q = .9 if r.direction == "high" else .1
            threshold = float(np.quantile(values[discovery_rows,j], q))
            selected.append(dict(side=side, factor=r.factor, direction=r.direction, threshold=threshold, quantile=q,
                                 discovery_effect=float(r.matched_rank_effect), consistent_days=int(r.consistent_days),
                                 robust_score=float(r.robust_score), meaning=r.meaning))
            chosen.append(j)
            if len(chosen) == 8:
                break
    dump(OUT / "冻结候选因子.json", dict(candidates=selected, discovery_days=DISCOVERY, check_days=CHECK,
          selection_uses_check=False, independent_unseen=False))
    csv(OUT / "发现期因子排序.csv", pd.DataFrame(ranked_records))
    csv(OUT / "候选因子说明.csv", pd.DataFrame(selected))
    print("FROZEN FACTORS", len(selected), flush=True)


def main():
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
        for future in as_completed([pool.submit(feature_profiles, side) for side in SIDES]):
            print("COMPLETE", future.result(), flush=True)
    select()


if __name__ == "__main__":
    main()
