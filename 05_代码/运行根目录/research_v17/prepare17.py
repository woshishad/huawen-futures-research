"""Align audited strict-eight-second opportunity labels to frozen causal factors."""

from common17 import *
from dataclasses import asdict


def plan():
    for p in (OUT, DOC, LOG):
        p.mkdir(parents=True, exist_ok=True)
    names = ["output_v10_opportunities/全部有效快照审计.parquet", "output_v15/factors.npy",
             "output_v15/metadata.parquet", "output_v15/prepared.json", "output_v11/stage4/labels_take2_stop10.parquet"]
    p = OUT / "plan.json"
    if p.exists():
        result = read(p)
        for name, h in result["inputs"].items():
            assert digest(ROOT/name) == h, name
        return result
    result = dict(version="v17", objective="八秒盈利点的事前因子画像与后续日期富集复核",
         main_label="entry_allowed AND max executable quote net within decision+8 seconds > 0; hindsight opportunity, not achieved PNL",
         sensitivity_label="entry+8 seconds", discovery_days=DISCOVERY, check_days=CHECK,
         features=FEATURES, episode="same session/side, adjacent positive timestamps gap<=8 seconds; earliest point representative",
         matching="same day/session; within +/-300s; exact spread and discovery-fitted 10s volatility quintile; 3 negative controls, >=8s apart, >8s from any same-side positive",
         ranking="discovery matched rank effect, direction consistency >=3/4 days; at least 20 matched episodes; abs pooled effect>=0.08",
         select="up to 8 per side, abs discovery Spearman correlation<0.9; thresholds at discovery q90 or q10; top2 conjunction diagnostic",
         validation="all known-eligible factor-complete decisions; no future fill filter for signals; validation ranks descriptive only",
         resources=dict(cpu_workers=2, blas_threads=4), fees=asdict(FEES), execution=asdict(EX), independent_unseen=False,
         inputs={name:digest(ROOT/name) for name in names},
         protected={"04_实验结果/v16/本轮最终清单.json":digest(WORKSPACE/"04_实验结果/v16/本轮最终清单.json")},
         code={str(p.relative_to(ROOT)):digest(p) for p in SOURCE.glob("*.py")})
    dump(p, result)
    return result


def episodes(d, side):
    positive = d[f"opportunity_{side}"].to_numpy(bool)
    selected = d.loc[positive, ["ts_ns", "session_id"]]
    groups = ((selected.session_id != selected.session_id.shift()) | (selected.ts_ns.diff() > 8_000_000_000)).cumsum()
    ids = np.full(len(d), -1, np.int64)
    ids[selected.index] = groups.to_numpy(np.int64)
    first = np.zeros(len(d), bool)
    first[selected.groupby(groups, sort=False).head(1).index] = True
    return ids, first


def prepare():
    plan()
    b = load_builder()
    audit = pd.read_parquet(ROOT / "output_v10_opportunities/全部有效快照审计.parquet")
    a = audit.set_index("ts_ns").loc[b.times].reset_index()
    d = b.data.copy()
    d["factor_row"] = np.arange(len(d))
    assert len(FEATURES) == 438
    np.testing.assert_allclose(d.spread, a.spread, atol=1e-6)
    session_end = audit.groupby("session_id").ts_ns.max()
    observed_to = d.session_id.map(session_end).to_numpy(np.int64)
    d["known_eligible"] = a.known_eligible.to_numpy(bool)
    d["entry_allowed"] = a.entry_allowed.to_numpy(bool)
    d["entry_ns"] = a.entry_ns.array
    d["label_resolved"] = (~d.entry_allowed | (np.isfinite(a[["decision8_long", "decision8_short"]]).all(axis=1).to_numpy()
                                              & (observed_to >= b.times+8_000_000_000)))
    d["hold8_resolved"] = (~d.entry_allowed | (np.isfinite(a[["hold8_long", "hold8_short"]]).all(axis=1).to_numpy()
                                             & (observed_to >= a.entry_ns.fillna(0).to_numpy(np.int64)+8_000_000_000)))
    for side in SIDES:
        d[f"best_net_{side}"] = a[f"decision8_{side}"].to_numpy()
        d[f"hold8_net_{side}"] = a[f"hold8_{side}"].to_numpy()
        d[f"best_exit_ns_{side}"] = a[f"decision8_exit_ns_{side}"].array
        d[f"opportunity_{side}"] = d.entry_allowed & d.label_resolved & a[f"decision8_{side}"].gt(0).to_numpy()
        d[f"hold8_opportunity_{side}"] = d.entry_allowed & d.hold8_resolved & a[f"hold8_{side}"].gt(0).to_numpy()
    d = d[d.known_eligible].reset_index(drop=True)
    d["volatility"] = np.asarray(b.values[d.factor_row, FEATURES.index("realized_vol_10s")])
    discovery = d.trade_date.isin(DISCOVERY)
    bins = np.unique(np.quantile(d.loc[discovery, "volatility"], [.2, .4, .6, .8]))
    d["vol_bin"] = np.searchsorted(bins, d.volatility, side="right")
    d["spread_bin"] = np.rint(d.spread).astype(int)
    for side in SIDES:
        ids, first = episodes(d, side)
        d[f"episode_{side}"], d[f"episode_first_{side}"] = ids, first
    d.to_parquet(OUT / "机会画像样本.parquet", index=False)
    positives = d[d.opportunity_long | d.opportunity_short].copy()
    positives["北京时间"] = pd.to_datetime(positives.ts_ns, unit="ns", utc=True).dt.tz_convert("Asia/Shanghai").astype(str)
    positives.to_parquet(OUT / "盈利时点与标签.parquet", index=False)
    for name in ("ts_ns", "entry_ns", "best_exit_ns_long", "best_exit_ns_short"):
        positives[name] = positives[name].astype("Int64").astype(str)
    csv(OUT / "盈利时点中文明细.csv", positives)
    summary = []
    for day, g in d.groupby("trade_date", sort=True):
        for side in SIDES:
            summary.append(dict(date=day, side=side, known_eligible=len(g), resolved=int(g.label_resolved.sum()),
                                entry_allowed=int(g.entry_allowed.sum()), unknown=int((~g.label_resolved).sum()),
                                profit_points=int(g[f"opportunity_{side}"].sum()),
                                profit_episodes=int(g[f"episode_first_{side}"].sum()),
                                hold8_points=int(g[f"hold8_opportunity_{side}"].sum())))
    csv(OUT / "逐日机会与覆盖.csv", pd.DataFrame(summary))
    dump(OUT / "prepared.json", dict(rows=len(d), factor_rows=len(b.data), features=len(FEATURES),
         volatility_bins=bins.tolist(), discovery_vol_fit_last_ns=int(d.loc[discovery, "ts_ns"].max()),
         profit_unique=int((d.opportunity_long | d.opportunity_short).sum()),
         profit_long=int(d.opportunity_long.sum()), profit_short=int(d.opportunity_short.sum()),
         unknown_labels=int((~d.label_resolved).sum()), independent_unseen=False))
    print(read(OUT / "prepared.json"), flush=True)


if __name__ == "__main__":
    prepare()
