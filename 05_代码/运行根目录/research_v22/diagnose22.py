"""Postfit gate bottlenecks and short-target/long-policy mismatch; no retuning."""

from common22 import *
from execution20 import outcomes
from audit20 import independent_one


def describe(f, lab, mask, phase, scope, domain, side):
    valid = mask & lab.resolved.to_numpy(bool)
    mean = f[f"mfe_mean_{side}"].to_numpy()
    upper = f[f"mfe_q80_{side}"].to_numpy()
    risk = f[f"mae_q80_{side}"].to_numpy()
    return dict(phase=phase, scope=scope, domain=domain, side=side, points=int(mask.sum()),
        resolved=int(valid.sum()), max_mean=float(mean[mask].max()) if mask.any() else None,
        max_q80=float(upper[mask].max()) if mask.any() else None,
        mean_positive=int((mask & (mean > 0)).sum()), upper_ge1=int((mask & (upper >= 1)).sum()),
        risk_le10=int((mask & (risk <= 10)).sum()), joint_upper_risk=int((mask & (upper >= 1) & (risk <= 10)).sum()),
        actual_positive=int((valid & lab[f"mfe_net_{side}"].gt(0).to_numpy()).sum()))


def main():
    labels = pd.read_parquet(OUT / "多空净空间标签.parquet").set_index("ts_ns")
    bottlenecks = []
    for phase in FOLDS:
        f = forecasts(phase)
        lab = labels.loc[f.ts_ns].reset_index()
        valid = eligible(f).to_numpy()
        for side, pcol in (("long", "p_up"), ("short", "p_down")):
            domains = {"all_eligible": valid, "direction_only": valid & f[pcol].gt(.5).to_numpy()}
            if phase != DATES[2]:
                for entry in ENTRIES:
                    original = pd.read_parquet(PRIOR20 / "signals" / f"{entry}_{phase}.parquet").set_index("ts_ns").loc[f.ts_ns]
                    chosen = original.pred_long.ge(original.pred_short).to_numpy() if side == "long" else original.pred_short.gt(original.pred_long).to_numpy()
                    candidates = valid & chosen & original[f"pred_{side}"].gt(0).to_numpy()
                    domains[f"{entry}_before_direction"] = candidates
                    domains[f"{entry}_after_direction"] = candidates & f[pcol].gt(.5).to_numpy()
            for scope in ([phase]+list(f.trade_date.unique()) if phase == "final" else [phase]):
                daymask = np.ones(len(f), bool) if scope == "final" else f.trade_date.eq(scope).to_numpy()
                for domain, mask in domains.items():
                    bottlenecks.append(describe(f, lab, mask & daymask, phase, scope, domain, side))
    csv(OUT / "开仓门槛瓶颈.csv", pd.DataFrame(bottlenecks))

    f = forecasts("final")
    lab = labels.loc[f.ts_ns].reset_index()
    valid = eligible(f).to_numpy() & lab.resolved.to_numpy(bool)
    # v20 cached outcomes cover candidate entries only, not the full metric domain.
    # Compute a dedicated postfit diagnostic on every resolved eligible point.
    cache = OUT / "诊断全域hold60.parquet"
    books = joblib.load(ROOT / OLD["books_path"])
    if not cache.exists():
        outcomes(f.loc[valid, META], books, POLICIES["hold60"]).to_parquet(cache, index=False)
    observed = pd.read_parquet(cache).set_index("ts_ns")
    np.testing.assert_array_equal(observed.index, f.loc[valid, "ts_ns"])
    point_checks = 0
    check_rows = f.loc[valid].iloc[np.unique(np.linspace(0, int(valid.sum())-1, 121).astype(int))]
    for row in check_rows.itertuples(index=False):
        saved = observed.loc[row.ts_ns]
        for side in SIDES:
            actual = independent_one(row, books[row.session_id], side, POLICIES["hold60"])
            assert actual["filled"] == saved[f"filled_{side}"]
            if actual["filled"]:
                for name in ("entry_ns", "exit_ns", "net_cny", "path_min"):
                    if name.endswith("_ns"):
                        assert int(actual[name]) == int(saved[f"{name}_{side}"])
                    else:
                        np.testing.assert_allclose(actual[name], saved[f"{name}_{side}"], atol=1e-7)
            point_checks += 1
    hypothetical = observed.reindex(f.ts_ns).reset_index()
    cross = []
    for scope in ["final"]+list(f.trade_date.unique()):
        for side in SIDES:
            mask = valid & (True if scope == "final" else f.trade_date.eq(scope).to_numpy())
            net = hypothetical[f"net_cny_{side}"].to_numpy()
            mask &= np.isfinite(net) & hypothetical[f"filled_{side}"].eq(True).to_numpy()
            short_ok = lab[f"mfe_net_{side}"].gt(0).to_numpy()
            for has8 in (False, True):
                for wins60 in (False, True):
                    m = mask & (short_ok == has8) & ((net > 0) == wins60)
                    cross.append(dict(scope=scope, side=side, positive_mfe8=has8, profit_policy60=wins60,
                        points=int(m.sum()), mean_net60=float(net[m].mean()) if m.any() else None))
    csv(OUT / "八秒空间与六十秒结果交叉.csv", pd.DataFrame(cross))
    winners = []
    f = f.set_index("ts_ns")
    for entry in ENTRIES:
        t = pd.read_csv(PRIOR21 / "trades" / f"{entry}_direction_hold60_final.csv")
        for r in t[t.net_cny.gt(0)].itertuples(index=False):
            side = "long" if r.direction == 1 else "short"
            forecast, actual = f.loc[r.decision_ns], labels.loc[r.decision_ns]
            winners.append(dict(entry=entry, side=side, date=r.trade_date, decision_ns=r.decision_ns,
                net60=r.net_cny, holding_seconds=r.holding_seconds, resolved8=bool(actual.resolved),
                actual_mfe8=actual[f"mfe_net_{side}"], actual_mae8=actual[f"mae_net_{side}"],
                predicted_mean=forecast[f"mfe_mean_{side}"], predicted_q80=forecast[f"mfe_q80_{side}"],
                predicted_risk=forecast[f"mae_q80_{side}"]))
    csv(OUT / "原长持仓盈利点检查.csv", pd.DataFrame(winners))
    dump(OUT / "期限诊断核验.json", dict(passed=True, diagnostic_points=int(valid.sum()),
        independent_side_checks=point_checks, postfit_only=True,
        files={name: digest(OUT / name) for name in ("诊断全域hold60.parquet", "开仓门槛瓶颈.csv",
            "八秒空间与六十秒结果交叉.csv", "原长持仓盈利点检查.csv")}))
    print(pd.DataFrame(bottlenecks).query("scope=='final' and domain in ['all_eligible','direction_only']").to_string(index=False), flush=True)
    print(pd.DataFrame(cross).query("scope=='final'").to_string(index=False), flush=True)
    print(pd.DataFrame(winners).query("entry=='stack_rules_positive'").to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
