"""Read-only fitted-model diagnostics; no tuning or strategy selection."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research_v18"))
from common18 import *
from model18 import weights
from sklearn.metrics import average_precision_score

DEST = WORKSPACE / "04_实验结果/v18_改进诊断"


def episode_count(frame, mask):
    points = frame.loc[np.asarray(mask, bool), ["session_id", "ts_ns"]]
    if not len(points):
        return 0
    return int(((points.session_id != points.session_id.shift()) | (points.ts_ns.diff() > 8_000_000_000)).sum())


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    manifest = BASE.parent / "v18_规则模型融合/本轮最终清单.json"
    protected_hash = digest(manifest)
    for name, expected in read(manifest).items():
        assert digest(WORKSPACE / name) == expected, name
    frame = load_frame()
    op = pd.read_parquet(OUT / "机会标签.parquet")
    tables = {name: [] for name in ("系数与跨日贡献", "信号支持范围", "标签嵌套检查", "训练盈利片段", "按日常量输入", "高概率校准", "窗口最优与实际退出", "重复输入", "基模型校准跨日")}
    base_fields = [f"{b}_{f}" for b in ("cat", "gru") for f in BASE_FIELDS]
    for j, first in enumerate(base_fields):
        for second in base_fields[j+1:]:
            if np.array_equal(frame[first], frame[second]):
                tables["重复输入"].append(dict(first=first, second=second, rows=len(frame)))
    for base in ("cat_s8", "gru_60s"):
        for phase in (*DATES[2:4], "final"):
            raw = pd.read_parquet(BASE / "predictions" / f"{base}_{phase}.parquet")
            adjusted = pd.read_parquet(BASE / "adjusted" / f"{base}_{phase}.parquet")
            cal = joblib.load(BASE / "calibration" / f"{base}_{phase}.joblib")
            for side in SIDES:
                col = f"p_{side}"
                calibrator = cal["models"].get(col) if cal else None
                tables["基模型校准跨日"].append(dict(base=base, phase=phase, side=side,
                    calibrated=calibrator is not None,
                    slope=float(calibrator.coef_[0, 0]) if calibrator is not None else 1.,
                    intercept=float(calibrator.intercept_[0]) if calibrator is not None else 0.,
                    raw_max=float(raw[col].max()), adjusted_max=float(adjusted[col].max()),
                    raw_p99=float(raw[col].quantile(.99)), adjusted_p99=float(adjusted[col].quantile(.99))))
    for field in [f"{b}_{f}" for b in ("cat", "gru") for f in BASE_FIELDS]:
        for day, g in frame.groupby("trade_date", sort=True):
            x = g[field]
            tables["按日常量输入"].append(dict(feature=field, date=day, unique=x.nunique(), min=float(x.min()),
                                                max=float(x.max()), median=float(x.median())))
    for policy in POLICIES:
        labels = labels_for(policy)
        for day in DATES[2:]:
            known = frame.trade_date.eq(day) & eligible(frame) & op.label_resolved & np.isfinite(labels[["net_long", "net_short"]]).all(axis=1)
            for side in SIDES:
                opportunity = op[f"opportunity_{side}"]
                won = labels[f"net_{side}"].gt(0)
                tables["标签嵌套检查"].append(dict(policy=policy, date=day, side=side, samples=int(known.sum()),
                    opportunities=int((known & opportunity).sum()), actual_profit=int((known & won).sum()),
                    opportunity_and_profit=int((known & opportunity & won).sum()),
                    actual_profit_without_strict8=int((known & ~opportunity & won).sum()),
                    nonnested_exits_after8=int((known & ~opportunity & won & (labels[f"exit_{side}"] > frame.ts_ns+8_000_000_000)).sum()),
                    strict8_without_actual_profit=int((known & opportunity & ~won).sum())))
        for name in ("stack_base", "stack_rules"):
            bundle = joblib.load(OUT / "models" / f"{name}_{policy}_final.joblib")
            train = bundle["training_rows"]
            test = np.flatnonzero(frame.trade_date.isin(DATES[4:]).to_numpy())
            raw_train = design(frame.iloc[train], MODELS[name]["rules"])
            raw_test = design(frame.iloc[test], MODELS[name]["rules"])
            ztrain = bundle["scaler"].transform(raw_train)
            ztest = bundle["scaler"].transform(raw_test)
            saved = pd.read_parquet(OUT / "predictions" / f"{name}_{policy}_final.parquet")
            np.testing.assert_array_equal(saved.ts_ns, frame.ts_ns.iloc[test])
            low, high = raw_train.min().to_numpy(), raw_train.max().to_numpy()
            variable = high-low > 1e-9
            outside = ((raw_test.to_numpy() < low) | (raw_test.to_numpy() > high)) & variable
            w = weights(frame.iloc[train])
            for side in SIDES:
                model = bundle["heads"][f"net_{side}"]
                contribution = ztest * model.coef_
                np.testing.assert_allclose(contribution.sum(axis=1)+model.intercept_, saved[f"pred_{side}"], atol=1e-10)
                net = labels[f"net_{side}"].iloc[test].to_numpy()
                valid = eligible(frame.iloc[test]).to_numpy() & np.isfinite(net)
                positive = valid & saved[f"pred_{side}"].gt(0).to_numpy()
                train_y = labels[f"net_{side}"].iloc[train].to_numpy()
                tables["训练盈利片段"].append(dict(model=name, policy=policy, side=side, training_rows=len(train),
                    positive_rows=int((train_y > 0).sum()), positive_episodes=episode_count(frame.iloc[train], train_y > 0),
                    dates=",".join(bundle["dates"])))
                # Input clipping is only a counterfactual explanation, not a retrained policy.
                clipped = np.clip(raw_test.to_numpy(), low, high)
                clipped_pred = model.predict(bundle["scaler"].transform(pd.DataFrame(clipped, columns=raw_test.columns)))
                for scope, mask in (("eligible", valid), ("positive_net", positive)):
                    tables["信号支持范围"].append(dict(model=name, policy=policy, side=side, scope=scope, samples=int(mask.sum()),
                        outside_training_range=int(outside[mask].any(axis=1).sum()),
                        mean_prediction=float(saved.loc[mask, f"pred_{side}"].mean()),
                        mean_actual=float(net[mask].mean()) if mask.any() else None,
                        clipped_positive_count=int((clipped_pred[mask] > 0).sum()),
                        max_absolute_z=float(abs(ztest[mask][:, variable]).max()) if mask.any() else None))
                selected_terms = contribution[positive]
                for j, feature in enumerate(raw_train.columns):
                    tables["系数与跨日贡献"].append(dict(model=name, policy=policy, side=side, feature=feature,
                        coefficient=float(model.coef_[j]), train_min=float(low[j]), train_max=float(high[j]),
                        final_min=float(raw_test.iloc[:, j].min()), final_max=float(raw_test.iloc[:, j].max()),
                        mean_all_term=float(contribution[valid, j].mean()),
                        mean_positive_term=float(selected_terms[:, j].mean()) if len(selected_terms) else None,
                        outside_on_positive=int(outside[positive, j].sum())))
                p = saved[f"event_{side}"].to_numpy()
                for lo, hi in ((0., .01), (.01, .05), (.05, .2), (.2, .5), (.5, 1.000001)):
                    mask = valid & (p >= lo) & (p < hi)
                    if mask.any():
                        tables["高概率校准"].append(dict(model=name, policy=policy, side=side, low=lo, high=hi,
                            samples=int(mask.sum()), expected_probability=float(p[mask].mean()),
                            observed_profit_rate=float((net[mask] > 0).mean()), mean_actual_net=float(net[mask].mean()),
                            episodes=episode_count(frame.iloc[test], mask)))
    strict = pd.read_parquet(PROFILE / "机会画像样本.parquet").set_index("ts_ns")
    aligned = strict.reindex(frame.ts_ns)
    for side in SIDES:
        mask = frame.trade_date.isin(DATES[4:]).to_numpy() & op[f"opportunity_{side}"].to_numpy(bool)
        y = aligned.loc[mask, f"best_net_{side}"]
        for threshold in (0., .2, 1., 2., 4.):
            tables["窗口最优与实际退出"].append(dict(side=side, best_net_more_than=threshold,
                opportunities=int((y > threshold+1e-8).sum()), total_opportunities=len(y)))
    for name, records in tables.items():
        csv(DEST / f"{name}.csv", pd.DataFrame(records))
    constant = pd.DataFrame(tables["按日常量输入"])
    constant_features = [name for name, group in constant.groupby("feature") if group.unique.eq(1).all()]
    dump(DEST / "summary.json", dict(role="post-hoc diagnostic only; no trained model or new backtest", constant_by_day_features=constant_features,
         protected_manifest=str(manifest.relative_to(WORKSPACE)), protected_manifest_hash=protected_hash,
         protected_files=len(read(manifest)), independent_unseen=False))
    assert digest(manifest) == protected_hash
    for name, expected in read(manifest).items():
        assert digest(WORKSPACE / name) == expected
    print("CONSTANT BY DAY", constant_features, flush=True)
    print(pd.DataFrame(tables["信号支持范围"]).query("scope=='positive_net'").to_string(index=False), flush=True)
    print(pd.DataFrame(tables["标签嵌套检查"]).groupby(["policy", "side"])[["opportunities", "actual_profit", "actual_profit_without_strict8"]].sum().to_string(), flush=True)


if __name__ == "__main__":
    main()
