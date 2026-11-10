"""Independent score-gate checks and scalar bid/ask replay of every strategy."""

from common23 import *
from run23 import freeze
from audit20 import independent_replay


def main():
    plan = freeze()
    for name, h in read(OUT / "prepared.json")["files"].items():
        assert digest(OUT / name) == h
    books = joblib.load(ROOT / OLD["books_path"])
    references = {r["phase"]: r for r in read(OUT / "历史波动门槛.json")}
    gate_checks, replays, count = 0, 0, 0
    for phase in PHASES:
        f = forecasts21(phase)
        reference = forecasts21(DATES[2] if phase == DATES[3] else DATES[3])
        reference = reference[eligible(reference)].copy()
        reference["bucket"] = reference.ts_ns // 1_000_000_000
        reference = reference.drop_duplicates(["session_id", "bucket"])
        threshold = float(np.quantile(reference.predicted_range8, .75))
        assert reference.ts_ns.max() < f.ts_ns.min()
        np.testing.assert_allclose(threshold, references[phase]["threshold"])
        assert len(reference) == references[phase]["reference_rows"]
        for entry in ENTRIES:
            saved = pd.read_parquet(OUT / "signals" / f"{entry}_{phase}.parquet")
            np.testing.assert_array_equal(saved.ts_ns, f.ts_ns)
            source = None
            if entry == "legacy_rules_direction":
                source = pd.read_parquet(PRIOR20 / "signals" / f"stack_rules_positive_{phase}.parquet")
            elif entry in ("cat_rank99_direction", "gru_rank99_direction"):
                source = pd.read_parquet(PRIOR20 / "signals" / f"{entry.removesuffix('_direction')}_{phase}.parquet")
            for side, prob in (("long", "p_up"), ("short", "p_down")):
                expected = f[prob].to_numpy()-.5
                if source is not None:
                    chosen = source.pred_long.ge(source.pred_short).to_numpy() if side == "long" else source.pred_short.gt(source.pred_long).to_numpy()
                    expected = np.where(chosen & f[prob].gt(.5), source[f"pred_{side}"], -1.)
                if entry == "direction_vol_q75":
                    expected = np.where(f.predicted_range8.ge(threshold), expected, -1.)
                np.testing.assert_array_equal(saved[f"pred_{side}"], expected)
                gate_checks += len(saved)
            candidate = saved[eligible(saved) & saved[["pred_long", "pred_short"]].max(axis=1).gt(0)]
            for policy, settings in POLICIES.items():
                expected = pd.read_csv(OUT / "trades" / f"{entry}_{policy}_{phase}.csv")
                actual, audit = independent_replay(candidate, books, settings)
                assert len(actual) == len(expected)
                if len(actual):
                    pd.testing.assert_frame_equal(actual, expected[actual.columns], check_dtype=False, atol=1e-7, rtol=1e-12)
                    for field in ("entry_price", "exit_price"):
                        np.testing.assert_allclose(expected[field]/TICK, np.rint(expected[field]/TICK), atol=1e-8)
                    assert (expected.entry_ns >= expected.decision_ns+100_000_000).all()
                    assert (expected.exit_ns >= expected.trigger_ns+100_000_000).all()
                    assert (expected.decision_ns.iloc[1:].to_numpy() > expected.exit_ns.iloc[:-1].to_numpy()+2_000_000_000).all()
                    timed = expected[expected.exit_reason.eq("到期")]
                    assert (timed.trigger_ns == timed.decision_ns+int(settings["horizon"]*1e9)).all()
                assert audit == read(OUT / "trades" / f"{entry}_{policy}_{phase}.json")
                if policy == "hold60" and entry in ("legacy_rules_direction", "gru_rank99_direction"):
                    prior = "stack_rules_positive" if entry == "legacy_rules_direction" else "gru_rank99"
                    pd.testing.assert_frame_equal(expected, pd.read_csv(PRIOR21 / "trades" / f"{prior}_direction_hold60_{phase}.csv"))
                replays += 1
                count += len(expected)
        print("REPLAY", phase, replays, count, flush=True)
    for name, h in plan["protected"].items():
        assert digest(WORKSPACE / name) == h, name
    result = dict(passed=True, strategy_replays=replays, trades_replayed=count, signal_side_values_checked=gate_checks,
        protected_files=len(plan["protected"]), newly_trained_models=0, independent_unseen=False)
    dump(OUT / "audit.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
