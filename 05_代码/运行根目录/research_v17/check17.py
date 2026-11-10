"""Check discovery-selected factor conditions on later dates and real exits."""

from common17 import *
from scipy.stats import rankdata


def condition(values, rows, rule):
    x = values[rows, FEATURES.index(rule["factor"])]
    return x >= rule["threshold"] if rule["direction"] == "high" else x <= rule["threshold"]


def rules():
    selected = read(OUT / "冻结候选因子.json")["candidates"]
    result = []
    for i, c in enumerate(selected):
        result.append(dict(id=f"{c['side']}_{i:02d}", side=c["side"], conditions=[c]))
    for side in SIDES:
        first = [c for c in selected if c["side"] == side][:2]
        if len(first) == 2:
            result.append(dict(id=f"{side}_top2_and", side=side, conditions=first))
    return result


def matched_intervals(d, values):
    rng = np.random.default_rng(SEED)
    records = []
    for candidate in read(OUT / "冻结候选因子.json")["candidates"]:
        side, factor = candidate["side"], candidate["factor"]
        pairs = pd.read_parquet(OUT / f"匹配对照_{side}.parquet")
        j = FEATURES.index(factor)
        for phase, dates in (("discovery", DISCOVERY), ("check", CHECK)):
            p = pairs[pairs.date.isin(dates)].copy()
            xp = values[d.factor_row.iloc[p.positive_row], j]
            xc = values[d.factor_row.iloc[p.control_row], j]
            p["effect"] = (xp > xc).astype(float) - (xp < xc).astype(float)
            episode = p.groupby(["date", "session", "block", "episode"], sort=True).effect.mean().reset_index()
            effect = float(episode.effect.mean())
            grouped = episode.groupby(["date", "session", "block"]).effect.agg(["sum", "count"]).reset_index()
            boot = []
            for _ in range(1000):
                chosen = rng.integers(0, len(grouped), len(grouped))
                boot.append(float(grouped["sum"].to_numpy()[chosen].sum()/grouped["count"].to_numpy()[chosen].sum()))
            records.append(dict(side=side, factor=factor, phase=phase, direction=candidate["direction"],
                                matched_effect=effect, matched_episodes=len(episode), time_blocks=len(grouped),
                                ci_low=float(np.quantile(boot, .025)), ci_high=float(np.quantile(boot, .975)),
                                same_direction=bool(np.sign(effect) == (1 if candidate["direction"] == "high" else -1)),
                                meaning=candidate["meaning"]))
    csv(OUT / "候选因子匹配效应复核.csv", pd.DataFrame(records))


def evaluate():
    d, values = load()
    selected = rules()
    dump(OUT / "规则条件.json", dict(rules=selected, actual_exit_policy="take2_stop10", role="diagnostic_only"))
    labels = pd.read_parquet(ROOT / "output_v11/stage4/labels_take2_stop10.parquet")
    indexed = labels.set_index("ts_ns")
    results, backtests = [], []
    for rule in selected:
        side = rule["side"]
        mask = np.ones(len(d), bool)
        for c in rule["conditions"]:
            mask &= condition(values, d.factor_row.to_numpy(), c)
        for phase, dates in [(day, [day]) for day in DATES] + [("discovery", DISCOVERY), ("check", CHECK)]:
            rows = d.trade_date.isin(dates).to_numpy() & d.label_resolved.to_numpy()
            picks = rows & mask
            y = d[f"opportunity_{side}"].to_numpy(bool)
            n, base_n = int(picks.sum()), int(rows.sum())
            hits, total = int((picks & y).sum()), int((rows & y).sum())
            base = total/base_n
            policy = indexed.loc[d.loc[picks, "ts_ns"], f"net_{side}"]
            groups_all = d.loc[rows & y, f"episode_{side}"].nunique()
            groups_hit = d.loc[picks & y, f"episode_{side}"].nunique()
            results.append(dict(rule=rule["id"], side=side, phase=phase, samples=base_n, opportunities=total,
                                selected=n, captured=hits, baseline=base, opportunity_rate=hits/n if n else None,
                                lift=(hits/n)/base if n and base else None, recall=hits/total if total else None,
                                episode_recall=groups_hit/groups_all if groups_all else None,
                                profit_episodes_captured=groups_hit, all_profit_episodes=groups_all,
                                mean_existing_policy_net=float(policy.mean()) if len(policy) else None))
        # Feature-based condition is observed at decision; no future fill/label mask here.
        current = d[d.trade_date.isin(CHECK)].copy()
        scores = current[META].copy()
        signal = mask[d.trade_date.isin(CHECK).to_numpy()]
        scores["pred_long"] = np.where(signal, 1., -1.) if side == "long" else -1.
        scores["pred_short"] = np.where(signal, 1., -1.) if side == "short" else -1.
        trades, audit = simulate(scores, labels, 0.)
        csv(OUT / f"交易_{rule['id']}.csv", trades)
        dump(OUT / f"交易_{rule['id']}.json", audit)
        backtests.append(dict(rule=rule["id"], side=side, approved=False, **statistics(trades, audit)))
    csv(OUT / "因子条件逐日富集.csv", pd.DataFrame(results))
    csv(OUT / "因子条件诊断回测.csv", pd.DataFrame(backtests))
    matched_intervals(d, values)
    dump(OUT / "check_complete.json", dict(completed=True, rules=len(selected), independent_unseen=False,
                                           purpose="opportunity profile; no production model or strategy replaced"))
    print(pd.DataFrame(results).query("phase=='check'")[["rule", "selected", "captured", "lift", "recall", "mean_existing_policy_net"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    evaluate()
