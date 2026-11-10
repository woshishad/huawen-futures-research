"""Independently reconstruct strict-window quotes, controls, and rule execution."""

from common17 import *
from check17 import rules, condition
from audit12 import replay_strategy, compare_trades
from scipy.stats import mannwhitneyu


def quote_check(d, books):
    count = 0
    for sid, g in d.groupby("session_id", sort=False):
        quotes = books[sid]
        times = quotes.ts_ns.to_numpy(np.int64)
        bid = np.rint(quotes.bid_price1.to_numpy()/TICK)
        ask = np.rint(quotes.ask_price1.to_numpy()/TICK)
        samples = set(g[g.opportunity_long | g.opportunity_short].index)
        samples.update(g.iloc[np.unique(np.linspace(0, len(g)-1, 7).astype(int))].index)
        for r in g.loc[sorted(samples)].itertuples():
            entry = np.flatnonzero(times >= r.ts_ns+int(EX.latency*1e9))
            timely = len(entry) and times[entry[0]] <= r.ts_ns+int((EX.latency+EX.entry_timeout)*1e9)
            e = entry[0] if timely else None
            allowed = bool(timely and ask[e]-bid[e] <= EX.max_spread and
                           min(quotes.bid_volume1.iloc[e], quotes.ask_volume1.iloc[e]) >= 1)
            assert allowed == r.entry_allowed
            if allowed:
                ix = np.flatnonzero((times >= times[e]+int(EX.latency*1e9)) & (times > times[e]) & (times <= r.ts_ns+8_000_000_000))
                for sign, side in ((1,"long"),(-1,"short")):
                    if not len(ix):
                        assert not getattr(r, f"opportunity_{side}")
                        continue
                    net = ((bid[ix]-ask[e]) if sign == 1 else (bid[e]-ask[ix]))-2*EX.slip_ticks-sum(FEES.round_trip(r.trade_date,r.trade_date))/TICK_VALUE
                    np.testing.assert_allclose(net.max(), getattr(r, f"best_net_{side}"), atol=1e-10)
                    assert int(getattr(r, f"best_exit_ns_{side}")) == times[ix[net.argmax()]]
                    assert bool(net.max() > 0 and r.label_resolved) == getattr(r, f"opportunity_{side}")
            count += 1
    return count


def matching_check(d):
    count = 0
    for side in SIDES:
        pairs = pd.read_parquet(OUT/f"匹配对照_{side}.parquet")
        for r in pairs.itertuples(index=False):
            a,b = d.iloc[r.positive_row],d.iloc[r.control_row]
            assert a[f"episode_first_{side}"] and not b[f"opportunity_{side}"] and b.label_resolved
            assert a.trade_date == b.trade_date and a.session_id == b.session_id
            assert a.spread_bin == b.spread_bin and a.vol_bin == b.vol_bin
            assert abs(int(a.ts_ns)-int(b.ts_ns)) <= 300_000_000_000
            same = d[d.session_id.eq(a.session_id) & d[f"opportunity_{side}"]]
            assert (abs(same.ts_ns-int(b.ts_ns)) > 8_000_000_000).all()
            count += 1
    return count


def factor_check(d, values):
    selected = read(OUT/"冻结候选因子.json")["candidates"]
    count = 0
    for c in selected:
        side, factor = c["side"],c["factor"]
        j = FEATURES.index(factor)
        profile = pd.read_csv(OUT/f"全部因子画像_{side}.csv")
        pairs = pd.read_parquet(OUT/f"匹配对照_{side}.parquet")
        for phase, dates in (("discovery",DISCOVERY),("check",CHECK)):
            m = d.trade_date.isin(dates) & d.label_resolved
            x = values[d.loc[m,"factor_row"],j]
            y = d.loc[m,f"opportunity_{side}"].to_numpy(bool)
            auc = mannwhitneyu(x[y],x[~y],alternative="two-sided").statistic/(y.sum()*(~y).sum())
            row = profile[(profile.phase == phase) & (profile.factor == factor)].iloc[0]
            np.testing.assert_allclose(row.auc,auc,atol=1e-12)
            p = pairs[pairs.date.isin(dates)]
            per_episode = []
            for _, g in p.groupby("episode"):
                comparisons = []
                for r in g.itertuples():
                    a = float(values[int(d.factor_row.iloc[r.positive_row]),j])
                    b = float(values[int(d.factor_row.iloc[r.control_row]),j])
                    comparisons.append(1 if a>b else -1 if a<b else 0)
                per_episode.append(np.mean(comparisons))
            np.testing.assert_allclose(row.matched_rank_effect,np.mean(per_episode),atol=1e-12)
            if phase == "discovery":
                threshold = np.quantile(values[d.loc[d.trade_date.isin(dates),"factor_row"],j],c["quantile"])
                np.testing.assert_allclose(threshold,c["threshold"],atol=1e-12)
            count += 1
    return count


def main():
    plan = read(OUT/"plan.json")
    for name,h in {**plan["inputs"],**plan["code"]}.items():
        assert digest(ROOT/name) == h,name
    d, values = load()
    assert len(FEATURES) == 438 and not any(f.startswith(("future_","target_","net_")) for f in FEATURES)
    books = joblib.load(ROOT/OLD["books_path"])
    quotes = quote_check(d,books)
    print("QUOTES",quotes,flush=True)
    matched = matching_check(d)
    print("MATCHES",matched,flush=True)
    factors = factor_check(d,values)
    print("FACTORS",factors,flush=True)
    ntrades,nrules = 0,0
    result = pd.read_csv(OUT/"因子条件逐日富集.csv")
    for rule in rules():
        m = np.ones(len(d),bool)
        for c in rule["conditions"]:
            m &= condition(values,d.factor_row.to_numpy(),c)
        later = d.trade_date.isin(CHECK).to_numpy()
        s = d.loc[later,META].copy()
        signal = m[later]
        s["pred_long"] = np.where(signal,1.,-1.) if rule["side"] == "long" else -1.
        s["pred_short"] = np.where(signal,1.,-1.) if rule["side"] == "short" else -1.
        actual,audit = replay_strategy(s,books,0.)
        saved = pd.read_csv(OUT/f"交易_{rule['id']}.csv")
        compare_trades(actual,saved)
        assert audit == read(OUT/f"交易_{rule['id']}.json")
        row = result[(result.rule == rule["id"]) & (result.phase == "check")].iloc[0]
        eligible = later & d.label_resolved.to_numpy()
        assert row.selected == int((eligible&m).sum())
        assert row.captured == int((eligible&m&d[f"opportunity_{rule['side']}"].to_numpy()).sum())
        ntrades += len(actual);nrules += 1
    protected = 0
    for name,h in plan["protected"].items():
        assert digest(WORKSPACE/name) == h
        for old,expected in read(WORKSPACE/name).items():
            assert digest(WORKSPACE/old) == expected,old
            protected += 1
    dump(OUT/"audit.json",dict(status="通过",quote_points=quotes,matched_pairs=matched,factor_checks=factors,
         rule_backtests=nrules,rule_trades=ntrades,old_v16_files=protected,independent_unseen=False))
    print(read(OUT/"audit.json"),flush=True)


if __name__ == "__main__":
    main()
