"""独立核验时间边界、金额目标、预测复现及逐笔报价撮合，不重训树模型。"""

from common12 import *
from common11 import OLD
from models12 import predict, calibrate, train_weights, interval_uniqueness
from scipy.special import expit, logit
from dataclasses import replace
import gc


def average_precision(truth, score, weight=None):
    """按同分数整组累计，独立重算普通及金额加权AP。"""
    y = np.asarray(truth, bool).ravel()
    s = np.asarray(score, float).ravel()
    w = np.ones(len(y)) if weight is None else np.asarray(weight, float).ravel()
    keep = w > 0
    y, s, w = y[keep], s[keep], w[keep]
    order = np.argsort(-s, kind="stable")
    y, s, w = y[order], s[order], w[order]
    ends = np.r_[np.flatnonzero(np.diff(s) != 0), len(s)-1]
    tp, total = np.cumsum(w*y)[ends], np.cumsum(w)[ends]
    return float(np.sum(np.diff(np.r_[0., tp])*tp/total)/tp[-1]) if tp[-1] else 0.


def replay_one(row, quotes, side, ex=EX, extra_fee=0.):
    """从原始一档报价独立逐步执行，不读取标签和窗口极值。"""
    t = int(row.ts_ns)
    delay = int(ex.latency*1e9)
    times = quotes.ts_ns.to_numpy(np.int64)
    # 使用布尔筛选核对生产路径的二分查找；零延迟也不能复用决策旧报价。
    entry_candidates = np.flatnonzero(times >= t+delay) if delay else np.flatnonzero(times > t)
    known = row.spread <= ex.max_spread+1e-6 and int(row.close_ns)-t > 20*10**9
    timely = len(entry_candidates) and times[entry_candidates[0]] <= t+delay+int(ex.entry_timeout*1e9)
    occupied = int(times[entry_candidates[0]]) if timely else t+delay+int(ex.entry_timeout*1e9)
    result = dict(filled=False, occupied_ns=occupied, entry_state="timeout" if not timely else "cancelled")
    if not timely or not known:
        return result
    e = int(entry_candidates[0])
    bids = np.rint(quotes.bid_price1.to_numpy()/TICK).astype(np.int64)
    asks = np.rint(quotes.ask_price1.to_numpy()/TICK).astype(np.int64)
    if asks[e]-bids[e] > ex.max_spread or min(quotes.bid_volume1.iloc[e], quotes.ask_volume1.iloc[e]) < 1:
        return result
    sign = 1 if side == "long" else -1
    opening = asks[e]+ex.slip_ticks if sign == 1 else bids[e]-ex.slip_ticks
    open_fee, close_fee = FEES.round_trip(row.trade_date, row.trade_date)
    fee = open_fee+close_fee+extra_fee
    deadline, reason = t+8*10**9, "到期"
    observations = np.flatnonzero((times >= times[e]) & (times < deadline))
    for k in observations:
        mark = bids[k]-ex.slip_ticks if sign == 1 else asks[k]+ex.slip_ticks
        floating = sign*(mark-opening)-fee/TICK_VALUE
        if floating >= 2. or floating <= -10.:
            deadline, reason = int(times[k]), "止盈" if floating >= 2. else "止损"
            break
    exit_candidates = np.flatnonzero(times >= deadline+delay) if delay else np.flatnonzero(times > deadline)
    result.update(filled=True, entry_state="filled", entry_ns=int(times[e]), trigger_ns=deadline, reason=reason,
                  open_price=opening*TICK, fee=fee, open_fee=open_fee, close_fee=close_fee+extra_fee)
    if not len(exit_candidates):
        return dict(result, exit_ns=None, net=np.nan)
    x = int(exit_candidates[0])
    closing = bids[x]-ex.slip_ticks if sign == 1 else asks[x]+ex.slip_ticks
    path_quotes = bids[e:x+1]-ex.slip_ticks if sign == 1 else asks[e:x+1]+ex.slip_ticks
    path = np.r_[0., sign*(path_quotes-opening)*TICK_VALUE-fee]
    result.update(exit_ns=int(times[x]), close_price=closing*TICK,
                  net=sign*(closing-opening)*TICK_VALUE-fee,
                  path_min=float(path.min()), path_max=float(path.max()),
                  path_drawdown=float((np.maximum.accumulate(path)-path).max()))
    return result


def replay_strategy(scores, books, threshold=0., ex=EX, extra_fee=0.):
    """只按模型当前信号开仓，再独立执行持仓、冷却和日内风控。"""
    scores = scores.sort_values("ts_ns")
    candidates = scores[(scores[["pred_long", "pred_short"]].max(axis=1) > threshold) &
                        (scores.spread <= ex.max_spread+1e-6) & (scores.close_ns-scores.ts_ns > 20*10**9)]
    trades, occupied, pnl, counts, stopped = [], -1, {}, {}, set()
    audit = dict(signals=0, entry_timeout=0, entry_spread_cancel=0, late_exits=0, unresolved_positions=0, daily_blocks=0)
    for row in candidates.itertuples(index=False):
        t, day = int(row.ts_ns), row.trade_date
        if t <= occupied:
            continue
        if day in stopped or pnl.get(day, 0) <= -ex.daily_loss or counts.get(day, 0) >= ex.daily_limit:
            audit["daily_blocks"] += 1
            continue
        audit["signals"] += 1
        side = "long" if row.pred_long >= row.pred_short else "short"
        r = replay_one(row, books[row.session_id], side, ex, extra_fee)
        if not r["filled"]:
            audit["entry_timeout" if r["entry_state"] == "timeout" else "entry_spread_cancel"] += 1
            occupied = r["occupied_ns"]
            continue
        if r["exit_ns"] is None:
            audit["unresolved_positions"] += 1
            break
        if pnl.get(day, 0)+r["path_min"] <= -ex.daily_loss:
            stopped.add(day)
        late = r["exit_ns"]-r["trigger_ns"]-int(ex.latency*1e9) > 2*10**9
        audit["late_exits"] += int(late)
        trades.append(dict(trade_date=day, decision_ns=t, entry_ns=r["entry_ns"], exit_ns=r["exit_ns"],
                           direction=1 if side == "long" else -1, entry_price=r["open_price"], exit_price=r["close_price"],
                           net_cny=r["net"], fee_cny=r["fee"], exit_reason=r["reason"], path_min=r["path_min"],
                           path_max=r["path_max"], path_drawdown=r["path_drawdown"], late_exit=late,
                           holding_seconds=(r["exit_ns"]-r["entry_ns"])/1e9))
        pnl[day] = pnl.get(day, 0)+r["net"]
        counts[day] = counts.get(day, 0)+1
        occupied = r["exit_ns"]+int(ex.cooldown*1e9)
    return pd.DataFrame(trades), audit


def compare_trades(actual, expected):
    """空表仅检查数量；有成交必须逐列核实，避免零交易掩盖撮合问题。"""
    assert len(actual) == len(expected)
    if len(actual):
        pd.testing.assert_frame_equal(actual.reset_index(drop=True), expected[actual.columns].reset_index(drop=True),
                                      check_dtype=False, atol=1e-7, rtol=1e-10)


def check_labels(data, labels, books):
    """分时段覆盖盈利、止损、取消与尾部，独立核查两侧标签。"""
    indexed = labels.set_index("ts_ns")
    checked = 0
    for sid, group in data.groupby("session_id", sort=False):
        lab = indexed.loc[group.ts_ns]
        points = set(group.ts_ns.iloc[::max(1, len(group)//12)]) | set(group.ts_ns.tail(2))
        for side in SIDES:
            for ok in ((lab[f"net_{side}"] > 0), (lab[f"reason_{side}"] == "止损"), ~lab.filled):
                points.update(lab[ok].head(5).index)
        for row in group[group.ts_ns.isin(points)][META].itertuples(index=False):
            expected = indexed.loc[int(row.ts_ns)]
            for side in SIDES:
                r = replay_one(row, books[sid], side)
                assert r["filled"] == bool(expected.filled)
                assert r["entry_state"] == expected.entry_state
                assert r["occupied_ns"] == int(expected.occupied_ns)
                if r["filled"]:
                    assert r["entry_ns"] == int(expected.entry_ns)
                    assert r["trigger_ns"] == int(expected[f"trigger_{side}"])
                    assert r["reason"] == expected[f"reason_{side}"]
                    if r["exit_ns"] is None:
                        assert pd.isna(expected[f"exit_{side}"]) and np.isnan(expected[f"net_{side}"])
                    else:
                        assert r["exit_ns"] == int(expected[f"exit_{side}"])
                        np.testing.assert_allclose(r["net"], expected[f"net_{side}"]*TICK_VALUE, atol=1e-7)
                        for key, column in (("open_price", "open"), ("close_price", "close"),
                                            ("path_min", "min"), ("path_max", "max"), ("path_drawdown", "drawdown")):
                            np.testing.assert_allclose(r[key], expected[f"{column}_{side}"], atol=1e-7)
                else:
                    assert expected[f"net_{side}"] == 0 and pd.isna(expected[f"exit_{side}"])
                checked += 1
    return checked


def check_weights(data, labels, unique):
    """对完整训练期权重检查归一，并用局部区间暴力积分交叉验证唯一性。"""
    w = train_weights(data, labels, unique)
    sums = pd.Series(w, index=data.index).groupby(data.trade_date).sum().to_numpy()
    np.testing.assert_allclose(sums, np.full(len(sums), len(data)/len(sums)), rtol=1e-10)
    checked = 0
    if unique:
        for _, group in data.groupby("session_id", sort=False):
            starts = group.ts_ns.to_numpy(np.int64)
            ends = np.maximum(labels.loc[group.index, ["exit_long", "exit_short"]].max(axis=1).fillna(0).to_numpy(np.int64), starts+8*10**9)
            actual = interval_uniqueness(starts, ends)
            for i in sorted(set([0, len(starts)//2, len(starts)-1])):
                overlap = (starts < ends[i]) & (ends > starts[i])
                left, right = np.maximum(starts[overlap], starts[i]), np.minimum(ends[overlap], ends[i])
                edges = np.unique(np.r_[left, right])
                area = sum(int(b-a)/int(((left <= a) & (right >= b)).sum()) for a, b in zip(edges[:-1], edges[1:]))
                np.testing.assert_allclose(actual[i], area/int(ends[i]-starts[i]), atol=1e-10, rtol=1e-8)
                checked += 1
    return w, checked


def adjusted_independent(raw, cal, objective, amplitude):
    """直接按逻辑回归系数与金额恒等式重建，不调用生产合成函数。"""
    s = raw.copy()
    if cal is not None:
        assert max(cal["last_ns"], cal["last_exit_ns"]) < int(s.ts_ns.min())
        for name, model in cal["models"].items():
            if model is not None:
                assert model.coef_[0, 0] > 0
                s[name] = expit(logit(np.clip(raw[name], 1e-6, 1-1e-6))*model.coef_[0, 0]+model.intercept_[0])
        if amplitude:
            for name, ratio in cal["factors"].items():
                s[name] *= ratio
    for side in SIDES:
        s[f"event_{side}"] = s.p_fill*s[f"p_{side}"]
        if objective == "payoff":
            s[f"pred_{side}"] = s.p_fill*s[f"absolute_{side}"]*(2*s[f"utility_{side}"]-1)
        else:
            s[f"pred_{side}"] = s.p_fill*(s[f"p_{side}"]*(s[f"gain_{side}"]+s[f"loss_{side}"])-s[f"loss_{side}"])
    return s


def run():
    """训练结束后串行审计，避免审计与训练共同占满内存。"""
    assert read(OUT/"complete.json")["completed"]
    plan = read(OUT/"plan.json")
    for name, h in {**plan["inputs"], **plan["code"]}.items():
        assert digest(ROOT/name) == h, name
    data, labels = load_data(), load_labels()
    np.testing.assert_array_equal(data.ts_ns, labels.ts_ns)
    assert data.ts_ns.is_unique and data.ts_ns.is_monotonic_increasing
    books = joblib.load(ROOT/OLD["books_path"])
    label_checks = check_labels(data, labels, books)
    print(f"独立报价标签核验 {label_checks} 个方向样本", flush=True)
    boundaries, weight_checks, reproduced, calibrated_views = [], 0, 0, 0
    exits = labels[["exit_long", "exit_short"]].max(axis=1).fillna(0).to_numpy(np.int64)
    for config in plan["configs"]:
        history = []
        for days, valid, suffix in FOLDS:
            stem = f"{config['id']}_{suffix}"
            bundle = joblib.load(OUT/"models"/f"{stem}.joblib")
            checkpoint = read(OUT/"checkpoints"/f"{stem}.json")
            assert checkpoint["plan_hash"] == digest(OUT/"plan.json")
            for name, h in checkpoint["files"].items():
                assert digest(OUT/name) == h, name
            future = data[data.trade_date.isin(valid)]
            first = int(future.ts_ns.min())
            ok = data.trade_date.isin(days).to_numpy() & (data.spread <= EX.max_spread+1e-6).to_numpy()
            ok &= (data.close_ns-data.ts_ns > 20*10**9).to_numpy()
            ok &= np.isfinite(labels[["net_long", "net_short"]]).all(axis=1).to_numpy()
            ok &= (data.ts_ns.to_numpy()+10*10**9 < first) & (exits < first)
            train, lab = data[ok], labels[ok]
            assert bundle["days"] == days and len(train) == bundle["rows"]
            assert bundle["last_ns"] == int(train.ts_ns.max()) and bundle["last_exit_ns"] == int(exits[ok].max())
            assert max(bundle["last_ns"]+10*10**9, bundle["last_exit_ns"]) < first == bundle["next_ns"]
            pre = bundle["preprocess"]
            assert pre["features"] == [name for name in plan["features"] if train[name].std() > 1e-9]
            for key, expected in (("lower", -np.inf), ("upper", np.inf), ("mean", 0.), ("std", 1.)):
                np.testing.assert_array_equal(pre[key], np.full(len(pre["features"]), expected))
            w, n = check_weights(train, lab, config["unique"])
            weight_checks += n
            for key, expected in (("min", w.min()), ("max", w.max()), ("effective_n", w.sum()**2/(w@w))):
                np.testing.assert_allclose(bundle["weights"][key], expected, rtol=1e-10)
            stored = pd.read_parquet(OUT/"predictions"/f"{stem}.parquet")
            pd.testing.assert_frame_equal(predict(bundle, future), stored, atol=1e-10, rtol=1e-10)
            np.testing.assert_array_equal(stored.ts_ns, future.ts_ns)
            cal = joblib.load(OUT/"calibration"/f"{stem}.joblib")
            if history:
                # 重拟合的仅为历史校准器，用于核对样本边界与金额权重，不重训预测模型。
                rebuilt = calibrate(pd.concat(history, ignore_index=True), labels, config["objective"])
                assert rebuilt["last_ns"] == cal["last_ns"] and rebuilt["last_exit_ns"] == cal["last_exit_ns"]
                for name, factor in rebuilt["factors"].items():
                    np.testing.assert_allclose(factor, cal["factors"][name], atol=1e-12)
                for name, model in rebuilt["models"].items():
                    if model is None:
                        assert cal["models"][name] is None
                    else:
                        np.testing.assert_allclose(model.coef_, cal["models"][name].coef_, atol=1e-10)
                        np.testing.assert_allclose(model.intercept_, cal["models"][name].intercept_, atol=1e-10)
            else:
                assert cal is None
            for amplitude, view in ((False, "prob"), (True, "full")):
                expected = pd.read_parquet(OUT/"adjusted"/f"{config['id']}__{view}_{suffix}.parquet")
                pd.testing.assert_frame_equal(adjusted_independent(stored, cal, config["objective"], amplitude), expected,
                                              atol=1e-10, rtol=1e-10)
                calibrated_views += 1
            boundaries.append(dict(model=stem, train_rows=len(train), last_decision_ns=bundle["last_ns"],
                                   last_label_exit_ns=bundle["last_exit_ns"], first_prediction_ns=first))
            if suffix != "final":
                history.append(stored)
            reproduced += 1
            print(f"模型与校准复现 {reproduced}/20 {stem}", flush=True)
            del bundle, future, train, lab
            gc.collect()
    csv(OUT/"训练边界核验.csv", pd.DataFrame(boundaries))
    selection = read(OUT/"frozen_selection.json")
    metrics = pd.read_csv(OUT/"预测指标.csv")
    checks, actual_trades, ranking = 0, 0, []
    for choice in selection["choices"]:
        lifts = []
        for _, _, suffix in FOLDS:
            name = choice["model"]
            source, stem = (SOURCE, "cat_dense_extra12") if name == "v11_cat" else (ROOT/"output_v11/stage5", "tree_gru_half") if name == "v11_tree_gru" else (OUT, name)
            scores = pd.read_parquet(source/"adjusted"/f"{stem}_{suffix}.parquet")
            lab = labels.set_index("ts_ns").loc[scores.ts_ns]
            keep = eligible(scores).to_numpy() & np.isfinite(lab[["net_long", "net_short"]]).all(axis=1).to_numpy()
            y = lab[["net_long", "net_short"]].to_numpy(float)[keep]
            net = scores[["pred_long", "pred_short"]].to_numpy(float)[keep]
            event = scores[["event_long", "event_short"]].to_numpy(float)[keep]
            expected = metrics[(metrics.model == name) & (metrics.phase == suffix)].iloc[0]
            pa = average_precision(y > 0, net, abs(y))
            base = np.maximum(y, 0).sum()/abs(y).sum()
            for key, actual in (("event_ap", average_precision(y > 0, event)), ("net_ap", average_precision(y > 0, net)),
                                ("payoff_ap", pa), ("payoff_base", base), ("max_net", net.max())):
                np.testing.assert_allclose(actual, expected[key], atol=1e-12, rtol=1e-9)
            if suffix in DATES[2:4]:
                lifts.append(pa/base)
            replayed, audit = replay_strategy(scores, books, choice["threshold"])
            saved = pd.read_csv(OUT/"trades"/f"{name}_{suffix}.csv")
            compare_trades(replayed, saved)
            assert audit == read(OUT/"trades"/f"{name}_{suffix}.json")
            actual_trades += len(saved)
            checks += 1
        ranking.append(dict(model=name, selection_score=float(np.mean(lifts)-.25*np.std(lifts, ddof=1))))
    assert max(ranking, key=lambda r: r["selection_score"])["model"] == selection["candidate"]
    for r in ranking:
        saved = next(row for row in selection["rank"] if row["model"] == r["model"])
        np.testing.assert_allclose(r["selection_score"], saved["selection_score"], atol=1e-10)
    # 固定多空信号用于撮合测试，不能作为模型产生的盈利或交易结果。
    forced_count, stress = 0, []
    for side in SIDES:
        forced = data[META].copy()
        forced["pred_long"], forced["pred_short"] = (1., -1.) if side == "long" else (-1., 1.)
        expected, expected_audit = simulate(forced, labels)
        actual, audit = replay_strategy(forced, books)
        compare_trades(actual, expected)
        assert audit == expected_audit
        forced_count += len(actual)
        for title, ex, extra in (("基准", EX, 0.), ("延迟500ms", replace(EX, latency=.5), 0.),
                                 ("每边2跳", replace(EX, slip_ticks=2), 0.), ("往返额外40元", EX, 40.)):
            trades, detail = replay_strategy(forced, books, ex=ex, extra_fee=extra)
            stress.append(dict(信号="固定测试_"+side,场景=title,交易数=len(trades),净收益元=float(trades.net_cny.sum()) if len(trades) else 0.,
                               未知退出=detail["unresolved_positions"],仅执行测试=True))
    # 模型原信号不改；成本变化需重演触发及占仓，不能仅从旧损益扣常数。
    chosen = selection["candidate"]
    choice = next(x for x in selection["choices"] if x["model"] == chosen)
    source, stem = (SOURCE, "cat_dense_extra12") if chosen == "v11_cat" else (ROOT/"output_v11/stage5", "tree_gru_half") if chosen == "v11_tree_gru" else (OUT, chosen)
    scores = pd.read_parquet(source/"adjusted"/f"{stem}_final.parquet")
    for title, ex, extra in (("基准", EX, 0.), ("延迟500ms", replace(EX, latency=.5), 0.),
                             ("每边2跳", replace(EX, slip_ticks=2), 0.), ("往返额外40元", EX, 40.)):
        trades, detail = replay_strategy(scores, books, choice["threshold"], ex, extra)
        stress.append(dict(信号=chosen,场景=title,交易数=len(trades),净收益元=float(trades.net_cny.sum()) if len(trades) else 0.,
                           未知退出=detail["unresolved_positions"],仅执行测试=False))
    csv(OUT/"执行压力核验.csv", pd.DataFrame(stress))
    old_counts = {}
    for version in (9, 10):
        base = ROOT/f"output_v{version}"
        manifest = read(base/"output_manifest.json")
        for name, h in manifest.items():
            assert digest(base/name) == h, name
        old_counts[f"v{version}"] = len(manifest)
    manifest = read(ROOT/"output_v11/本轮最终清单.json")
    for name, h in manifest.items():
        assert digest(ROOT/name) == h, name
    old_counts["v11"] = len(manifest)
    for section in ("inputs", "code", "upstream_code"):
        for name, h in OLD[section].items():
            assert digest(ROOT/name) == h, name
    result = dict(status="通过",label_side_checks=label_checks,models_reproduced=reproduced,calibrated_views_reproduced=calibrated_views,
                  uniqueness_brute_checks=weight_checks,metric_and_strategy_checks=checks,actual_trades_checked=actual_trades,
                  forced_trades_crosschecked=forced_count,old_manifests=old_counts,independent_unseen=False,tree_training_performed=False,
                  no_trade_stress_is_not_profitability_evidence=actual_trades == 0)
    dump(OUT/"audit.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    run()
