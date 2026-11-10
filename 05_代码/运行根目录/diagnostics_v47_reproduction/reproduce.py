"""Read-only historical v29 reproduction and fixed v47 signal/executor attribution.

No training, parameter search, or promotion. All output goes to a new directory.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'research_v29'))
import common29 as old
import execution29 as exe29
import audit29 as ref29
import common27 as m27
import common18 as m18
import model18
sys.path.insert(0, str(ROOT / 'research_v47'))
import common47 as new
import execution47 as exe47

np, pd, joblib = old.np, old.pd, old.joblib
OUT = old.WORKSPACE / '04_实验结果/v47_历史盈利复现对照'
DATES3 = ['2026-06-22', '2026-06-23', '2026-06-24']
DATES2 = DATES3[1:]
MODEL = 'd5_lr030_n700'
SCENARIOS = {'base': 'base', 'slip1': 'extra_half_tick', 'latency500': 'latency500'}


def exact_trades(actual, expected):
    """Never compare nanosecond timestamps with a relative tolerance."""
    assert len(actual) == len(expected)
    for col in ['trade_date', 'session_id', 'decision_ns', 'entry_ns', 'exit_ns', 'direction']:
        np.testing.assert_array_equal(actual[col], expected[col], err_msg=col)
    for col in ['entry_price', 'exit_price', 'gross_cny', 'fee_cny', 'slippage_cny', 'net_cny']:
        np.testing.assert_allclose(actual[col], expected[col], rtol=0, atol=1e-7, err_msg=col)


def regenerate_old():
    """Reload direction and stacking models; reuse frozen Cat/GRU upstream features."""
    builder, lab, ready = m27.load_context()
    train, rows, boundary = m27.split_rows(builder, lab, ready, 'final')
    bundle = joblib.load(old.V27 / 'models/d5_lr030_final.joblib')
    np.testing.assert_array_equal(train, bundle['training_rows'])
    assert bundle['last_label_ns'] < boundary
    assert sorted(builder.data.trade_date.iloc[train].unique()) == old.DATES[:4]
    forecast = builder.data.iloc[rows][old.META].copy().reset_index(drop=True)
    forecast[m27.PROB] = bundle['model'].predict_proba(
        m27.feature_matrix(builder, lab, rows), ntree_end=700, thread_count=3)
    saved = pd.read_parquet(old.V27 / f'predictions/{MODEL}_final.parquet')
    np.testing.assert_array_equal(forecast.ts_ns, saved.ts_ns)
    np.testing.assert_allclose(forecast[m27.PROB], saved[m27.PROB], rtol=0, atol=1e-12)
    metric_rows = []
    for name, dates in [('historical_3days', DATES3), ('common_2days', DATES2)]:
        metric_rows.append(dict(model='v29_8s_direction', period=name,
                               **m27.metrics(forecast[forecast.trade_date.isin(dates)], lab, bundle['class_prior'])))

    frame = m18.load_frame()
    stack = joblib.load(m18.OUT / 'models/stack_rules_take2_final.joblib')
    assert stack['dates'] == ['2026-06-17', '2026-06-18']
    fusion = model18.infer(stack, frame[frame.trade_date.isin(DATES3)])
    saved_fusion = pd.read_parquet(old.V20 / 'signals/stack_rules_positive_final.parquet')
    pd.testing.assert_frame_equal(fusion[old.META + ['pred_long', 'pred_short']],
                                  saved_fusion, check_dtype=False, atol=1e-10, rtol=0)
    aligned = forecast.set_index('ts_ns').loc[fusion.ts_ns]
    signals = fusion[old.META + ['pred_long', 'pred_short']].copy()
    long_first = signals.pred_long.to_numpy() >= signals.pred_short.to_numpy()
    for side, probability, preferred in [('long', 'p_up', long_first), ('short', 'p_down', ~long_first)]:
        allowed = preferred & (aligned[probability].to_numpy() > .5)
        signals['pred_' + side] = np.where(allowed, signals['pred_' + side], -1.)
    cached = pd.read_parquet(old.OUT / f'signals/stack_rules_{MODEL}_direction_final.parquet')
    pd.testing.assert_frame_equal(signals, cached, check_dtype=False, rtol=0, atol=1e-10)
    signals.to_parquet(OUT / 'recomputed_old_signals.parquet', index=False)
    old.dump(OUT / 'model_reproduction.json', dict(
        direction_model=str(old.V27 / 'models/d5_lr030_final.joblib'),
        direction_rows=len(forecast), direction_fit_dates=old.DATES[:4],
        direction_700_tree_predictions_match=True, stacking_rows=len(fusion),
        stacking_fit_dates=stack['dates'], stacking_predictions_match=True,
        upstream_catboost_gru='Frozen upstream predictions in v18 model input reused, not retrained or rerun.',
        no_new_training=True, historical_reproduction_not_a_new_five_day_fit=True))
    del builder, frame
    return signals, forecast, fusion, metric_rows


def normal47(trades, orders):
    t = trades.copy()
    t['entry_price'] = t.entry_ticks * old.TICK
    t['exit_price'] = t.exit_ticks * old.TICK
    triggers = orders.loc[orders.kind.eq('exit_submit')].set_index('lot_id').ts_ns
    t['trigger_ns'] = t.lot_id.map(triggers).astype(np.int64)
    return t


def ledger(trades, books, dates, scenario):
    """Vectorized independent reconstruction on every quote, including flat periods."""
    slip = 1. if scenario == 'slip1' else .5
    delay = int((.5 if scenario == 'latency500' else .1) * 1e9)
    fixed = 20 + 200 * slip
    cash, peak, dd = 0., 0., 0.
    daily, curves = [], []
    fills = {}
    for t in trades.itertuples():
        for stamp, direction in [(t.entry_ns, t.direction), (t.exit_ns, -t.direction)]:
            key = (int(stamp), int(direction))
            fills[key] = fills.get(key, 0) + 1
    for day in dates:
        start, dp, ddd, count = cash, cash, 0., 0
        for sid, book in sorted(books.items(), key=lambda kv: int(kv[1].ts_ns.iloc[0])):
            if not sid.startswith(day):
                continue
            qt, bid, ask, bv, av = old.book_arrays(book)
            equity = np.full(len(qt), cash)
            account = np.full(len(qt), cash)
            positions = np.zeros(len(qt), dtype=int)
            for t in trades[trades.session_id.eq(sid)].itertuples():
                e, x, decision = np.searchsorted(qt, [t.entry_ns, t.exit_ns, t.decision_ns])
                assert qt[e] == t.entry_ns and qt[x] == t.exit_ns and qt[decision] == t.decision_ns
                assert t.entry_ns >= t.decision_ns + delay and t.exit_ns >= t.trigger_ns + delay
                opening = ask[e] if t.direction == 1 else bid[e]
                mark = bid if t.direction == 1 else ask
                np.testing.assert_allclose([t.entry_price, t.exit_price], [opening * .1, mark[x] * .1], atol=1e-7, rtol=0)
                assert np.isclose(t.net_cny, t.direction * (mark[x] - opening) * 100 - fixed)
                assert np.isclose(t.gross_cny - t.fee_cny - t.slippage_cny, t.net_cny)
                assert fills[(int(t.entry_ns), int(t.direction))] <= (av[e] if t.direction == 1 else bv[e])
                assert fills[(int(t.exit_ns), int(-t.direction))] <= (bv[x] if t.direction == 1 else av[x])
                equity[e:x] += t.direction * (mark[e:x] - opening) * 100 - fixed
                equity[x:] += t.net_cny
                account[e:x] -= 20 + 100 * slip
                account[x:] += t.net_cny
                positions[e:x] += 1
                count += 1
            assert positions.max(initial=0) <= 10
            assert positions[-1] == 0
            cash = float(account[-1]); assert np.isclose(cash, equity[-1])
            peaks = np.maximum.accumulate(np.r_[peak, equity]); dd = max(dd, float((peaks[1:] - equity).max())); peak = peaks[-1]
            dpeaks = np.maximum.accumulate(np.r_[dp, equity]); ddd = max(ddd, float((dpeaks[1:] - equity).max())); dp = dpeaks[-1]
            curves.append(pd.DataFrame(dict(ts_ns=qt, day=day, equity_cny=equity, cash_cny=account, positions=positions)))
        daily.append(dict(day=day, entries=count, net_cny=cash-start,
                          net_per_lot=(cash-start)/count if count else None, mtm_drawdown=ddd))
    assert np.isclose(cash, trades.net_cny.sum())
    return pd.DataFrame(daily), pd.concat(curves, ignore_index=True), float(dd)


def external_adapter(signals):
    """Encode an ALREADY computed entry direction for an executor-only experiment.

    0/1 values are gate indicators, never evaluated as model probabilities.
    All timestamp rows retained; only causal entry conditions produce a sign.
    """
    positive = signals[['pred_long', 'pred_short']].max(axis=1).to_numpy() > 0
    signs = np.where(positive, np.where(signals.pred_long >= signals.pred_short, 1, -1), 0)
    f = signals[old.META].copy()
    f['p_down'], f['p_flat'], f['p_up'] = (signs == -1).astype(float), (signs == 0).astype(float), (signs == 1).astype(float)
    f['p_cost_short'] = (signs == -1).astype(float); f['p_cost_long'] = (signs == 1).astype(float)
    for c in new.PRED[5:]:
        f[c] = 0.
    f['model_sign'] = signs
    for c in ['rule_hard', 'rule_vote3', 'rule_votes']:
        f[c] = 0
    return f


def cancellation_evidence(old_trades, bridge_trades, orders, curve, signals, books, cfg):
    """Explain missed historical fills with contemporaneous quotes and order state."""
    missed = old_trades[~old_trades.decision_ns.isin(bridge_trades.decision_ns)]
    sessions = {s['sid']: s for s in exe47.prepare_sessions(external_adapter(signals), books)}
    evidence = []
    for t in missed.itertuples():
        prior = orders[(orders.kind == 'entry_submit') & (orders.ts_ns < t.decision_ns)].iloc[-1]
        cancel = orders[(orders.lot_id == prior.lot_id) & (orders.kind == 'entry_cancel_quote')].iloc[0]
        s = sessions[t.session_id]
        at = [int(prior.ts_ns), int(cancel.ts_ns), int(t.decision_ns), int(t.entry_ns)]
        ix = np.searchsorted(s['qt'], at)
        np.testing.assert_array_equal(s['qt'][ix], at)
        ip = int(np.searchsorted(s['pt'], t.decision_ns))
        assert s['pt'][ip] == t.decision_ns
        assert exe47._entry_ok(s, ip, cfg, int(s['ask'][ix[2]] - s['bid'][ix[2]]))
        state = curve.set_index('ts_ns').loc[t.decision_ns]
        assert state.positions == 0 and state.pending == 0 and state.cash_cny == 0
        assert s['close'] - t.decision_ns > 30 * 10**9
        assert int(cancel.ts_ns) < t.decision_ns < int(prior.ts_ns) + cfg['spacing'] * 10**9
        assert s['ask'][ix[1]] - s['bid'][ix[1]] > 3
        for event, k, stamp in zip(['initial_submit', 'cancel_spread', 'old_retry_blocked_by_spacing', 'old_entry_fill'], ix, at):
            evidence.append(dict(event=event, ts_ns=stamp,
                beijing_time=str(pd.to_datetime(stamp, utc=True).tz_convert('Asia/Shanghai')),
                bid_ticks=int(s['bid'][k]), ask_ticks=int(s['ask'][k]),
                spread_ticks=int(s['ask'][k]-s['bid'][k]),
                bid_volume=int(s['bv'][k]), ask_volume=int(s['av'][k]),
                seconds_since_submit=(stamp-int(prior.ts_ns))/1e9,
                new_spacing_seconds=cfg['spacing'], historical_trade_net_cny=float(t.net_cny)))
    assert len(missed) == 1 and float(missed.net_cny.sum()) == 380.
    old.csv(OUT / 'cancelled_order_spacing_evidence.csv', pd.DataFrame(evidence))
    return len(missed)


def extra_prediction_metrics(fusion, fresh, labels):
    # Labels are evaluation-only; this runs after all entry signals and replays.
    target = pd.read_parquet(old.OUT / 'labels/eight_second_final.parquet').set_index('ts_ns').loc[fusion.ts_ns]
    y = target[['net_long', 'net_short']].to_numpy(float)
    p = fusion[['pred_long', 'pred_short']].to_numpy(float)
    eligible = old.eligible(fusion).to_numpy() & np.isfinite(y).all(axis=1)
    rows = []

    def regression(model, period, task, unit, truth, prediction):
        residual = np.square(truth-prediction).sum()
        total = np.square(truth-truth.mean()).sum()
        rows.append(dict(model=model, period=period, task=task, unit=unit, samples=len(truth),
                         rmse=float(np.sqrt(residual/len(truth))), r2=float(1-residual/total)))

    for period, dates in [('historical_3days', DATES3), ('common_2days', DATES2)]:
        valid = eligible & fusion.trade_date.isin(dates).to_numpy()
        for i, side in enumerate(['long', 'short']):
            regression('v29_stack_rules', period, '8s_policy_net_'+side, 'ticks', y[valid, i], p[valid, i])
    idx = fresh.label_row.to_numpy(int)
    valid = labels.valid.iloc[idx].to_numpy(bool)
    regression('v47_M1_routed', 'common_2days', '10s_realized_volatility', 'bps',
               labels.rv10_bps.iloc[idx].to_numpy()[valid], fresh.rv10_bps.to_numpy()[valid])
    old.csv(OUT / 'regression_metrics.csv', pd.DataFrame(rows))
    binary = []
    for side in ['short', 'long']:
        truth = labels['opportunity_'+side].iloc[idx].to_numpy(float)
        prob = fresh['p_cost_'+side].to_numpy(float)
        good = np.isfinite(truth)
        yb, pb = truth[good].astype(bool), prob[good]
        binary.append(dict(model='v47_M1_routed', period='common_2days', task='within10s_1.5cost_'+side,
            samples=int(good.sum()), accuracy=float(((pb >= .5) == yb).mean()),
            negative_class_baseline=float((~yb).mean()), positive_rate=float(yb.mean()),
            evaluation_threshold=.5, trading_opportunity_threshold=.25))
    old.csv(OUT / 'opportunity_metrics.csv', pd.DataFrame(binary))


def main():
    OUT.mkdir(parents=True, exist_ok=True); (OUT / 'runs').mkdir(exist_ok=True)
    protected = [old.ROOT / old.OLD['books_path'], old.V27 / 'models/d5_lr030_final.joblib',
                 m18.OUT / 'models/stack_rules_take2_final.joblib', m18.OUT / '模型输入.parquet',
                 old.OUT / 'labels/eight_second_final.parquet',
                 old.V27 / f'predictions/{MODEL}_final.parquet',
                 new.OUT / 'validation_predictions_with_rules.parquet', new.OUT / 'before_validation_freeze.json',
                 new.WORKSPACE / '04_实验结果/v43_传统机器学习十秒三任务/labels.parquet']
    protected += sorted((old.OUT / 'trades').glob(f'stack_rules_{MODEL}_direction_*_final_*.csv'))
    protected += [Path(exe29.__file__), Path(exe47.__file__), Path(old.__file__), Path(new.__file__)]
    hashes = {str(p): old.digest(p) for p in protected}
    old.dump(OUT / 'plan.json', dict(
        purpose='Historical exact replay and fixed signal/executor attribution, not model or policy selection.',
        old_id=MODEL, v47_id='H3_vote3_cost250', periods=[DATES3, DATES2],
        policies=['fixed60', 'confirm120'], scenarios=SCENARIOS,
        bridges='Old signal + v47 executor; v47 signal + old executor. Fixed parameters; diagnostic only.',
        new_model_training=False, official_strategy_unchanged='cash', inputs=hashes))
    signals, forecast, fusion, metric_rows = regenerate_old()
    print('MODELS_AND_SIGNALS_REPRODUCED', len(signals), flush=True)
    books = joblib.load(old.ROOT / old.OLD['books_path'])
    fresh = pd.read_parquet(new.OUT / 'validation_predictions_with_rules.parquet')
    cfg = next(c for c in new.read(new.OUT / 'before_validation_freeze.json')['candidates'] if c['id'] == 'H3_vote3_cost250')
    # Fixed new signals are extracted with the existing causal entry function.
    fresh_sessions = exe47.prepare_sessions(fresh, books)
    new_sign = np.zeros(len(fresh), dtype=int)
    cursor = 0
    for s in fresh_sessions:
        ix = np.searchsorted(s['qt'], s['pt'])
        for i, k in enumerate(ix):
            if exe47._entry_ok(s, i, cfg, int(s['ask'][k]-s['bid'][k])):
                new_sign[cursor+i] = s['sign'][i]
        cursor += len(ix)
    adapter29 = fresh[old.META].copy()
    adapter29['pred_long'] = np.where(new_sign == 1, 1., -1.)
    adapter29['pred_short'] = np.where(new_sign == -1, 1., -1.)
    fixed = dict(cfg, id='old_signal_new_executor', rule_mode='none')
    summaries, day_tables = [], []
    all_trades, all_curves, all_orders = {}, {}, {}
    replay_checks, points = 0, 0

    def save(name, t, scenario, dates, family, policy, stats=None, recorded_curve=None):
        nonlocal points
        days, curve, dd = ledger(t, books, dates, scenario)
        if recorded_curve is not None:
            reconstructed = curve.set_index('ts_ns').loc[recorded_curve.ts_ns]
            for col in ['cash_cny', 'equity_cny', 'positions']:
                np.testing.assert_allclose(reconstructed[col], recorded_curve[col], atol=1e-7, rtol=0)
            assert np.isclose(dd, stats['max_drawdown'])
        t.to_parquet(OUT / 'runs' / f'{name}_trades.parquet', index=False)
        curve.to_parquet(OUT / 'runs' / f'{name}_curve.parquet', index=False)
        old.csv(OUT / 'runs' / f'{name}_daily.csv', days)
        summaries.append(dict(run=name, family=family, policy=policy, scenario=scenario, dates='/'.join(dates),
                              entries_by_day='/'.join(days.entries.astype(str)), trades=len(t), net_cny=float(t.net_cny.sum()),
                              net_per_lot=float(t.net_cny.mean()) if len(t) else None, mtm_drawdown=dd))
        day_tables.append(days.assign(run=name, family=family, scenario=scenario))
        all_trades[name], all_curves[name] = t, curve
        points += len(curve)
        print('REPLAY', name, len(t), float(t.net_cny.sum()), flush=True)

    for period, dates in [('3days', DATES3), ('2days', DATES2)]:
        s = signals[signals.trade_date.isin(dates)]
        for policy in ['fixed60', 'confirm120']:
            for scenario, old_stress in SCENARIOS.items():
                ex, cost = old.scenarios(old_stress)
                t, a = exe29.simulate(s, old.POLICIES[policy], books, forecast, ex, cost)
                independent, ia = ref29.replay(s, books, forecast, old.POLICIES[policy], ex, cost)
                exact_trades(t, independent); assert a == ia and a['unresolved_positions'] == 0
                saved = pd.read_csv(old.OUT / f'trades/stack_rules_{MODEL}_direction_{policy}_final_{old_stress}.csv')
                exact_trades(t, saved[saved.trade_date.isin(dates)].reset_index(drop=True))
                replay_checks += 1
                save(f'old_{policy}_{period}_{scenario}', t, scenario, dates, 'old_signal_old_executor', policy)

    for scenario, old_stress in SCENARIOS.items():
        slip, latency = (1. if scenario == 'slip1' else .5), (.5 if scenario == 'latency500' else .1)
        t, stats, _, curve, orders = exe47.simulate(fresh_sessions, cfg, slip=slip, latency=latency, trace=True)
        nt = normal47(t, orders)
        old_t = pd.read_parquet(new.OUT / f'runs/H3_vote3_cost250_validation_{scenario}_trades.parquet')
        old_o = pd.read_parquet(new.OUT / f'runs/H3_vote3_cost250_validation_{scenario}_orders.parquet')
        exact_trades(nt, normal47(old_t, old_o)); assert stats['unresolved'] == 0
        orders.to_parquet(OUT / 'runs' / f'new_2days_{scenario}_orders.parquet', index=False)
        assert stats['max_reserved_lots'] <= 10 and orders.lots.eq(1).all()
        save(f'new_2days_{scenario}', nt, scenario, DATES2, 'new_signal_new_executor', 'historical60', stats, curve)
        # Keep historical signal timestamps and gate decisions, change executor only.
        old_frame = external_adapter(signals[signals.trade_date.isin(DATES2)])
        bt, bs, _, bc, bo = exe47.simulate(exe47.prepare_sessions(old_frame, books), fixed, slip=slip, latency=latency, trace=True)
        assert bs['unresolved'] == 0
        assert bs['max_reserved_lots'] <= 10 and bo.lots.eq(1).all()
        bo.to_parquet(OUT / 'runs' / f'old_signal_new_executor_{scenario}_orders.parquet', index=False)
        all_orders[f'old_signal_new_executor_{scenario}'] = (bo, bc)
        save(f'old_signal_new_executor_{scenario}', normal47(bt, bo), scenario, DATES2,
             'old_signal_new_executor', 'historical60', bs, bc)
        ex, cost = old.scenarios(old_stress)
        bt, ba = exe29.simulate(adapter29, old.POLICIES['fixed60'], books, None, ex, cost)
        ref, ra = ref29.replay(adapter29, books, None, old.POLICIES['fixed60'], ex, cost)
        exact_trades(bt, ref); assert ba == ra and ba['unresolved_positions'] == 0
        save(f'new_signal_old_executor_{scenario}', bt, scenario, DATES2, 'new_signal_old_executor', 'fixed60')

    missing_explained = cancellation_evidence(all_trades['old_fixed60_2days_base'],
        all_trades['old_signal_new_executor_base'], *all_orders['old_signal_new_executor_base'],
        signals[signals.trade_date.isin(DATES2)], books, fixed)
    old.csv(OUT / 'replay_summary.csv', pd.DataFrame(summaries))
    old.csv(OUT / 'daily_results.csv', pd.concat(day_tables, ignore_index=True))
    # Explicit per-trade gate diagnosis at exactly the old decision timestamps.
    new_index = fresh.set_index('ts_ns'); old_p = forecast.set_index('ts_ns')
    gates = []
    for t in all_trades['old_fixed60_2days_base'].itertuples():
        row = new_index.loc[t.decision_ns]
        winner = int(np.argmax(row[['p_down','p_flat','p_up']].to_numpy(float)))
        gates.append(dict(day=t.trade_date, decision_ns=t.decision_ns, old_net_cny=t.net_cny,
                          old_down_probability=float(old_p.loc[t.decision_ns, 'p_down']),
                          new_down_probability=float(row.p_down), new_short_opportunity=float(row.p_cost_short),
                          new_model_sign=int(row.model_sign), new_rule_votes=int(row.rule_votes),
                          direction_pass=bool(winner == 0 and row.p_down >= cfg['direction_p']),
                          opportunity_pass=bool(row.p_cost_short >= cfg['cost_p']),
                          rule_pass=bool(row.model_sign == -1 and row.rule_vote3)))
    old.csv(OUT / 'old_entries_new_gate_diagnosis.csv', pd.DataFrame(gates))
    # Frozen training-class constant for the current 10-second direction task.
    labels = pd.read_parquet(new.WORKSPACE / '04_实验结果/v43_传统机器学习十秒三任务/labels.parquet')
    cb = joblib.load(new.V45 / 'models/base_catboost.joblib')
    y = labels.direction.iloc[fresh.label_row.to_numpy(int)].to_numpy()
    valid = np.isfinite(y)
    pred = fresh[['p_down','p_flat','p_up']].to_numpy().argmax(1)
    prior_class = int(np.argmax(cb['baseline']['direction']))
    metric_rows.append(dict(model='v47_10s_direction', period='common_2days', samples=int(valid.sum()),
                            accuracy=float((y[valid] == pred[valid]).mean()),
                            majority_accuracy=float((y[valid] == prior_class).mean())))
    old.csv(OUT / 'direction_metrics.csv', pd.DataFrame(metric_rows))
    extra_prediction_metrics(fusion, fresh, labels)
    joined = []
    for tag in ['old_fixed60_3days_base','new_2days_base']:
        tt = all_trades[tag].copy(); tt['source'] = tag
        for col in ['decision_ns','entry_ns','exit_ns']:
            tt[col.replace('_ns','_beijing')] = pd.to_datetime(tt[col], utc=True).dt.tz_convert('Asia/Shanghai').astype(str)
        joined.append(tt)
    old.csv(OUT / 'base_trades_comparison.csv', pd.concat(joined, ignore_index=True))
    for path, sha in hashes.items():
        assert old.digest(Path(path)) == sha, path
    old.dump(OUT / 'audit.json', dict(passed=True, old_saved_replays_matched=replay_checks,
        total_replays=len(summaries), independent_ledger_points=points,
        old_fills_missed_by_new_cancel_spacing=missing_explained,
        no_old_artifacts_modified=True, no_model_retraining_or_parameter_selection=True,
        preserved_files=len(hashes), source_sha256=old.digest(Path(__file__)), official_unchanged='cash'))
    print('DONE', OUT, flush=True)


if __name__ == '__main__':
    main()
