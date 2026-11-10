"""Pair the tuned direction model with the original, unchanged trading policy."""
from common26 import *
from dataclasses import replace


def forecast(mid, phase):
    f = pd.read_parquet(OUT/'predictions'/f'{mid}_{phase}.parquet')
    amplitude = pd.read_parquet(PRIOR/'predictions'/f'range_{phase}.parquet').set_index('ts_ns').loc[f.ts_ns]
    f['predicted_range8'] = amplitude.predicted_range8.to_numpy()
    return f


def replay(mid, phase, variant, books, stress='base'):
    source = pd.read_parquet(SIGNALS/'signals'/f'stack_rules_positive_{phase}.parquet')
    scores = apply_filter(source, forecast(mid, phase), variant)
    path = OUT/'signals'/f'{mid}_{variant}_{phase}.parquet'
    if not path.exists():
        scores.to_parquet(path, index=False)
    ex, fee = stress_settings(stress)
    trades, audit = simulate(scores, POLICIES['hold60'], books=books, ex=ex, extra_fee=fee)
    tag = f'{mid}_{variant}_{phase}_{stress}'
    csv(OUT/'trades'/f'{tag}.csv', trades)
    dump(OUT/'trades'/f'{tag}.json', audit)
    mask = eligible(scores) & scores[['pred_long', 'pred_short']].max(axis=1).gt(0)
    return dict(model=mid, phase=phase, variant=variant, stress=stress, tag=tag,
                candidates=int(mask.sum()), **statistics(trades, audit)), trades


def stress_settings(stress):
    if stress == 'latency500':
        return replace(EX, latency=.5), 0.
    if stress == 'extra_tick':
        return replace(EX, slip_ticks=EX.slip_ticks+1), 0.
    if stress == 'extra_fee40':
        return EX, 40.
    assert stress == 'base'
    return EX, 0.


def early_strategy(selection):
    books = joblib.load(ROOT/OLD['books_path'])
    ids = sorted(set(r['id'] for r in selection['roles'].values()))
    rows = [replay(mid, EARLY[-1], variant, books)[0] for mid in ids for variant in VARIANTS]
    frame = pd.DataFrame(rows)
    csv(OUT/'early_strategy.csv', frame)
    selected = frame[frame.model.eq(selection['roles']['accuracy']['id']) & frame.variant.eq('direction')].iloc[0]
    accepted = bool(selected.trades >= 3 and selected.net_cny > 0 and selected.unresolved_positions == 0)
    dump(OUT/'frozen_selection.json', dict(model=selected.model, variant='direction', policy='hold60',
        early_pass=accepted, early_net=float(selected.net_cny), early_trades=int(selected.trades),
        early_strategy_hash=digest(OUT/'early_strategy.csv'), independent_unseen=False, production_policy='cash'))


def evaluate_final(selection):
    _, lab, _ = load_context()
    books = joblib.load(ROOT/OLD['books_path'])
    ids = {r['id']:(r['config'], r['rounds']) for r in selection['roles'].values()}
    score_rows, strategy_rows, stress_rows, daily, sides, fixed = [], [], [], [], [], []
    bins, paired = [], []
    baseline = forecast('base_n250', 'final')
    old = pd.read_parquet(PRIOR/'predictions/direction_final.parquet')
    np.testing.assert_array_equal(baseline.ts_ns, old.ts_ns)
    baseline_error = float(np.abs(baseline[PROB].to_numpy()-old[PROB].to_numpy()).max())
    assert baseline_error < 1e-8, baseline_error
    for mid, (config, n) in ids.items():
        scores = forecast(mid, 'final')
        bundle = joblib.load(OUT/'models'/f'{config}_final.joblib')
        for day in ['final']+DATES[4:]:
            sub = scores if day == 'final' else scores[scores.trade_date.eq(day)]
            score_rows.append(dict(model=mid, scope=day, **metrics(sub, lab, bundle['class_prior'])))
        aligned = lab.set_index('ts_ns').loc[scores.ts_ns].reset_index(drop=True)
        valid = eligible(scores).to_numpy() & aligned.resolved.to_numpy(bool)
        p, truth = scores[PROB].to_numpy(), aligned.direction.to_numpy(int)
        for cls, side in [(0,'short'), (2,'long')]:
            for low, high in [(0.,.3),(.3,.4),(.4,.5),(.5,.6),(.6,.7),(.7,1.000001)]:
                mask = valid & (p[:,cls]>=low) & (p[:,cls]<high)
                if mask.any():
                    bins.append(dict(model=mid, side=side, low=low, high=high, samples=int(mask.sum()),
                        probability=float(p[mask,cls].mean()), actual=float((truth[mask]==cls).mean())))
        base_correct = baseline[PROB].to_numpy().argmax(1) == truth
        own_correct = p.argmax(1) == truth
        blocks = scores.loc[valid, ['trade_date', 'session_id', 'ts_ns']].copy()
        blocks['block'] = blocks.ts_ns//300_000_000_000
        blocks['accuracy_delta'] = (own_correct[valid].astype(int)-base_correct[valid].astype(int))
        for key, group in blocks.groupby(['trade_date', 'session_id', 'block']):
            paired.append(dict(model=mid, day=key[0], session_id=key[1], block=key[2], samples=len(group),
                               accuracy_delta=float(group.accuracy_delta.mean())))
        for variant in VARIANTS:
            row, trades = replay(mid, 'final', variant, books)
            strategy_rows.append(row)
            if mid == 'base_n250':
                expected = pd.read_csv(PRIOR/'trades'/f'stack_rules_positive_{variant}_hold60_final.csv')
                pd.testing.assert_frame_equal(trades, expected, check_dtype=False, atol=1e-7, rtol=1e-12)
            for day in DATES[4:]:
                t = trades[trades.trade_date.eq(day)]
                daily.append(dict(model=mid, variant=variant, day=day, **statistics(t, {})))
            for side, sign in [('long',1), ('short',-1)]:
                t = trades[trades.direction.eq(sign)]
                sides.append(dict(model=mid, variant=variant, side=side, trades=len(t), net_cny=float(t.net_cny.sum())))
            fixed.append(dict(model=mid, variant=variant, trades=len(trades), base=float(trades.net_cny.sum()),
                extra_tick=float(trades.net_cny.sum()-200*len(trades)), extra_fee40=float(trades.net_cny.sum()-40*len(trades))))
            for stress in ['latency500', 'extra_tick', 'extra_fee40']:
                stress_rows.append(replay(mid, 'final', variant, books, stress)[0])
    for name, values in [('direction_scores',score_rows),('strategy_results',strategy_rows),('stress_results',stress_rows),
                         ('daily_strategy',daily),('side_strategy',sides),('fixed_fill_costs',fixed),
                         ('probability_bins',bins),('paired_blocks',paired)]:
        csv(OUT/f'{name}.csv', pd.DataFrame(values))
    dump(OUT/'baseline_reproduction.json', dict(max_probability_error=baseline_error, trades_reproduced=True))
    print('FINAL_SCORES', pd.DataFrame(score_rows).query("scope=='final'").to_string(index=False), flush=True)
    print('FINAL_STRATEGIES', pd.DataFrame(strategy_rows)[['model','variant','trades','net_cny','mtm_drawdown']].to_string(index=False), flush=True)
