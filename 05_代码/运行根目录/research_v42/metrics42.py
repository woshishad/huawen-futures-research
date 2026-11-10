"""Scores for future-path opportunity recognition."""
from common42 import *
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, log_loss,
                             average_precision_score, brier_score_loss)


def _cost_bps(pred):
    spread = pred['spread'].to_numpy(float) if 'spread' in pred else np.zeros(len(pred))
    notional = np.maximum(pred['notional_cny'].to_numpy(float), 1e-9)
    return (spread * TICK_VALUE + COST.fee + COST.slippage) / notional * 10000.


def _vol_ok(pred, gate):
    if gate <= 0:
        return np.ones(len(pred), dtype=bool)
    cost = _cost_bps(pred) * gate
    r = pred['range60_bps'].to_numpy(float)
    v = pred['rv60_bps'].to_numpy(float)
    return np.isfinite(r) & np.isfinite(v) & (r >= cost) & (v >= cost)


def metrics(pred, truth, bundle, model, phase):
    rows = []
    for day in ['all', *pred.trade_date.unique()]:
        mask = np.ones(len(pred), bool) if day == 'all' else pred.trade_date.eq(day).to_numpy()
        g = mask & truth.direction10.ge(0).to_numpy()
        p = pred[PROBS].to_numpy()[g]; y = truth.direction10.to_numpy()[g]
        rows.append(dict(model=model, phase=phase, day=day, target='direction10', n=len(y),
                         accuracy=accuracy_score(y, p.argmax(1)) if len(y) else np.nan,
                         balanced_accuracy=balanced_accuracy_score(y, p.argmax(1)) if len(y) else np.nan,
                         logloss=log_loss(y, p, labels=[0, 1, 2]) if len(y) else np.nan))
        for j, c in enumerate(TARGETS):
            g = mask & truth[c].notna().to_numpy(); y = truth[c].to_numpy()[g]
            yp = pred[c].to_numpy()[g]
            rmse = float(np.sqrt(np.mean((yp - y) ** 2))) if len(y) else np.nan
            base = float(np.sqrt(np.mean((bundle['mean'][j] - y) ** 2))) if len(y) else np.nan
            rows.append(dict(model=model, phase=phase, day=day, target=c, n=len(y),
                             rmse_bps=rmse, baseline_rmse_bps=base,
                             relative_rmse=rmse / base if base else np.nan))
        for c, pc in zip(BINARY, OPROB):
            g = mask & truth[c].notna().to_numpy(); y = truth[c].to_numpy()[g]
            q = pred[pc].to_numpy()[g]
            rows.append(dict(model=model, phase=phase, day=day, target=c, n=len(y),
                             positives=int(y.sum()), base_rate=float(y.mean()),
                             average_precision=average_precision_score(y, q),
                             brier=brier_score_loss(y, q),
                             binary_logloss=log_loss(y, q, labels=[0, 1])))
    return pd.DataFrame(rows)


def anchor_mask(pred):
    mask = np.zeros(len(pred), bool)
    for _, g in pred.groupby('session_id', sort=False):
        last = -2**63
        for i, t in zip(g.index, g.ts_ns):
            if t - last >= 13 * NS:
                mask[i] = True; last = t
    return mask


def decisions(pred, mode, threshold, vol_gate=0.):
    q = pred[OPROB[:2]].to_numpy(float)
    side = q.argmax(1)
    if mode == 'event':
        confidence = pred[OPROB[2]].to_numpy(float)
        selected = confidence >= threshold
    elif mode == 'directed':
        confidence = q.max(1)
        selected = confidence >= threshold
    elif mode in ['entry_cost1', 'entry_positive']:
        value = pred[TARGETS[:2]].to_numpy(float)
        raw = pred[['raw_' + n for n in TARGETS[:2]]].to_numpy(float)
        floor = MIN_NET_CNY / pred.notional_cny.to_numpy(float) * 10000.
        feasible = np.isfinite(raw) & np.isfinite(value)
        if mode == 'entry_cost1':
            feasible &= (value >= floor[:, None]) & (raw >= floor[:, None])
        else:
            feasible &= (value > 0) & (raw > 0)
        # Direction is forecast independently. A flat direction cannot open.
        direction = pred[PROBS].to_numpy(float).argmax(1)
        side = np.where(direction == 2, 0, 1)
        confidence = q[np.arange(len(q)), side]
        selected = (direction != 1) & feasible[np.arange(len(q)), side] & (confidence >= threshold)
    else:
        raise ValueError(mode)
    return selected & _vol_ok(pred, vol_gate), side, confidence


def recognition(pred, truth, model, phase):
    rows = []; op = truth[BINARY[:2]].to_numpy(float)
    known = np.isfinite(op).all(1); either = np.nan_to_num(op, nan=0).max(axis=1) > 0
    anchors = anchor_mask(pred)
    for mode in ['event', 'directed', 'entry_cost1', 'entry_positive']:
        for threshold in THRESHOLDS:
            for gate in VOL_GATES:
                selected, side, confidence = decisions(pred, mode, threshold, gate)
                chosen = np.nan_to_num(op[np.arange(len(op)), side], nan=0) > 0
                for domain, domainmask in [('all_points', np.ones(len(pred), bool)), ('anchors13s', anchors)]:
                    for day in ['all', *pred.trade_date.unique()]:
                        mask = domainmask & (np.ones(len(pred), bool) if day == 'all'
                                             else pred.trade_date.eq(day).to_numpy())
                        valid = mask & known; sel = valid & selected
                        hit = sel & (either if mode == 'event' else chosen)
                        n = int(sel.sum()); tp = int(hit.sum()); positives = int((valid & either).sum())
                        precision = tp / n if n else 0.; recall = tp / positives if positives else 0.
                        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.
                        f05 = 1.25 * precision * recall / (.25 * precision + recall) if precision + recall else 0.
                        rows.append(dict(model=model, phase=phase, domain=domain, day=day,
                            mode=mode, threshold=threshold, vol_gate=gate, total=int(mask.sum()),
                            valid=int(valid.sum()), true_opportunities=positives,
                            base_rate=positives / max(int(valid.sum()), 1),
                            all_signals=int((mask & selected).sum()), unknown_signals=int((mask & selected & ~known).sum()),
                            scored_signals=n, true_positive=tp, false_positive=n - tp,
                            false_negative=positives - tp, precision=precision, recall=recall,
                            f1=f1, f05=f05,
                            profitable_long_hits=int((hit & (side == 0)).sum()) if mode != 'event' else None,
                            profitable_short_hits=int((hit & (side == 1)).sum()) if mode != 'event' else None,
                            identified_timing_but_wrong_side=int((sel & either & ~chosen).sum()) if mode != 'event' else None))
    return pd.DataFrame(rows)
