"""Reclassify audited path maxima without changing entry or future windows."""
import numpy as np

NS = 1_000_000_000
BINARY = ['opportunity10_cost1_long', 'opportunity10_cost1_short', 'opportunity10_cost1_either']


def threshold_labels(source, min_net_cny=120.):
    if not np.isfinite(min_net_cny) or min_net_cny <= 0:
        raise ValueError('Minimum net profit must be positive and finite')
    result = source[['ts_ns', 'trade_date', 'session_id', 'last_ns', 'path_complete10']].copy()
    for side in ['long', 'short']:
        for field in ['max_net_within10', 'filled', 'status', 'entry', 'max_net']:
            suffix = '_cny' if field == 'max_net_within10' else '_ns' if field in ['entry', 'max_net'] else ''
            name = f'{field}_{side}{suffix}'
            result[name] = source[name]
        peak = source[f'max_net_within10_{side}_cny'].to_numpy(float)
        result[f'opportunity10_cost1_{side}'] = np.where(np.isfinite(peak), peak >= min_net_cny, np.nan)
    sides = result[BINARY[:2]].to_numpy(float)
    result[BINARY[2]] = np.where(np.isfinite(sides).all(1), sides.max(1), np.nan)
    result['required_net_cny'] = min_net_cny
    return result
