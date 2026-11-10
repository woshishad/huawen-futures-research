"""Independent checks for causal dynamic exits and the new-cost ledger."""
from common35 import *
from execution29 import COLUMNS


def audit():
    folders()
    selection = read(OUT / 'selection.json')
    result = pd.read_csv(OUT / 'strategy_final.csv')
    pair = pd.read_csv(OUT / 'paired' / 'paired_final.csv')
    checks = {}
    checks['all_final_rows_resolved'] = bool((result.unresolved_positions == 0).all())
    checks['no_future_exit_prediction'] = bool(
        pair.empty or pair.dropna(subset=['prediction_ns']).eval('prediction_ns <= dynamic_exit_ns').all())
    checks['dynamic_has_causal_prediction_for_model_exits'] = bool(
        pair.empty or pair.query("dynamic_exit_reason in ['预测反向','预测反向确认']")['prediction_ns'].notna().all())
    checks['entry_fee_once'] = bool(
        pair.empty or np.allclose(pair.fee_cny.to_numpy(), COST.fee))
    checks['slippage_each_execution'] = bool(
        pair.empty or np.allclose(pair.slippage_cny.to_numpy(), COST.slippage))
    checks['selection_frozen'] = bool(selection['independent_unseen'] is False and
                                      digest(OUT / 'plan.json') == read(OUT / 'selection_hash.json')['plan_sha256'])
    checks['implementation_correction_recorded'] = bool((OUT / 'implementation_correction.json').exists())
    # Every dynamic exit must be caused by a listed price/model/time rule.
    allowed = {'到期', '时段结束', '止盈', '止损', '移动止盈', '预测反向', '预测反向确认'}
    trade_files = list((OUT / 'trades').glob('*_final_base.csv'))
    reasons = set()
    for path in trade_files:
        t = pd.read_csv(path)
        if len(t): reasons.update(t.exit_reason.dropna().unique())
    checks['exit_reasons_closed'] = reasons <= allowed
    checks['passed'] = all(checks.values())
    dump(OUT / 'audit' / 'audit.json', checks)
    print(checks, flush=True)
    return checks


if __name__ == '__main__':
    audit()
