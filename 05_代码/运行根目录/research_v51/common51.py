"""Continuous opposite forecasts plus causal holding state; unchanged v49 entries."""
from pathlib import Path
import sys, time
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'research_v50'))
from common50 import *
from common50 import OUT as V50
from run50 import stats

OUT = WORKSPACE / '04_实验结果/v51_连续反向与持仓状态退出'
DOC = WORKSPACE / '02_研究文档/v51'
REV50 = V50 / '加入预测反向提前平仓'
for folder in [OUT, DOC, OUT/'runs', OUT/'paired', OUT/'plots']:
    folder.mkdir(parents=True, exist_ok=True)

BASE = dict(id='price_only', family='off', take=600, stop=1000, horizon=120,
            arm=None, back=None, reverse=False, confirm=0.)
OBS_COLS = ['ts_ns', 'p_down', 'p_up', 'rule_weighted_imbalance', 'rule_ofi_1s', 'rule_momentum_1s']

def grid():
    out = [BASE.copy()]
    for count, seconds in [(2, .5), (3, 1.), (4, 2.)]:
        for probability in [.5, .55]:
            p = dict(BASE, id=f'n{count}_s{seconds:g}_p{probability:g}', family='continuity',
                     reverse=True, confirm=seconds, min_count=count, probability=probability,
                     max_gap=1., quote_fresh=1., state=False)
            out.append(p)
            for profile, loss, deteriorate, arm, back in [('sensitive',400,200,180,100), ('patient',700,300,280,200)]:
                for book in [False, True]:
                    out.append(dict(p, id=p['id']+'_'+profile+('_book' if book else ''), family='state',
                        state=True, profile=profile, loss_cny=loss, deterioration_cny=deteriorate,
                        profit_arm_cny=arm, giveback_cny=back, require_book=book, book_votes=2))
    assert len(out) == 31
    return out

def freeze():
    paths = [V49/'models_frozen.json', V49/'audit.json', V49/'prediction_metrics.csv',
             V50/'plan.json', REV50/'audit.json', ROOT/OLD['books_path']]
    paths += [V49/'predictions'/f'combined_{ENTRY_POLICY}_{p}.parquet' for p in [*INTERNAL, 'final']]
    paths += [Path(__file__).parent/name for name in ['common51.py','execution51.py','reference51.py','run51.py','test51.py']]
    plan = dict(version='v51', created_ns=time.time_ns(), train_dates=TRAIN, test_dates=TEST,
        selection_dates=INTERNAL, independent_unseen=False, policies=grid(), thresholds=[0,50],
        intent='Single opposite forecast only warns. Require consecutive count AND elapsed duration, then actual liquidation loss/drawdown; preserve independent hard stop.',
        entry='Unchanged v49 Ridge100 EV>0/50 and same-side direction>.5; all candidates, no120s thinning.',
        model='No new predictor fit. Final v49 base models include all five train dates; same frozen model on23/24.18/22 predictions are time-forward.',
        continuity='p_opposite strictly above .50/.55. Count AND duration required. Direction recovery, prediction gap>1s or stale quote>1s resets. Only new forecast events evaluate state. Quote price exits win timestamp ties.',
        state='Current bid/ask liquidation net includes total costs. Loss gate: net<=-L AND initial liquidation net-current>=D. Profit gate: observed peak>=arm AND peak-current>=back. Either suffices after confirmation; optional >=2 of adverse weighted imbalance(abs>.1), OFI and1s momentum. All data as of forecast.',
        execution='TP600 SL1000 horizon120 from decision.100ms each order,first available quote;one lot;single position, pending+actual<=1<=10;2s afterclose cooldown,30/day,2000 daily MTM stop on further entries.120CNY fixed plus spread;tick.1=100CNY.',
        selection='Only18/22, per threshold choose best state rule, rank active>=3 each day first then min day net+.25total-.25max daily MTMDD, fewer trades/id ties. Freeze before final. Same-continuity without state and price-only are ablations. Historical instant/2sec rows are comparisons only.',
        official='>=3 trades and positive net on BOTH internal dates and pooled positive slip1/latency500, no unresolved, otherwise cash.',
        stress='Each side1tick;500ms entry and exit; full account and isolated-entry replays.',
        caveat='Historical dates already studied. Net entry score was trained for original TP600SL1000H120, not calibrated for new exit. No future maximum or profitability label in state.',
        inputs={str(p):digest(p) for p in paths})
    path=OUT/'plan.json'
    if path.exists():
        previous=read(path);plan['created_ns']=previous['created_ns'];assert plan==previous
    else:dump(path,plan)
    return plan
