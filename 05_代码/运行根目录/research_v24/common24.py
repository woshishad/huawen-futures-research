"""Full causal feature sequences and separately selected exit policies."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'research_v23'))
from common23 import (WORKSPACE, DATES, META, SIDES, FEES, EX, TICK, TICK_VALUE, OLD,
    np, pd, joblib, read, dump, digest, csv, eligible, statistics, book_arrays, PRIOR21)
from common16 import context, FEATURES, day_weights
from neural16 import sequence_index, fit_scaler, normalized, tensor_batch
from common21 import FOLDS

SOURCE = Path(__file__).parent
OUT = WORKSPACE / '04_实验结果/v24_完整序列与因子离场'
DOC = WORKSPACE / '02_研究文档/v24'
LOG = WORKSPACE / '06_运行日志/v24'
PRIOR = WORKSPACE / '04_实验结果/v23_短预测独立长退出'
SEED = 20260918
WINDOWS = (60, 120)
NEURAL = dict(projection=32, hidden=32, batch=512, epochs=8, patience=2,
              learning_rate=.0006, weight_decay=.03, anchor_seconds=2)
EXIT_FACTORS = ['ofi1_3s', 'weighted_imbalance', 'micro_offset', 'momentum_3s']
POLICIES = {'base60': dict(horizon=60, take=2., stop=10., confirm=0., mode='base')}
for h in (60, 120):
    for name, confirmation in (('fast', 2.), ('patient', 4.)):
        POLICIES[f'{name}{h}'] = dict(horizon=h, take=2., stop=10., confirm=confirmation, mode='factor')

def folders():
    for p in (OUT, DOC, LOG, OUT/'models', OUT/'predictions', OUT/'trades', OUT/'samples'):
        p.mkdir(parents=True, exist_ok=True)

def freeze():
    folders()
    path = OUT/'plan.json'
    code = {p.name: digest(p) for p in (SOURCE/'common24.py', SOURCE/'prepare24.py', SOURCE/'model24.py', SOURCE/'execution24.py', SOURCE/'run24.py')}
    if path.exists():
        plan = read(path)
        assert plan['code'] == code, 'Frozen experimental code changed'
        return plan
    protected = read(PRIOR/'plan.json')['protected']
    manifest = PRIOR/'本轮最终清单.json'
    protected.update(read(manifest))
    protected[str(manifest.relative_to(WORKSPACE))] = digest(manifest)
    for name, h in protected.items():
        assert digest(WORKSPACE/name) == h, name
    plan = dict(version='v24', windows=WINDOWS, channels=FEATURES+['age/120', 'gap/5', 'present'], neural=NEURAL,
        architecture='441->32 LayerNorm GELU, GRU32, heads direction3 and net8_long/net8_short/range8',
        objectives='CE(direction) + .05 Huber(net8/5) + .05 Huber(range8/5); no class reweighting',
        labels='8s direction as v21; fixed8s delayed opposing bid/ask net returns, 280 CNY fees and one extra tick per side; range8 as v21',
        folds=FOLDS, early_stop='Chronological last20% anchors, 120s purge and resolved label boundary; refit historical fold using chosen epochs',
        model_selection='June17 lowest multiclass logloss; freeze window before June18 policy selection',
        policies=POLICIES, thresholds=[.4,.5,.6], volatility_gate=[False,True],
        policy_selection='June18 only; 30 combinations for chosen model; best net-.25*MTM drawdown among >=3 trades; freeze exploratory best even if negative. Research acceptance also requires positive net. Final June22-24 untouched in this run until selection.',
        volatility='If enabled, predicted range8 >= eligible June17 first-per-second predicted range8 q75; never require 8s cost recovery',
        exits='TP/SL first, then confirmed direction reversal/decay or opposing OFI+imbalance+microprice; profit giveback with adverse factor, or >=15s momentum stall+direction fade. Fresh scores <=1s; confirmation only on new scores with no >1s gap; max60/120s independent of8s label.',
        resources=dict(gpu='RTX5060Ti', torch_threads=4, replay_workers=3),
        independent_unseen=False, production_policy='cash', code=code, protected=protected)
    dump(path, plan)
    return plan
