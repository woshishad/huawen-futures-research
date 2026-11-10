"""v47: historical rule confirmation layered on the frozen v45 model."""
from pathlib import Path
import sys, json, hashlib, time
import numpy as np
import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'research_v45'))
from common45 import *  # noqa: F401,F403
from common45 import OUT as V45
from experiment45 import oof as v45_oof

OUT = WORKSPACE / '04_实验结果/v47_规则确认模型改进'
DOC = WORKSPACE / '02_研究文档/v47'
LOG = WORKSPACE / '06_运行日志/v47'
SOURCE = Path(__file__).parent
V43 = ROOT / 'research_v43'
V44 = ROOT / 'research_v44'
V44_FEATURES = WORKSPACE / '04_实验结果/v44_多期限标签与成本匹配改进/features_5s.npy'
V43_META = WORKSPACE / '04_实验结果/v43_传统机器学习十秒三任务/metadata.parquet'
TRAIN_DATES = ['2026-06-15','2026-06-16','2026-06-17','2026-06-18','2026-06-22']
TEST_DATES = ['2026-06-23','2026-06-24']
OOF_DATES = ['2026-06-17','2026-06-18','2026-06-22']
RULE_FEATURES = {
    'momentum_1s': 20,
    'ofi1_1s': 53,
    'imbalance_l1': 1,
    'weighted_imbalance': 8,
    'momentum_5s': 28,
}
PRED = ['p_down','p_flat','p_up','p_cost_short','p_cost_long',
        'return10_bps','max_up10_bps','max_down10_bps','rv10_bps']
SCENARIOS = ['base','slip1','latency500']

def folders():
    for p in [OUT, DOC, LOG, OUT/'runs', OUT/'models', OUT/'predictions', OUT/'plots']:
        p.mkdir(parents=True, exist_ok=True)

def dump(p, obj):
    def default(v):
        if isinstance(v, (np.ndarray,)): return v.tolist()
        if isinstance(v, np.generic): return v.item()
        if isinstance(v, Path): return str(v)
        raise TypeError(type(v).__name__)
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=default, allow_nan=False) + '\n')

def read(p): return json.loads(Path(p).read_text())

def csv(p, frame): frame.to_csv(p, index=False, encoding='utf-8-sig')

def digest(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(b)
    return h.hexdigest()

def rule_frame(frame):
    """Add only causal current factor rules to a v45 prediction frame."""
    x = np.load(V44_FEATURES, mmap_mode='r')
    # v45 label_row is the row in v43 metadata and hence the row in features_5s.
    rows = frame.label_row.to_numpy(np.int64)
    vals = np.asarray(x[rows, :515], dtype=np.float64)
    names = list(RULE_FEATURES)
    a = np.column_stack([vals[:, RULE_FEATURES[n]] for n in names])
    # The five values are all known at the decision timestamp.  A zero value is
    # treated as neutral and does not count for either side.
    p = frame[['p_down','p_flat','p_up']].to_numpy(float)
    winner = p.argmax(axis=1)
    sign = np.where(winner == 2, 1, np.where(winner == 0, -1, 0))
    aligned = sign[:, None] * a
    # A zero factor is neutral.  It must not be counted as agreement with
    # either side; only a strictly positive signed value is a directional vote.
    votes = (aligned > 1e-12).sum(axis=1)
    active = (np.abs(a) > 1e-12).sum(axis=1)
    # Historical v18 hard filter: one-second momentum and one-second OFI must
    # point in the predicted direction.  Flat predictions never pass.
    hard = (sign != 0) & (aligned[:, 0] > 1e-12) & (aligned[:, 1] > 1e-12)
    # Vote count is intentionally retained as a separate, more conservative
    # robustness branch; neutral zero values are acceptable.
    out = frame.copy()
    out['model_sign'] = sign.astype(np.int8)
    out['rule_votes'] = votes.astype(np.int8)
    out['rule_active'] = active.astype(np.int8)
    out['rule_hard'] = hard.astype(np.int8)
    out['rule_vote3'] = ((sign != 0) & (votes >= 3)).astype(np.int8)
    return out

def load_frames():
    internal = rule_frame(v45_oof('M1_routed'))
    final = rule_frame(pd.read_parquet(V45/'predictions/M1_routed_final.parquet'))
    assert set(internal.trade_date) == set(OOF_DATES)
    assert set(final.trade_date) == set(TEST_DATES)
    assert set(internal.ts_ns).isdisjoint(set(final.ts_ns))
    return internal, final

def recipe(name, rule_mode='none', direction_p=.45, cost_p=.275,
           exit_mode='matched60'):
    return dict(id=name, model='M1_routed', rule_mode=rule_mode,
                direction_p=float(direction_p), cost_p=float(cost_p),
                exit_mode=exit_mode, horizon=60, spacing=20, daily_cap=15,
                cap=10, take_multiple=.5, adverse=.5, fixed_take_cny=200.,
                fixed_stop_cny=1000.)

def freeze():
    folders()
    files = [V45/'predictions/M1_routed_final.parquet', V45/'plan.json',
             V44_FEATURES, V43_META, ROOT/OLD['books_path']]
    plan = dict(
        version='v47', train_dates=TRAIN_DATES, validation_dates=TEST_DATES,
        internal_selection_dates=OOF_DATES, independent_unseen=False,
        base_model='Reuse v45 M1_routed. Its final components include all five training dates and are frozen for both validation dates.',
        improvement='Layer causal rule confirmation on the existing direction/opportunity signal. hard = predicted direction agrees with momentum_1s and ofi1_1s; vote3 = at least three of momentum_1s,ofi1_1s,imbalance_l1,weighted_imbalance,momentum_5s agree. No future labels enter the rule gate.',
        vote_zero_handling='A zero factor is neutral and contributes no directional vote; hard and vote3 use strict signed agreement (>0 after multiplying by the predicted direction).',
        branches=['M1_baseline','H1_direction_p05','H2_rule_hard','H3_rule_vote3'],
        exits='matched60 keeps current cost-scaled 0.5C take and 0.5C additional stop. historical60 reproduces the earlier structure: 2 jumps (=200 CNY) net take, 10 jumps (=1000 CNY) net stop, 60s safety cap. No reverse or weak-edge exit.',
        grid={'direction_p':[.45,.50], 'cost_p':[.225,.250,.275], 'rule_modes':['none','hard','vote3'], 'exit_modes':['matched60','historical60']},
        selection='Only OOF dates 17/18/22 choose the pre-registered finite comparison. Prefer all internal days positive, then net - 0.25*sum daily MTM drawdown; validation dates never select parameters.',
        execution='ask-open/bid-close for long and bid-open/ask-close for short; base open20/close0 and 0.5 tick each side,100ms; one-lot orders, actual+pending <=10,20s spacing,max15 opens/day, daily MTM stop2000, max spread3 ticks.',
        stresses='Full replays with one tick per side and 500ms latency; not fixed-cost arithmetic only.',
        inputs={str(p.relative_to(WORKSPACE)): digest(p) for p in files})
    p = OUT/'plan.json'
    if p.exists(): assert read(p) == plan, 'Frozen v47 plan changed'
    else: dump(p, plan)
    return plan
