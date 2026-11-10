"""Frozen, paired Donchian-entry experiment using the existing five-day models."""
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'research_v45'))
from common45 import *
from common45 import OUT as V45

OUT = WORKSPACE / '04_实验结果/v46_通道突破三组对照'
DOC = WORKSPACE / '02_研究文档/v46'
LOG = WORKSPACE / '06_运行日志/v46'
SOURCE = Path(__file__).parent
GROUPS = {'G1': '通道突破', 'G2': '突破＋机会幅度', 'G3': '突破＋机会幅度＋方向'}
SCENARIOS = ['base', 'slip1', 'latency500']


def folders():
    for p in [OUT, DOC, LOG, OUT/'runs', OUT/'plots']:
        p.mkdir(parents=True, exist_ok=True)


def freeze():
    folders()
    prediction_paths = [V45/'predictions/M1_routed_final.parquet'] + [
        V44/'predictions'/f'M1_routed_{phase}.parquet'
        for phase in ['2026-06-17', '2026-06-18', 'final']]
    model_paths = [V45/'models'/f'{name}.joblib' for name in
                   ['base_catboost', 'base_xgboost', 'base_lightgbm', 'L1_xgboost_515']]
    inputs = prediction_paths + model_paths + [ROOT/OLD['books_path'], V45/'plan.json']
    plan = dict(version='v46', train_dates=TRAIN_DATES, validation_dates=TEST_DATES,
        internal_selection_dates=OOF_DATES, independent_unseen=False,
        model='Reuse v45 M1_routed: Cat direction, XGB magnitude and L1 opportunities, LGB RV. All final component models include five training dates; same frozen models for both validation dates. No new model fitting.',
        channel='30 completed wall-clock one-second bins, each containing >=1 observed quote; max/min midpoint across all quotes in these bins. Current unfinished second excluded. Reset after >2s gap and at session boundary. One-tick breakout cushion. Fresh outside-region crossing with same-direction price move; shared exact model timestamp domain for all three groups. No future label validity masks.',
        groups=GROUPS,
        entry='G1: fresh channel event only. G2: G1 and mean of5/8/10s within-path1.5C opportunity probabilities >=q and ten-second predicted same-side max excursion >a*C. G3: G2 and same-side endpoint direction winner with probability>=.45.',
        grid=dict(opportunity_p=[.15,.275,.4], magnitude_multiple=[1.2,1.5],take_multiple=[.25,.5,1.,1.5],adverse_multiple=[.25,.5,1.]),
        selection='17/18/22 only. First choose12TP/SL pairs on G1 to obtain SHARED exits. At shared exits select G2 q/a from6configs; G3 shares q/a and adds fixed.45 direction confirmation. Then optimize exits separately for G2/G3 with their entry thresholds fixed; report this SECONDARY comparison separately. Rank active/no unresolved,all-days-positive,totalnet-.25sumdailyMTMdrawdown,then lower risk/smallerTP/higherq. No grid trade: defaultq.275/a1.5. No holdout reselection.',
        execution='Price-only TP=t*decisionC net, SL=initial liquidation net-s*decisionC; optimize t/s on firstfive training pool. deadline60s after decision, close10s before session end; stale common prediction timeline>2s risk exit. No model reversal or EV-proxy exits. 20s spacing,max15newlots/day,day marked-loss2000 stops new orders and cancels pending; no opposing opens; gross actual+pending<=10; every order1lot. Closes consume displayed depth before opens. Fees open20 close0; base slippage .5tick each side and100ms; maxspread3ticks. No inherited EV gate: all three are paired research ablations.',
        stresses='Per-side total slippage1tick, or500ms latency; full replay including changed cost-based gates and risk thresholds. Fixed-trades extra100CNY reported separately.',
        official='Training-only admission: every internal day8-12newlots and positive net, no unresolved, both internal stress totals positive. Otherwise cash. Holdout outcomes never used to select/reselect.',
        inputs={str(p.resolve().relative_to(WORKSPACE)): digest(p) for p in inputs})
    p = OUT/'plan.json'
    if p.exists():
        assert read(p) == plan, 'Frozen plan changed'
    else:
        dump(p, plan)
    return plan


def recipe(group, q=.275, amplitude=1.5, take=.5, adverse=.5):
    return dict(id=f'{group}_q{q:g}_a{amplitude:g}_tp{take:g}_sl{adverse:g}', group=group, model='M1_routed',
                direction_p=.45, cost_p=float(q), amplitude_multiple=float(amplitude),
                policy='matched60', spacing=20, daily_cap=15, adverse=float(adverse),
                take_multiple=float(take), weak_exit=False, dedup=False, require_ev=False)
