"""Causal post-entry profit harvesting on the unchanged v49 entry pools."""
from pathlib import Path
import sys,time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'research_v49'))
from common49 import *
from common49 import OUT as V49
from stack49 import signals

OUT=WORKSPACE/'04_实验结果/v50_建仓后盈利兑现策略'
DOC=WORKSPACE/'02_研究文档/v50'
INTERNAL=['2026-06-18','2026-06-22']
ENTRY_POLICY='tp600_sl1000_h120'
for p in [OUT,DOC,OUT/'runs',OUT/'paired',OUT/'plots']:p.mkdir(exist_ok=True,parents=True)

def policies():
    def make(family,take,stop,horizon,arm=None,back=None):
        value=lambda v:'none' if v is None else str(v)
        return dict(id=f'{family}_t{value(take)}_s{value(stop)}_h{horizon}_a{value(arm)}_b{value(back)}',
                    family=family,take=take,stop=stop,horizon=horizon,arm=arm,back=back,reverse=False,confirm=0.)
    out=[make('original',600,1000,120)]
    for horizon in [30,60,120]:
        for stop in [None,400,700,1000]:
            out.append(make('first_positive',.01,stop,horizon))
            out.append(make('timeout',None,stop,horizon))
    for take in [180,280,480,600]:
        for stop in [400,700,1000]:
            for horizon in [60,120]:out.append(make('target',take,stop,horizon))
    for arm in [180,280,480]:
        for back in [100,200]:
            for stop in [700,1000]:
                for horizon in [60,120]:out.append(make('trailing',None,stop,horizon,arm,back))
    assert len(out)==73
    return out

def effective(policy):
    p=policy.copy()
    for key in ['take','stop','arm','back']:
        p[key]=p[key]/100 if p[key] is not None else (float('inf') if key=='stop' else None)
    return p

def frame(phase):
    return pd.read_parquet(V49/'predictions'/f'combined_{ENTRY_POLICY}_{phase}.parquet')

def entry(f,threshold):
    return signals(f,dict(family='ridge100',threshold=threshold,confirm=True))

def freeze():
    sources=[V49/'predictions'/f'combined_{ENTRY_POLICY}_{phase}.parquet' for phase in [*INTERNAL,'final']]
    sources += [V49/'selection_frozen.json',V49/'audit.json',V49/'prediction_metrics.csv',ROOT/OLD['books_path'],Path(execution.__file__),Path(independent.__file__)]
    sources += sorted((V49/'models').glob('*final.joblib'))
    plan=dict(version='v50',train_dates=TRAIN,test_dates=TEST,internal_exit_selection=INTERNAL,
        models='Reuse frozen v49 five-day base models and forward Ridge net forecasts. No new fit, no entry changes; side direction>.5 and expected policy net>0 or50.',
        scope='Test causal post-entry rules on all original candidate timestamps. No120s thinning. Compare paired isolated entries separately from one-position actual account replays.',
        policies=policies(),thresholds=[0,50],
        prices='Delayed native ask buys/bid sells, one-lot quote depth. Open20 close0 plus0.5tick each side,120CNY fixed plus bid/ask spread; stops/takes/trailing based on liquidation net.',
        timing='Primary engine preserved: timeout from decision, exits fill at first quote after trigger+100ms. Slip1 and500ms use full replay. First-positive trigger is net>.0 at a seen quote; no hindsight maximum.',
        gaps='Keep all entries, including paths with gaps. Report late exits and max quote gaps; never drop losing/gapped trades from account results.',
        selection='For each threshold/family, prefer >=3 trades on BOTH internal dates; rank min daily net +.25 total net -.25 max daily MTMDD, tie fewer total trades/id. Original is control. Freeze family winners and global diagnostic before test replay.',
        official='At least3 trades and positive net on each internal date, both pooled stress nets positive, no unresolved. Cash otherwise. Do not promote based on test outcomes.',
        execution='Original single-position one-lot executor, pending+actual<=1<=10,2s post-close cooldown,30/day,2000 daily MTM stops further entries, not forced close.',
        limitation='Seven historical dates reused including previous tests. This is an exit-only development comparison. Frozen expected-net score describes original policy, not a calibrated EV for each new exit.',
        inputs={str(p):digest(p) for p in sources})
    path=OUT/'plan.json'
    if path.exists():assert read(path)==plan
    else:dump(path,plan)
    return plan
