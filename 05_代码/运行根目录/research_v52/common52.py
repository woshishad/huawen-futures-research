"""Five/ten/twenty minute post-entry exits with a ten-lot portfolio cap."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'research_v51'))
from common51 import *
from common51 import OUT as V51
from execution51 import resolve
from reference51 import one as reference_one

OUT=WORKSPACE/'04_实验结果/v52_5至20分钟十手持仓'
DOC=WORKSPACE/'02_研究文档/v52'
for folder in [OUT,DOC,OUT/'runs',OUT/'paired',OUT/'plots']:
    folder.mkdir(parents=True,exist_ok=True)

HORIZONS=[300,600,1200]
MAX_POSITIONS=10
DAILY_LIMIT=30
BASE_PARAMS=dict(take=600,stop=1000,arm=None,back=None,reverse=False,confirm=0.)

def policies():
    out=[]
    for horizon in HORIZONS:
        out.append(dict(BASE_PARAMS,id=f'price_h{horizon}',family='price_only',horizon=horizon))
        # The v51 persistence/state choice is retained as a causal exit ablation at each horizon.
        out.append(dict(BASE_PARAMS,id=f'cont_h{horizon}',family='continuous',horizon=horizon,
                        reverse=True,confirm=.5,min_count=2,probability=.5,max_gap=1.,quote_fresh=1.,state=False))
        out.append(dict(BASE_PARAMS,id=f'state_sensitive_h{horizon}',family='state',horizon=horizon,
                        reverse=True,confirm=.5,min_count=2,probability=.5,max_gap=1.,quote_fresh=1.,state=True,
                        profile='sensitive',loss_cny=400,deterioration_cny=200,profit_arm_cny=180,giveback_cny=100,
                        require_book=False,book_votes=2))
        out.append(dict(BASE_PARAMS,id=f'state_patient_h{horizon}',family='state',horizon=horizon,
                        reverse=True,confirm=.5,min_count=2,probability=.55,max_gap=1.,quote_fresh=1.,state=True,
                        profile='patient',loss_cny=700,deterioration_cny=300,profit_arm_cny=280,giveback_cny=200,
                        require_book=False,book_votes=2))
    assert len(out)==12
    return out

def effective(policy):
    p=policy.copy()
    for key in ['take','stop','arm','back']:
        p[key]=p[key]/100 if p[key] is not None else (float('inf') if key=='stop' else None)
    return p

def freeze():
    paths=[V49/'models_frozen.json',V49/'audit.json',V49/'prediction_metrics.csv',
           V51/'plan.json',V51/'audit.json',V51/'selection_frozen.json',ROOT/OLD['books_path']]
    paths += [V49/'predictions'/f'combined_{ENTRY_POLICY}_{d}.parquet' for d in [*INTERNAL,'final']]
    paths += [Path(__file__).parent/name for name in ['common52.py','portfolio52.py','reference52.py','run52.py','audit52.py','report52.py','test52.py']]
    plan=dict(version='v52',created_ns=time.time_ns(),train_dates=TRAIN,test_dates=TEST,selection_dates=INTERNAL,
        independent_unseen=False,horizons=HORIZONS,max_simultaneous_positions=MAX_POSITIONS,thresholds=[0,50],policies=policies(),
        intent='Replace the 120-second maximum with 300/600/1200 seconds and permit at most ten simultaneous one-lot positions. Keep continuous opposite confirmation and causal holding-state gates.',
        entry='Frozen v49 Ridge100 side EV and same-side direction probability>0.5. All original candidate timestamps retained; no 120-second thinning.',
        model='No new predictor fit. Final v49 model includes all five train dates; same model on23/24. Entry score was trained for TP600/SL1000/H120 and is reused; this horizon mismatch is reported.',
        exits='TP600/SL1000 in liquidation net. Single opposite forecast is only a warning. State exits require two opposite forecasts, at least0.5s, max1s gaps, then loss deterioration or peak giveback. Price exits win same timestamp.',
        portfolio='At every decision, accepted pending plus filled positions must be<10. Each accepted order is one lot. Entry fills at first quote after100ms within2s; exits fill at first quote after100ms. A2s global post-close cooldown is retained; daily30-entry cap and2000CNY MTM stop remain.',
        costs='Ask buys/bid sells; open20,close0,half tick each side, fixed round-trip120CNY plus spread. Stress replays each side one tick and500ms latency.',
        selection='Select horizon/family per threshold on18/22 only: both days at least3 entries first, then min day net+.25 pooled net-.25 max day MTMDD, fewer trades/id. Freeze before23/24. Official requires positive base and both stresses on both internal days; otherwise cash.',
        audit='Independent portfolio event loop, prefix truncation, candidate-entry equality, max position, bid/ask grid, one-lot fills, and ledger checks.',
        labels='Existing within5/8/10-second opportunity labels remain unchanged; no horizon-end short labels are substituted.',
        caveat='All seven dates were previously researched;23/24 are fixed historical development validation, not untouched data. No future path maximum or profitability label enters exits.',
        inputs={str(p):digest(p) for p in paths})
    path=OUT/'plan.json'
    if path.exists():
        oldplan=read(path);plan['created_ns']=oldplan['created_ns'];assert oldplan==plan
    else:dump(path,plan)
    return plan
