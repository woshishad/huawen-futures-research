"""Open-ended prediction-driven exits with a ten-lot cap."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'research_v52'))
from common52 import *
from common52 import OUT as V52

OUT=WORKSPACE/'04_实验结果/v53_无时间限制预测持仓'
DOC=WORKSPACE/'02_研究文档/v53'
for folder in [OUT,DOC,OUT/'runs',OUT/'paired',OUT/'plots']:
    folder.mkdir(parents=True,exist_ok=True)

HORIZON=None
BASE_OPEN=dict(id='price_open',family='price_only',take=None,stop=1000,arm=None,back=None,
               horizon=None,reverse=False,confirm=0.)

def policies():
    out=[BASE_OPEN.copy()]
    for count,seconds in [(2,.5),(3,1.),(4,2.)]:
        for probability in [.5,.55]:
            p=dict(BASE_OPEN,id=f'cont_n{count}_s{seconds:g}_p{probability:g}',family='continuous',
                   reverse=True,confirm=seconds,min_count=count,probability=probability,max_gap=1.,quote_fresh=1.,state=False)
            out.append(p)
            if (count,seconds,probability) in [(2,.5,.5),(2,.5,.55),(3,1.,.5),(3,1.,.55)]:
                for profile,loss,deteriorate,arm,back in [('sensitive',400,200,180,100),('patient',700,300,280,200)]:
                    out.append(dict(p,id=p['id']+'_'+profile,family='state',state=True,profile=profile,
                        loss_cny=loss,deterioration_cny=deteriorate,profit_arm_cny=arm,giveback_cny=back,
                        require_book=False,book_votes=2))
    assert len(out)==15
    return out

def effective_open(policy):
    p=policy.copy()
    for key in ['take','stop','arm','back']:
        p[key]=p[key]/100 if p[key] is not None else (float('inf') if key=='stop' else None)
    return p

def freeze():
    paths=[V49/'models_frozen.json',V49/'audit.json',V49/'prediction_metrics.csv',
           V51/'plan.json',V51/'audit.json',V51/'selection_frozen.json',ROOT/OLD['books_path']]
    paths += [V49/'predictions'/f'combined_{ENTRY_POLICY}_{d}.parquet' for d in [*INTERNAL,'final']]
    paths += [Path(__file__).resolve().parents[1]/'research_v52'/'portfolio52.py']
    paths += [Path(__file__).parent/name for name in ['common53.py','execution53.py','reference53.py','portfolio53.py','run53.py','test53.py']]
    plan=dict(version='v53',created_ns=time.time_ns(),train_dates=TRAIN,test_dates=TEST,selection_dates=INTERNAL,
        independent_unseen=False,max_simultaneous_positions=MAX_POSITIONS,thresholds=[0,50],policies=policies(),
        supersedes='v52 planned 300/600/1200 second horizons; user changed requirement to no artificial holding-time upper/lower bound before v52 replay.',
        intent='After entry, every available new direction prediction updates hold/exit state. No5/10/20-minute timeout and no minimum holding-time rule. Keep only hard price stop, causal continuous opposite confirmation and state gate.',
        entry='Frozen v49 Ridge100 side EV and same-side direction probability>0.5. All original candidate timestamps retained; no120-second thinning.',
        exits='No fixed take-profit and no artificial horizon. Hard liquidation stop1000CNY remains. For prediction exits, opposite probability must persist for count+duration, then current loss deterioration or observed peak giveback must hold. Direction recovery, stale quote or gaps reset confirmation.',
        market_boundary='Because the data has separate sessions and no overnight order book, a position is flattened at each session close minus two seconds if no causal stop/reversal has occurred. This is a market-data boundary, not a strategy holding-time cap.',
        portfolio='At each decision, accepted pending plus filled positions<10; every order one lot.100ms delayed quote fills,2s global post-close cooldown,30/day cap,2000CNY MTM stop for new entries. Actual positions are never forced by a 5/10/20-minute timer.',
        costs='Ask buys/bid sells; open20,close0,half tick each side, fixed round-trip120CNY plus spread. Stress each side one tick and500ms latency.',
        selection='Only18/22 choose confirmation/state rule per threshold, rank active>=3 each day then min day net+.25 pooled net-.25 max daily MTMDD. Freeze before23/24. Positive internal base and both stress days required for official; otherwise cash.',
        model='No new predictor fit. Final v49 model includes all five train dates and is shared on23/24. Its entry EV was trained for H120, so open-ended exit performance is explicitly an exit-policy mismatch.',
        labels='Existing within5/8/10-second opportunity labels remain unchanged; no long-horizon target is substituted.',
        audit='Independent open-ended resolver, portfolio capacity, prefix invariance, quote-grid/bid-ask/one-lot and ledger checks.',
        caveat='All dates were previously researched;23/24 are historical development validation, not untouched data. No future maximum or profitability label enters the exit decision.',
        inputs={str(p):digest(p) for p in paths})
    path=OUT/'plan.json'
    if path.exists():
        oldplan=read(path);plan['created_ns']=oldplan['created_ns'];assert oldplan==plan
    else:dump(path,plan)
    return plan
