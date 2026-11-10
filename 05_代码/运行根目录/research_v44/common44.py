"""Finite, historical-forward v44 improvement experiment."""
from pathlib import Path
import sys, time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'research_v43'))
from common43 import *
from common43 import OUT as BASE, load as load43, split as split43
OUT=WORKSPACE/'04_实验结果/v44_多期限标签与成本匹配改进'
DOC=WORKSPACE/'02_研究文档/v44'
LOG=WORKSPACE/'06_运行日志/v44'
HORIZONS=[5,8,10]
MULTIPLES=[1.2,1.5,1.7]
for p in [OUT,DOC,LOG,*[OUT/n for n in ['models','predictions','checkpoints','runs','plots','explanations']]]:p.mkdir(parents=True,exist_ok=True)

def freeze():
    plan=dict(version='v44',seed=SEED,independent_unseen=False,folds=FOLDS,
        inputs={str(p.relative_to(WORKSPACE)):digest(p) for p in [BASE/'metadata.parquet',BASE/'labels.parquet',BASE/'plan.json',V38/'feature_catalog.csv']},
        stages=['S0 reuse all 11 families and 2 blends','S1 frozen Cat/XGB/LGB with cost matched execution',
                'L1 Cat/XGB pooled ordered 4-class path magnitude for 5/8/10s and both sides',
                'L2 Cat/XGB pooled executable 5/8/10s net-positive classifier and net/C regressor',
                'F1 early-selected branch/model: 32/64 factors,64 with 12 interactions,64 sparse linear',
                'M1 early-selected branch: small equal/routed blend'],
        sampling='first point per 2s causal bucket before label mask; at most 8000 uniformly spaced fitting anchors; historical calibration split 50/50 with 180s embargo between probability calibration and EV policy calibration; no future-mask entry filtering',
        features='reuse 515 factors and causal 5s summaries (2060 columns); source internal 120/180s statistics retained; fit-only correlation ranking and redundancy reduction',
        budget='Cat180 depth3 and XGB180 depth3; pooled horizon/side inputs; regression paired only for L2; identical budgets across factor ablations',
        labels='L1 midpoint within-horizon strict >1.2/1.5/1.7 current cost, ordered bins. L2 100ms entry/exit delay, actual bid/ask and depth; TP=.5C net, SL=initial liquidation net-.5C; horizon timeout for supervised label only; actual strategy safety60s with optional dynamic weak-edge exit after10s',
        execution='every order1lot, gross positions+pending<=10; max15entries/day,dayMTMstop2000; close priority shared displayed volume; no hedge entries against open opposite lots; cost20 fees+0.5tick each side; spread embodied in bid/ask',
        choices='historical event-frequency targets8/12/15 per day,20s spacing; probability floor.15; direction>=.45; historical conditional net EV>0; 3.5C return outliers clipped ONLY in calibration mean; full realized net always untrimmed',
        strategy_selection='June17/18 only. Gate each day8-12 entries and positive net,zero unresolved; ranking qualified,active,totalnet-.25sumdayDD; no final reselection. Calibration EV is finite10s proxy,not guarantee of 60s policy profit',
        final_stresses=['base','slip1','latency500','fixed_trades_plus100'],
        official='cash unless early selected candidate passes daily profitability/frequency and both early stress replays remain positive',
        continuation='rule continuation and reverse exits; no learned holding state model without enough independent forward positions')
    plan=json.loads(json.dumps(plan))
    p=OUT/'plan.json'
    if p.exists():assert read(p)==plan
    else:dump(p,plan)
    return plan

def partitions(meta,y,phase):
    fit,cal,test=split43(meta,y,phase)
    if len(fit)>8000:fit=fit[np.linspace(0,len(fit)-1,8000,dtype=int)]
    cut=len(cal)//2;prob,policy=cal[:cut],cal[cut:]
    start=int(meta.ts_ns.iloc[policy[0]])
    prob=prob[(meta.ts_ns.iloc[prob].to_numpy()+180*NS<start)&(y.last_ns.iloc[prob].to_numpy()+10*NS<start)]
    return fit,prob,policy,test

def key(side,h):return f'{side}_{h}'

def load():
    m,y=load43();z=pd.read_parquet(OUT/'labels.parquet');return m,y,z
