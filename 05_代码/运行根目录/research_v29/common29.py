"""User-specified cost scenario; frozen predictors and historical artifacts stay intact."""
from pathlib import Path
import sys
from dataclasses import dataclass,asdict,replace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'research_v28'))
from common28 import (WORKSPACE,DATES,META,SIDES,TICK,TICK_VALUE,OLD,np,pd,joblib,
    read,dump,digest,csv,eligible,statistics,forecast,EARLY,CONTROLS,V26,V21,V20,V27,
    POLICIES as PREVIOUS_POLICIES,PAIRS,book_arrays)
from market import Execution as HistoricalExecution

SOURCE=Path(__file__).parent
OUT=WORKSPACE/'04_实验结果/v29_半跳滑点开20平0'
DOC=WORKSPACE/'02_研究文档/v29'
LOG=WORKSPACE/'06_运行日志/v29'
DELIVERY=WORKSPACE/'01_研究总览/面试研究报告_新成本'
V28=WORKSPACE/'04_实验结果/v28_持仓滚动方向退出'
POLICIES={'fixed8':dict(PREVIOUS_POLICIES['fixed60'],horizon=8),**PREVIOUS_POLICIES}


@dataclass(frozen=True)
class Costs:
    open_cny:float=20.
    close_cny:float=0.
    slip_ticks:float=.5

    def __post_init__(self):
        if not np.isfinite([self.open_cny,self.close_cny,self.slip_ticks]).all() or min(self.open_cny,self.close_cny,self.slip_ticks)<0:
            raise ValueError('Costs must be finite and nonnegative.')

    @property
    def fee(self):return self.open_cny+self.close_cny

    @property
    def slippage(self):return 2*self.slip_ticks*TICK_VALUE


COST=Costs()
# Slippage is charged in cash; exchange quote prices remain on their native tick grid.
EX=HistoricalExecution(**{**OLD['execution'],'slip_ticks':0})


def models():
    return sorted(set(CONTROLS)|{r['id'] for r in read(V27/'model_selection.json')['roles'].values()})


def scenarios(name):
    if name=='base':return EX,COST
    if name=='latency500':return replace(EX,latency=.5),COST
    if name=='extra_half_tick':return EX,replace(COST,slip_ticks=1.)
    if name=='extra_fee20':return EX,replace(COST,open_cny=40.)
    raise ValueError(name)


def recipes():
    items=[]
    for mid in models():
        items.extend(dict(model=mid,source='stack_rules',variant='direction',policy=p) for p in POLICIES)
        items.extend(dict(model=mid,source='stack_rules',variant=v,policy='fixed60') for v in ['past_amplitude','predicted_amplitude'])
    for src in ['stack_rules','cat','gru']:
        for p in ['fixed8','fixed60','fixed120']:
            items.append(dict(model='none',source=src,variant='base',policy=p))
    for r in items:r['id']=f"{r['source']}_{r['model']}_{r['variant']}_{r['policy']}"
    return items


def signals(source,mid,variant,phase):
    f=pd.read_parquet(V20/'signals'/f'{source}_positive_{phase}.parquet')[META+['pred_long','pred_short']].copy()
    if variant=='base':return f
    pred=forecast(mid,phase).set_index('ts_ns').loc[f.ts_ns]
    preferred=f.pred_long.to_numpy()>=f.pred_short.to_numpy()
    for side,p,mask in [('long','p_up',preferred),('short','p_down',~preferred)]:
        allowed=mask&(pred[p].to_numpy()>.5)
        if variant!='direction':
            col='past_range8' if variant=='past_amplitude' else 'predicted_range8'
            allowed&=pred[col].to_numpy()>=f.spread.to_numpy()+2*COST.slip_ticks+COST.fee/TICK_VALUE+1.
        f[f'pred_{side}']=np.where(allowed,f[f'pred_{side}'],-1.)
    return f


def freeze():
    for folder in [OUT,DOC,LOG,DELIVERY,OUT/'trades',OUT/'signals',OUT/'paired',OUT/'labels',OUT/'rendered']:
        folder.mkdir(parents=True,exist_ok=True)
    code={p.name:digest(p) for p in [SOURCE/'common29.py',SOURCE/'execution29.py',SOURCE/'run29.py']}
    path=OUT/'plan.json'
    if path.exists():
        p=read(path)
        if p['code']!=code:
            fix=read(OUT/'implementation_correction.json')
            assert fix['code_before']==p['code'] and fix['code_after']==code
            assert not fix['policy_changed']
        return p
    protected=read(V28/'plan.json')['protected'].copy()
    for folder in [V27,V28]:
        manifest=folder/'本轮最终清单.json'
        protected.update(read(manifest));protected[str(manifest.relative_to(WORKSPACE))]=digest(manifest)
    for name,h in protected.items():assert digest(WORKSPACE/name)==h,name
    inputs=[ROOT/OLD['books_path']]
    inputs.extend(V20/'signals'/f'{s}_positive_{phase}.parquet' for s in ['cat','gru','stack_rules'] for phase in [EARLY[-1],'final'])
    p=dict(version='v29',costs=asdict(COST),execution=asdict(EX),recipes=recipes(),policies=POLICIES,
        origin='User changed requirements: each execution0.5 tick slippage, open20 CNY, close0 CNY. User scenario, not a retroactive claim about historical exchange fees.',
        accounting='Native bid/ask fill price; separate50 CNY slippage per execution, total100; net=quote gross-open fee-close fee-open slippage-close slippage. Costs included in every price exit and MTM.',
        models='Frozen v27 direction models and v16/v18 profit models. No new training. Original profit-model labels/features retain old cost; scores are conservative admission scores, NOT calibrated new-cost expected return. No automatic +3.6 tick shift.',
        signals='Same positive admission and preferred-direction>.5. Amplitude threshold recomputed for new cost. Cash costs never enter direction labels.',
        selection='Freeze all scenarios now. Select exit on June18 only, >=3 trades, no unresolved; maximize net-.25*MTMdd, ties fixed policy/name. Evaluate June22-24 afterward. Descriptive only: seven dates reused.',
        stress=['base','latency500','extra_half_tick','extra_fee20'],
        code=code,protected=protected,inputs={str(p.resolve().relative_to(WORKSPACE)):digest(p) for p in inputs},
        independent_unseen=False,production_policy='cash')
    dump(path,p);return p
