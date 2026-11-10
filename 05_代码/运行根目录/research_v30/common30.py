"""New-cost learning, executable policy targets, train-only feature selection."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'research_v29'))
from common29 import (WORKSPACE,DATES,META,SIDES,TICK,TICK_VALUE,OLD,np,pd,joblib,
    read,dump,digest,csv,eligible,statistics,forecast,EARLY,COST,EX,Costs,scenarios,book_arrays,
    OUT as V29,signals as legacy_signals)
from common16 import FEATURES,context,day_weights
from execution29 import resolve,simulate
OUT=WORKSPACE/'04_实验结果/v30_ABCD新成本训练与持仓价值'
DOC=WORKSPACE/'02_研究文档/v30'
DELIVERY=WORKSPACE/'01_研究总览/面试研究报告_ABCD'
LOG=WORKSPACE/'06_运行日志/v30'
HORIZONS=[8,30,60,120]
TARGETS=[f'h{h}_{s}' for h in HORIZONS for s in SIDES]
FOLDS={'2026-06-17':(DATES[:2],DATES[2:3]),'2026-06-18':(DATES[:3],DATES[3:4]),'final':(DATES[:4],DATES[4:])}
SPECS={
 'full_d5_n700':dict(view='full',depth=5,iterations=700,learning_rate=.03),
 'top128_d5_n700':dict(view='top128',depth=5,iterations=700,learning_rate=.03),
 'top64_d5_n700':dict(view='top64',depth=5,iterations=700,learning_rate=.03),
 'full_d3_n500':dict(view='full',depth=3,iterations=500,learning_rate=.025),
 'full_d7_n1000':dict(view='full',depth=7,iterations=1000,learning_rate=.015),
 'no_book_d5_n700':dict(view='no_book',depth=5,iterations=700,learning_rate=.03),
 'no_flow_d5_n700':dict(view='no_flow',depth=5,iterations=700,learning_rate=.03),
}
STATE_NAMES=['side','age','net','peak','drawdown','remaining','entry_spread']

def policy(h):return dict(horizon=h,take=2.,stop=10.,arm=None,back=None,reverse=False,confirm=0.)

def folders():
 for p in [OUT,DOC,DELIVERY,LOG,*[OUT/x for x in ['models','predictions','trades','signals','checkpoints','rendered']]]:p.mkdir(parents=True,exist_ok=True)

def group(name):
 if any(x in name for x in ['flow','ofi','volume','turnover','oi_','churn','replenish','depletion','toxic','trade_activity','burst']):return 'flow'
 if any(x in name for x in ['imbalance','pressure','depth','spread','sweep','uncovered','bid_','ask_','micro','book','concentration','entropy','gap_asymmetry','distance_diff','top_']):return 'book'
 if any(x in name for x in ['age','session','gap','interval','history','clock']):return 'time'
 return 'price'

def cost_factors(x):
 """Exact algebraic update; nonlinear cost excess is rebuilt from raw past factors."""
 x=np.array(x,dtype=np.float32,copy=True);idx={n:i for i,n in enumerate(FEATURES)}
 spread=x[:,idx['spread']].astype(float);ratio=(spread+4.8)/(spread+1.2)
 linear=['v7_cost_pressure','v7_cost_vol_ratio']
 linear += [f'v8_{n}_{h}' for h in [3,10,30] for n in ['move_cost','vol_cost','pressure_vol']]
 linear += [f'v9_vol_cost_{h}' for h in [15,30,60,120]]
 linear += [f'v13_{n}_{h}' for h in [60,180] for n in ['trend_cost','build_trend','unwind_trend','vwap_distance','above_prior_high','below_prior_low']]
 linear += ['v13_short_move_cost_5','v13_step_cost','v13_opening_impulse']
 for n in linear:x[:,idx[n]]*=ratio
 for h in [3,10,30]:
  move=x[:,idx[f'momentum_{h}s']];vol=x[:,idx[f'realized_vol_{h}s']]
  x[:,idx[f'v11_pressure_cost_alignment_{h}']]=x[:,idx['imbalance_l1']]*np.sign(move)*np.maximum(abs(move)-spread-1.2,0)
  x[:,idx[f'v11_flow_cost_excess_{h}']]=x[:,idx[f'signed_flow_{h}s']]*np.maximum(vol-spread-1.2,0)
 assert np.isfinite(x).all()
 return x,linear+[f'v11_{n}_{h}' for h in [3,10,30] for n in ['pressure_cost_alignment','flow_cost_excess']]

def freeze():
 folders();p=OUT/'plan.json'
 if p.exists():return read(p)
 protected=read(V29/'plan.json')['protected'].copy()
 protected.update(read(V29/'本轮最终清单.json'))
 protected[str((V29/'本轮最终清单.json').relative_to(WORKSPACE))]=digest(V29/'本轮最终清单.json')
 plan=dict(version='v30',costs=dict(open_cny=20,close_cny=0,slip_per_execution_ticks=.5),
  specs=SPECS,horizons=HORIZONS,folds=FOLDS,protected=protected,
  A='Retrain direct multi-output executable policy-net regression and multi-label profit classifier; shared eight targets: both sides x8/30/60/120s. All new trees500-1000. No old-model intercept adjustment.',
  B='Dedicated continuation-value regression5/10/30s vs immediate delayed liquidation, capped by fixed60 protection. Training hypothetical feasible entries every16s, both sides; states2/5/10/20/40/55s before price exits. Opening cost cancels in difference. 700 trees depth5 lr.03; train-only64 market factors plus causal position state.',
  C='Fixed d5_lr030_n700 eight-second direction gate p>.5 combined with newly trained policy-EV>0 or>1tick. Early17/18 validation only chooses model,horizon,threshold. Frozen old direction model retains its original inputs as control.',
  D='Full438 vs training-only ranked/correlation-filtered128/64, plus remove predefined book or flow groups. Rank from full model train importance; no validation importance or final labels.',
  selection='Across17/18 require >=3 total fills and no unresolved. Max pooled net-.25*max fold DD; ties fewer factors/trees/id. Separate A/C, plus prediction-RMSE model choice. Freeze before final training/evaluation. If no positive early candidate, retain cash and report best diagnostic only.',
  exit_selection='On June18 baseline entries only choose max delta threshold -1/0tick, min age2/5s and1/2 observations. Fixed-entry exit impact, then full reentry separately. No final optimization.',
  execution='Native bid/ask,100ms latency,2s timeout,cooldown2s,one contract/position,spread<=3,netTP200/SL1000,daily loss2000,30 entries/day. Costs120CNY roundtrip plus spread.',
  training='First eligible row/session/1s, ready60/120s, day-balanced weights. All eight target completions +decision10s before next fold; no random splits.',
  independent_unseen=False,production_policy='cash',seed=20260918,
  source_hashes={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')})
 dump(p,plan);return plan

def load():
 return pd.read_parquet(OUT/'metadata.parquet'),np.load(OUT/'factors.npy',mmap_mode='r'),pd.read_parquet(OUT/'labels.parquet')

def split(meta,labels,phase):
 days,valid=FOLDS[phase];test=np.flatnonzero(meta.trade_date.isin(valid));boundary=int(meta.ts_ns.iloc[test].min())
 good=meta.trade_date.isin(days)&labels.resolved&(labels.last_ns<boundary)&(meta.ts_ns+10_000_000_000<boundary)
 anchors=meta.loc[good,['session_id','ts_ns']].assign(bucket=lambda d:d.ts_ns//1_000_000_000)
 train=anchors.drop_duplicates(['session_id','bucket']).index.to_numpy()
 return train,test,boundary
