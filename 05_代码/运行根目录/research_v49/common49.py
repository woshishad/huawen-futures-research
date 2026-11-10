"""Cost-matched net-return models and training-only entry-path/exit study."""
from pathlib import Path
import sys,time,json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'research_v48'))
from common48 import *
from common48 import OUT as V48
OUT=WORKSPACE/'04_实验结果/v49_收益筛选与入场后形态'
DOC=WORKSPACE/'02_研究文档/v49'
TRAIN=['2026-06-15','2026-06-16','2026-06-17','2026-06-18','2026-06-22']
TEST=['2026-06-23','2026-06-24']
OOF=TRAIN[2:]
V45=WORKSPACE/'04_实验结果/v45_前五天训练后两天验证'
PHASES=OOF+['final']
FOLDS={day:(TRAIN[:i],[day]) for i,day in enumerate(TRAIN) if i>=2}
FOLDS['final']=(TRAIN,TEST)
SCENARIOS={'base':'base','slip1':'extra_half_tick','latency500':'latency500'}
DEFAULT=dict(id='tp200_sl1000_h60',take=2.,stop=10.,horizon=60,arm=None,back=None,reverse=False,confirm=0.)
EXITS=[dict(id=f'tp{take}_sl{stop}_h{h}',take=take/100,stop=stop/100,horizon=h,arm=None,back=None,reverse=False,confirm=0.)
       for take in [200,400,600] for stop in [400,700,1000] for h in [30,60,120]]
for p in [OUT,DOC,*[OUT/s for s in ['models','predictions','runs','checkpoints','paths','plots']]]:p.mkdir(parents=True,exist_ok=True)

def context():
    m=pd.read_parquet(V43/'metadata.parquet');y=pd.read_parquet(V43/'labels.parquet')
    full=pd.read_parquet(V38/'full_metadata.parquet');raw=np.load(V38/'factors.npy',mmap_mode='r')
    return m,y,full,raw

def anchors(meta,days,stride=2):
    a=meta.loc[meta.trade_date.isin(days),['session_id','ts_ns']].copy();a['bucket']=a.ts_ns//(stride*NS)
    return a.drop_duplicates(['session_id','bucket']).index.to_numpy()

def weights(meta,rows):
    a=meta.iloc[rows];w=1/a.trade_date.map(a.trade_date.value_counts()).to_numpy(float);return w/w.mean()

def train_rows(meta,labels,phase,stride=2):
    past,future=FOLDS[phase];test=np.flatnonzero(meta.trade_date.isin(future));bound=int(meta.ts_ns.iloc[test].min())
    rows=anchors(meta,past,stride);good=np.isfinite(labels[['net_long','net_short']]).all(axis=1).to_numpy()
    eligible=(meta.spread<=3)&(meta.close_ns-meta.ts_ns>20*NS)
    rows=rows[good[rows]&eligible.iloc[rows].to_numpy()&(meta.ts_ns.iloc[rows].to_numpy()+180*NS<bound)&(labels.last_ns.iloc[rows].to_numpy()+10*NS<bound)]
    assert set(meta.trade_date.iloc[rows])==set(past)
    return rows,test,bound

def current(phase):
    if phase=='final':p=V45/'predictions/M1_routed_final.parquet'
    elif phase=='2026-06-22':p=V44/'predictions/M1_routed_final.parquet'
    else:p=V44/'predictions'/f'M1_routed_{phase}.parquet'
    f=pd.read_parquet(p)
    return f[f.trade_date.isin(FOLDS[phase][1])].reset_index(drop=True)

def freeze():
    files=[V43/'metadata.parquet',V43/'labels.parquet',V44/'labels.parquet',V38/'full_metadata.parquet',V38/'factors.npy',ROOT/OLD['books_path'],V45/'predictions/M1_routed_final.parquet']
    files += [V44/'predictions'/f'M1_routed_{day}.parquet' for day in PHASES[:2]]
    files += [V44/'predictions/M1_routed_final.parquet']
    files += sorted((V45/'models').glob('*.joblib'))
    plan=dict(version='v49',train_dates=TRAIN,test_dates=TEST,independent_unseen=False,
        request='Improve current model using the old positive-return stack then direction-confirmation structure; inspect post-entry paths to determine TP/SL using training dates only.',
        stages=['scout labels60s TP200 SL1000 at current120cost','fit CatBoost fill/profit/directnet + full60s515factor GRU on forward17/18/22/final',
                'fit Ridge net stack on OOF17/18; evaluate22 only','study qualified OOF17/18/22 post-entry paths; actual policy selection on22 only',
                'freeze family and exit chosen on22; rebuild matching labels and refit chosen family/stack if exit changes',
                'two-day frozen evaluation of old/current controls, direct/tree/GRU/net-stack and fixed-versus-trained exits'],
        label='Delayed bid/ask execution,open20 close0,0.5tick each side,TP/SL on liquidation net;cancelled entry zero;unknown paths missing; labels never filter test-time decision domain. Path gaps>2s or late exits>2s unscorable for fitting only.',
        short_targets='Keep existing within5/8/10sec cost opportunities and10sec direction unchanged;60s execution return is a separate auxiliary trade-value target.',
        models='Cat180depth4lr.05 for fill and side profit,Cat260depth4lr.035 for direct net. Full60s515factor GRU projection32 hidden32,weighted BCE,AdamW. Day-balanced2s anchors. Existing five-day current direction/opportunity/amplitude frozen.',
        neural='Chronological80/20 inner split with180s input embargo and labelend10s; select epochs using earlier-only validation,patience4,extend up to80 if no plateau. Final refit all fold rows to selected epoch. Report early-stop evidence,not convex convergence claim.',
        stack='Standardized Ridge alpha100/1000 on OOF net outputs,current model forecasts,causal pressure/momentum/state and interactions;17/18 train temporary stack,22 selects;final17/18/22 refit. SVD solve and normal-equation residual certificate.',
        policy='Net>0/50/100CNY AND same-side direction probability>.5;no hard opportunity or majority vote. Train-only grid27 exits TP200/400/600 SL400/700/1000 horizon30/60/120. Final net target refit to selected policy.',
        path_study='Separate all qualifying points from nonoverlapping120s events;bid/ask liquidation curves include120cost;MFE/MAE,first-positive/target/stop times,5/8/10/30/60/120s paths;training17/18/22 only;test paths descriptive after freeze.',
        selection='22 only,active>=3 trades first then net-.25MTMdd,then fewer trades/name. Select one family/threshold first on default policy, then exit among27; include unchanged default control. Official requires >=5 internal trades and positive base/slip1/500ms; otherwise cash.',
        execution='Common old one-lot execution,no mid fills,actual+pending<=1<=10,closecooldown2s,cancel retry,max30/day,MTMdaystop2000; slip1 and500ms full replays.',
        inputs={str(p):digest(p) for p in files})
    p=OUT/'plan.json'
    if p.exists():assert read(p)==plan,'Frozen plan changed'
    else:dump(p,plan)
    return plan
