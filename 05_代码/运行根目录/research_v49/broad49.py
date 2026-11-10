"""User-requested broad-pool diagnosis; training-only, no final reselection."""
from common49 import *
from paths49 import study
from run49 import replay

def broader(f,pmin=0.,amplitude=False):
    p=f[['p_down','p_flat','p_up']].to_numpy();winner=p.argmax(1)
    sign=np.where(winner==2,1,np.where(winner==0,-1,0));prob=p.max(1)
    net=np.where(sign==1,f.ridge100_long,f.ridge100_short)
    amp=np.where(sign==1,f.max_up10_bps,f.max_down10_bps)*f.notional_cny.to_numpy()/10000
    good=(sign!=0)&(prob>pmin)&(net>0)&(f.spread<=3).to_numpy()&((f.close_ns-f.ts_ns)>20*NS).to_numpy()
    if amplitude:good&=amp>f.known_cost_cny.to_numpy()
    s=f[old.META].copy()
    s['pred_long']=np.where(good&(sign==1),net,-1.)
    s['pred_short']=np.where(good&(sign==-1),net,-1.)
    return s

def main():
    sel=read(OUT/'selection_frozen.json');p=sel['exit'];books=joblib.load(ROOT/OLD['books_path'])
    f=pd.read_parquet(OUT/'predictions'/f"combined_{p['id']}_{TRAIN[-1]}.parquet")
    configs=[dict(id='argmax_net0',pmin=0.,amplitude=False),
             dict(id='argmax_amp_net0',pmin=0.,amplitude=True),
             dict(id='p45_amp_net0',pmin=.45,amplitude=True),
             dict(id='p50_amp_net0',pmin=.5,amplitude=True)]
    dump(OUT/'broad_pool_plan.json',dict(configs=configs,dates=[TRAIN[-1]],reason='User asked why simple direction/amplitude/EV points seemed too few.',
        after_primary_test_report=True,training_diagnostic_only=True,no_test_reselection=True,
        original_model_policy_and_thresholds_unchanged=True,time_ns=time.time_ns()))
    results=[];counts=[]
    from funnel49 import event_count
    for c in configs:
        s=broader(f,c['pmin'],c['amplitude']);mask=s[['pred_long','pred_short']].max(axis=1)>0
        counts.append(dict(**c,points=int(mask.sum()),events20s=event_count(s,mask,20),events120s=event_count(s,mask,120)))
        study(s,books,'broad_'+c['id'])
        for scenario in SCENARIOS:results.append(replay(s,p,books,'broad_'+c['id'],[TRAIN[-1]],scenario))
    csv(OUT/'broad_pool_counts.csv',pd.DataFrame(counts));csv(OUT/'broad_pool_training_replay.csv',pd.DataFrame(results))
    print('BROAD_DONE',counts,flush=True)

if __name__=='__main__':main()
