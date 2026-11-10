"""Explain signal counts without selecting new thresholds on test outcomes."""
from common49 import *
from stack49 import frame,signals

def event_count(f,mask,seconds):
    n=0;next_ts={}
    for r in f.loc[mask,['session_id','ts_ns']].itertuples():
        if r.ts_ns>=next_ts.get(r.session_id,-1):
            n+=1;next_ts[r.session_id]=r.ts_ns+seconds*NS
    return n

def main():
    sel=read(OUT/'selection_frozen.json');records=[];distributions=[];reasons=[]
    for pid in dict.fromkeys([DEFAULT['id'],sel['exit']['id']]):
        for phase in [TRAIN[-1],'final']:
            f=pd.read_parquet(OUT/'predictions'/f'combined_{pid}_{phase}.parquet')
            for day,g in f.groupby('trade_date',sort=False):
                g=g.reset_index(drop=True);eligible=(g.spread<=3).to_numpy()&((g.close_ns-g.ts_ns)>20*NS).to_numpy()
                p=g[['p_down','p_flat','p_up']].to_numpy();winner=p.argmax(1)
                directional=winner!=1;prob=p.max(1);sign=np.where(winner==2,1,-1)
                amp=np.where(sign==1,g.max_up10_bps,g.max_down10_bps)*g.notional_cny.to_numpy()/10000
                rv=g.rv10_bps.to_numpy()*g.notional_cny.to_numpy()/10000
                cost=g.known_cost_cny.to_numpy();opp=np.where(sign==1,g.p_cost_long,g.p_cost_short)
                d=eligible&directional
                masks={
                    '01_all_ready':np.ones(len(g),bool),'02_quote_eligible':eligible,
                    '03_direction_argmax_up_or_down':d,'04_direction_p50':d&(prob>.5),
                    '05_direction_p50_and_opportunity25':d&(prob>.5)&(opp>=.25),
                    '06_direction_p50_and_amp_gt_cost':d&(prob>.5)&(amp>cost),
                    '07_direction_p50_and_rv_gt_cost_DIAGNOSTIC':d&(prob>.5)&(rv>cost),
                }
                a=g[['ridge100_long','ridge100_short']].to_numpy();prefer=a[:,0]>=a[:,1]
                ev=a.max(1);side_p=np.where(prefer,g.p_up,g.p_down)
                aligned=(side_p>.5)
                masks.update({
                    '08_any_side_net_gt0':eligible&(ev>0),
                    '09_any_side_net_gt50':eligible&(ev>50),
                    '10_net_gt0_and_preferred_direction_p50':eligible&(ev>0)&aligned,
                    '11_net_gt50_and_preferred_direction_p50_SELECTED':eligible&(ev>50)&aligned,
                    '12_direction_argmax_side_net_gt0':d&(np.where(sign==1,a[:,0],a[:,1])>0),
                    '13_direction_p50_side_net_gt0':d&(prob>.5)&(np.where(sign==1,a[:,0],a[:,1])>0),
                    '14_direction_p50_amp_cost_net_gt0':d&(prob>.5)&(amp>cost)&(np.where(sign==1,a[:,0],a[:,1])>0),
                })
                for stage,mask in masks.items():
                    records.append(dict(policy=pid,phase=phase,day=day,stage=stage,points=int(mask.sum()),
                                        events20s=event_count(g,mask,20),events120s=event_count(g,mask,120),
                                        note='diagnostic counts only; branch stages are not all cumulative; no parameter reselection'))
                for family in ['tree_ev','tree_direct','gru_ev','ridge100','ridge1000']:
                    net=g[[family+'_long',family+'_short']].max(axis=1).to_numpy();mask=eligible
                    r=dict(policy=pid,phase=phase,day=day,family=family,eligible=int(mask.sum()),
                           positive=int((mask&(net>0)).sum()),above50=int((mask&(net>50)).sum()),above100=int((mask&(net>100)).sum()))
                    r.update({f'q{q}':float(np.quantile(net[mask],q)) for q in [.5,.9,.95,.99,1.]});distributions.append(r)
    csv(OUT/'signal_funnel.csv',pd.DataFrame(records));csv(OUT/'expected_net_distribution.csv',pd.DataFrame(distributions))
    # Reconstruct actual execution reasons for matched training day without changing the executor.
    f=pd.read_parquet(OUT/'predictions'/f"combined_{sel['exit']['id']}_{TRAIN[-1]}.parquet")
    s=signals(f,sel['signal']);books=joblib.load(ROOT/OLD['books_path']);occupied=-1;pnl=0.;count=0;stopped=False;cache={}
    for r in s.itertuples(index=False):
        if max(r.pred_long,r.pred_short)<=0:continue
        reason='filled'
        if r.ts_ns<=occupied:reason='occupied_or_close_cooldown'
        elif stopped or pnl<=-old.EX.daily_loss:reason='daily_mtm_loss_stop'
        elif count>=old.EX.daily_limit:reason='daily_count_limit'
        else:
            if r.session_id not in cache:cache[r.session_id]=old.book_arrays(books[r.session_id])
            side='long' if r.pred_long>=r.pred_short else 'short'
            q=execution.resolve(r,cache[r.session_id],side,sel['exit'])
            if not q['filled']:reason=q['entry_state'];occupied=q['occupied_ns']
            else:
                assert q['exit_ns'] is not None
                if pnl+q['path_min']<=-old.EX.daily_loss:stopped=True
                count+=1;pnl+=q['net_cny'];occupied=q['exit_ns']+int(old.EX.cooldown*NS)
        reasons.append(dict(ts_ns=r.ts_ns,day=r.trade_date,reason=reason,pnl_after=pnl))
    csv(OUT/'training_execution_reasons.csv',pd.DataFrame(reasons))
    assert count==read(OUT/'runs/matched_internal_base.json')['trades']
    print(pd.DataFrame(records).query("phase != 'final' and policy == @sel['exit']['id']") if False else 'FUNNEL_COMPLETE',flush=True)

if __name__=='__main__':main()
