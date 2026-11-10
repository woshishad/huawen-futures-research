"""Behavioral regressions for persistence, state gating, latency and price priority."""
from types import SimpleNamespace
from common51 import *
from execution51 import resolve
from reference51 import one

def run_tests():
    origin=1_700_000_000_000_000_000
    times=origin+np.arange(0,1211,dtype=np.int64)*100_000_000
    row=SimpleNamespace(ts_ns=origin,spread=1.,close_ns=origin+200*NS)
    template=next(p for p in grid() if p['id']=='n2_s0.5_p0.5_sensitive')
    checks=[]
    def check(name, stamps, probs, prices=None, expected=None, policy=None, book=False, short=False, times_override=None):
        qt=times if times_override is None else origin+np.array(times_override,dtype=np.int64)
        bid=np.full(len(qt),99)
        for at,price in prices or []:bid[qt>=origin+int(at*NS)]=price
        ask=bid+1
        if short:bid,ask=200-ask,200-bid
        quotes=pd.DataFrame(dict(ts_ns=qt,bid_price1=bid*.1,ask_price1=ask*.1,bid_volume1=10.,ask_volume1=10.))
        stamp=origin+np.rint(np.array(stamps)*NS).astype(np.int64)
        prob=np.array(probs)
        obs=pd.DataFrame(dict(ts_ns=stamp,p_down=prob if not short else (1-prob)/2,
            p_up=prob if short else (1-prob)/2,p_flat=(1-prob)/2,
            rule_weighted_imbalance=(.3 if short else -.3) if book else 0.,
            rule_ofi_1s=(1. if short else -1.) if book else 0.,rule_momentum_1s=0.))
        p=effective(policy or template);side='short' if short else 'long'
        a=resolve(row,old.book_arrays(quotes),side,p,obs)
        b=one(row,quotes,obs,side,p,old.EX,old.COST)
        for key in ['entry_ns','exit_ns','trigger_ns','prediction_ns','confirmation_start_ns','net_cny','reason']:
            assert a[key]==b[key],(name,key,a[key],b[key])
        assert a['reason']==expected,(name,a['reason'])
        if a['prediction_ns'] is not None:
            event=a['exit_state'];assert event['count']>=p['min_count']>=2
            assert event['duration_s']>=p['confirm'] and a['exit_ns']>=a['trigger_ns']+100_000_000
        x=np.searchsorted(qt,a['exit_ns'])
        prefix=resolve(row,tuple(v[:x+1] for v in old.book_arrays(quotes)),side,p,obs[obs.ts_ns<=a['exit_ns']])
        assert prefix['trigger_ns']==a['trigger_ns'] and prefix['net_cny']==a['net_cny']
        checks.append(name)
        return a
    check('one_blip_ignored',[.5,1.],[.6,.4],[(.9,97)],'到期')
    check('confirmed_loss_long',[.5,1.],[.6,.6],[(.9,97)],'连续反向减亏')
    check('confirmed_loss_short',[.5,1.],[.6,.6],[(.9,97)],'连续反向减亏',short=True)
    check('confirmed_neutral_held',[.5,1.,1.5],[.6,.6,.6],[], '到期')
    check('entry_cost_not_loss_deterioration',[.5,1.],[.6,.6],[], '到期',
          policy=dict(template,loss_cny=100))
    check('recovery_resets',[.5,1.,1.5],[.6,.4,.6],[(.9,97)],'到期')
    check('gap_resets',[.5,2.],[.6,.6],[(.9,97)],'到期')
    check('equality_resets',[.5,1.,1.5],[.6,.5,.6],[(.9,97)],'到期')
    check('minimum_duration',[.5,.9],[.6,.6],[(.8,97)],'到期')
    check('minimum_count',[.5,1.],[.6,.6],[(.9,97)],'到期',policy=dict(template,min_count=3))
    check('profit_giveback',[.5,1.],[.6,.6],[(.3,104),(.9,103)],'连续反向护盈')
    check('peak_without_giveback_held',[.5,1.],[.6,.6],[(.3,104)],'到期')
    check('no_future_peak',[.5,1.],[.6,.6],[(10.,104)],'到期')
    check('book_neutral_held',[.5,1.],[.6,.6],[(.9,97)],'到期',policy=dict(template,require_book=True))
    check('book_adverse_exits',[.5,1.],[.6,.6],[(.9,97)],'连续反向减亏',policy=dict(template,require_book=True),book=True)
    check('hard_stop_independent',[.5],[.4],[(.9,89)],'止损')
    check('price_priority_same_timestamp',[.5,1.],[.6,.6],[(1.,89)],'止损')
    check('stale_quote_resets',[.5,.9,1.4],[.6,.6,.6],[(.2,97)], '到期',
          times_override=[0,100_000_000,200_000_000,2_500_000_000,120_100_000_000])
    dump(OUT/'behavior_tests.json',dict(passed=True,count=len(checks),cases=checks))
    print('BEHAVIOR_TESTS',len(checks),'passed',flush=True)
    return checks

if __name__=='__main__':run_tests()
