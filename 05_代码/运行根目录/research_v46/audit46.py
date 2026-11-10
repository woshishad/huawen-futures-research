"""Independent streaming channels, model provenance, order journals and mark-to-market."""
from collections import deque
from common46 import *
from channel46 import masks
import models43 as m43
import models44 as m44


def reference_channel(qt,bid,ask):
    bars=deque();bucket=None;previous=None;previous_region=0;previous_mid=None;rows=[]
    for stamp,b,a in zip(qt,bid,ask):
        sec=int(stamp)//NS;mid=(float(b)+float(a))/2
        if bucket is None or int(stamp)-previous>2*NS:
            bars.clear();bucket=sec;high=low=mid;previous_region=0
        elif sec!=bucket:
            bars.append((bucket,high,low));bucket=sec;high=low=mid
        while bars and bars[0][0]<sec-30:bars.popleft()
        valid=len(bars)==30 and bars[0][0]==sec-30 and bars[-1][0]==sec-1
        upper=max(v[1] for v in bars) if valid else np.nan
        lower=min(v[2] for v in bars) if valid else np.nan
        region=1 if valid and mid>=upper+1 else -1 if valid and mid<=lower-1 else 0
        event=region if region and region!=previous_region and previous_mid is not None and region*(mid-previous_mid)>0 else 0
        rows.append((int(stamp),upper,lower,valid,event))
        high=max(high,mid);low=min(low,mid);previous=int(stamp);previous_mid=mid;previous_region=region
    return pd.DataFrame(rows,columns=['ts_ns','channel_high_ticks','channel_low_ticks','channel_ready','event_sign']).set_index('ts_ns')


def journal_check(orders,stats):
    pending=set();active=set();exiting=set();peak=0
    for r in orders.itertuples():
        assert r.lots==1
        ident=r.lot_id
        if r.kind=='entry_submit':
            assert ident not in pending|active;pending.add(ident)
        elif r.kind=='entry_fill':
            assert ident in pending;pending.remove(ident);active.add(ident)
        elif r.kind.startswith('entry_cancel'):
            assert ident in pending;pending.remove(ident)
        elif r.kind=='exit_submit':
            assert ident in active and ident not in exiting;exiting.add(ident)
        elif r.kind=='exit_fill':
            assert ident in active and ident in exiting;active.remove(ident);exiting.remove(ident)
        else:raise AssertionError(r.kind)
        peak=max(peak,len(active)+len(pending));assert len(active)+len(pending)<=10
    assert not pending|active|exiting
    assert peak==stats['max_reserved_lots']


def ledger_equity(trades,r,books,dates):
    fixed=220 if r['stress']=='slip1' else 120;delay=500_000_000 if r['stress']=='latency500' else 100_000_000
    cash=0.;peak=0.;maxdd=0.;daily=[];fills={};count=0
    for t in trades.itertuples():
        for stamp,side in [(t.entry_ns,t.direction),(t.exit_ns,-t.direction)]:fills[(int(stamp),int(side))]=fills.get((int(stamp),int(side)),0)+1
    for day in dates:
        daystart=cash;daypeak=cash;daydd=0.;entries=0
        for sid,book in sorted(books.items(),key=lambda item:int(item[1].ts_ns.iloc[0])):
            if not sid.startswith(day):continue
            qt,bid,ask,bv,av=book_arrays(book);eq=np.full(len(qt),cash)
            group=trades[trades.session_id.eq(sid)]
            for t in group.itertuples():
                e=np.searchsorted(qt,t.entry_ns);ex=np.searchsorted(qt,t.exit_ns);i=np.searchsorted(qt,t.decision_ns)
                assert qt[e]==t.entry_ns and qt[ex]==t.exit_ns and qt[i]==t.decision_ns
                assert t.entry_ns>=t.decision_ns+delay and t.entry_ns>t.decision_ns
                assert t.exit_ns>=t.trigger_ns+delay and t.exit_ns>t.trigger_ns
                assert t.entry_lots==t.exit_lots==1
                opening=ask if t.direction==1 else bid;closing=bid if t.direction==1 else ask
                assert t.entry_ticks==opening[e] and t.exit_ticks==closing[ex]
                assert t.net_cny==t.direction*(closing[ex]-opening[e])*100-fixed
                assert t.known_cost_cny==(ask[i]-bid[i])*100+fixed
                np.testing.assert_allclose(t.stop_cny,(ask[e]-bid[e])*100+fixed+r['adverse']*t.known_cost_cny)
                np.testing.assert_allclose(t.take_cny,r['take_multiple']*t.known_cost_cny)
                assert fills[(int(t.entry_ns),int(t.direction))]<=(av[e] if t.direction==1 else bv[e])
                assert fills[(int(t.exit_ns),int(-t.direction))]<=(bv[ex] if t.direction==1 else av[ex])
                eq[e:ex]+=t.direction*(closing[e:ex]-opening[e])*100-fixed;eq[ex:]+=t.net_cny;entries+=1;count+=1
            cash=float(eq[-1]);running=np.maximum.accumulate(np.r_[peak,eq]);maxdd=max(maxdd,float(np.max(running[1:]-eq)));peak=float(running[-1])
            dp=np.maximum.accumulate(np.r_[daypeak,eq]);daydd=max(daydd,float(np.max(dp[1:]-eq)));daypeak=float(dp[-1])
        daily.append(dict(day=day,entries=entries,net=cash-daystart,dd=daydd))
    np.testing.assert_allclose(cash,r['net_cny']);np.testing.assert_allclose(maxdd,r['max_drawdown'])
    events=sorted([(int(t.entry_ns),1) for t in trades.itertuples()]+[(int(t.exit_ns),-1) for t in trades.itertuples()]);position=0
    for _,change in events:position+=change;assert 0<=position<=10
    assert position==0 and r['unresolved']==0 and r['max_reserved_lots']<=10
    assert all(d['entries']<=15 for d in daily)
    return pd.DataFrame(daily),count


def main():
    frozen=read(OUT/'before_validation_freeze.json');plan=read(OUT/'plan.json')
    assert digest(OUT/'plan.json')==frozen['plan_sha256']
    for p,h in {**plan['inputs'],**frozen['source_code']}.items():assert digest(WORKSPACE/p)==h,p
    assert digest(OUT/'internal_events.parquet')==frozen['internal_events_sha256']
    books=joblib.load(ROOT/OLD['books_path']);counts=0;ref={}
    frames={phase:pd.read_parquet(OUT/filename) for phase,filename in [('internal','internal_events.parquet'),('validation','validation_events.parquet')]}
    for phase,f in frames.items():
        assert set(f.trade_date)==set(OOF_DATES if phase=='internal' else TEST_DATES)
        for sid,g in f.groupby('session_id'):
            qt,bid,ask,_,_=book_arrays(books[sid]);ref[sid]=reference_channel(qt,bid,ask)
            z=ref[sid].loc[g.ts_ns]
            for c in ['channel_high_ticks','channel_low_ticks','channel_ready','event_sign']:
                np.testing.assert_allclose(g[c].to_numpy(float),z[c].to_numpy(float),equal_nan=True)
            counts+=len(g)
        cfg=frozen['configs'][1]
        for slip in [.5,1.]:
            m=masks(f,cfg,slip);assert not (m['G3']&~m['G2']).any();assert not (m['G2']&~m['G1']).any()
    meta,y,z=load();x=np.load(V44/'features_5s.npy',mmap_mode='r');pred=frames['validation'];ix=np.linspace(0,len(pred)-1,80,dtype=int);idx=pred.label_row.iloc[ix].to_numpy(int)
    nmodels=0
    for name,cols in [('base_catboost',['p_down','p_flat','p_up']),('base_xgboost',['return10_bps','max_up10_bps','max_down10_bps']),('base_lightgbm',['rv10_bps'])]:
        b=joblib.load(V45/'models'/f'{name}.joblib')
        assert set(meta.trade_date.iloc[b['fit']])==set(TRAIN_DATES)
        assert set(meta.trade_date.iloc[b['test']])==set(TEST_DATES)
        assert set(meta.trade_date.iloc[b['oof_rows']])==set(OOF_DATES)
        a=m43.apply_cal(m43.raw_predict(b,x[idx]),b['calibration']);a=pd.DataFrame(a,columns=PRED_COLS)
        np.testing.assert_allclose(a[cols],pred[cols].iloc[ix],rtol=1e-6,atol=1e-6);nmodels+=1
    b=joblib.load(V45/'models/L1_xgboost_515.joblib');assert set(meta.trade_date.iloc[b['fit']])==set(TRAIN_DATES)
    a=m44.calibrated_heads(m44.raw_heads(b,x,idx),b)
    for k,v in a.items():np.testing.assert_allclose(v,pred[k].iloc[ix],rtol=1e-6,atol=1e-6)
    nmodels+=1;provenance=0
    for phase,day in [('2026-06-17','2026-06-17'),('2026-06-18','2026-06-18'),('final','2026-06-22')]:
        for source,name in [(V43,'catboost'),(V43,'xgboost'),(V43,'lightgbm'),(V44,'L1_xgboost_515')]:
            b=joblib.load(source/'models'/f'{name}_{phase}.joblib')
            assert (meta.trade_date.iloc[b['fit']]<day).all();provenance+=1
    replay_count=trade_count=curve_count=0
    for cp in sorted((OUT/'runs').glob('*.json')):
        record=read(cp);r=record['result'];name=cp.stem
        for p,h in record['files'].items():assert digest(OUT/p)==h
        trades=pd.read_parquet(OUT/'runs'/f'{name}_trades.parquet')
        days=pd.read_csv(OUT/'runs'/f'{name}_daily.csv');orders=pd.read_parquet(OUT/'runs'/f'{name}_orders.parquet')
        curve=pd.read_parquet(OUT/'runs'/f'{name}_curve.parquet');f=frames[r['phase']]
        dates=OOF_DATES if r['phase']=='internal' else TEST_DATES
        actual,n=ledger_equity(trades,r,books,dates)
        np.testing.assert_allclose(actual.net,days.net_cny);np.testing.assert_allclose(actual.dd,days.mtm_drawdown)
        np.testing.assert_array_equal(actual.entries,days.entries);journal_check(orders,r)
        eligible=masks(f,r,1. if r['scenario']=='slip1' else .5)[r['group']]
        allowed=f.loc[eligible].set_index('ts_ns')
        submitted=orders[orders.kind.eq('entry_submit')]
        assert submitted.ts_ns.isin(allowed.index).all()
        for t in trades.itertuples():assert allowed.loc[t.decision_ns,'event_sign']==t.direction
        # Reconstruct every recorded equity point directly from completed positions.
        for sid,g in f.groupby('session_id',sort=False):
            qt,bid,ask,_,_=book_arrays(books[sid]);got=curve[curve.ts_ns.isin(qt)]
            assert len(got)==len(qt)
            before=trades.loc[trades.exit_ns<qt[0],'net_cny'].sum();eq=np.full(len(qt),before,dtype=float)
            fixed=220 if r['scenario']=='slip1' else 120
            for t in trades[trades.session_id.eq(sid)].itertuples():
                start=np.searchsorted(qt,t.entry_ns);end=np.searchsorted(qt,t.exit_ns);mark=bid if t.direction==1 else ask
                eq[start:end]+=t.direction*(mark[start:end]-t.entry_ticks)*100-fixed;eq[end:]+=t.net_cny
            np.testing.assert_allclose(eq,got.equity_cny,atol=1e-7);curve_count+=len(qt)
        replay_count+=1;trade_count+=n
    audit=dict(passed=True,independent_streaming_channel_points=counts,component_models_reloaded=nmodels,
               prediction_rows_per_component=len(ix),historical_model_provenance_checks=provenance,
               independent_ledger_replays=replay_count,trade_rows=trade_count,independent_equity_points=curve_count,
               all_final_models_cover_five_dates=True,identical_models_for_two_validation_dates=True,
               nested_candidate_masks=True,one_lot_order_journals_and_pending_cap_passed=True,
               plan_and_source_hashes_unchanged=True)
    dump(OUT/'audit.json',audit);print(json.dumps(audit,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
