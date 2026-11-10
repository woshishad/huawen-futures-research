"""Independent chronological event replay and full-history/label audits."""
from common24 import *
from run24 import load_scores, signals
from execution24 import resolve
from dataclasses import replace
from bisect import bisect_left,bisect_right

def scalar(row,arrays,observations,side,policy,ex=EX,extra_fee=0.):
    qt,bid,ask,bv,av=arrays;t=int(row.ts_ns);delay=int(ex.latency*1e9)
    e=bisect_left(qt,t+delay) if delay else bisect_right(qt,t)
    expires=t+delay+int(ex.entry_timeout*1e9)
    timely=e<len(qt) and int(qt[e])<=expires
    if not timely:return dict(filled=False,entry_state='timeout',occupied_ns=expires)
    if row.spread>ex.max_spread+1e-6 or row.close_ns-t<=20_000_000_000 or ask[e]-bid[e]>ex.max_spread or min(bv[e],av[e])<1:
        return dict(filled=False,entry_state='cancelled',occupied_ns=int(qt[e]))
    sign=1 if side=='long' else -1;op=int(ask[e]+ex.slip_ticks if sign==1 else bid[e]-ex.slip_ticks)
    fee=sum(FEES.round_trip(row.trade_date,row.trade_date))+extra_fee
    nominal=t+int(policy['horizon']*1e9);deadline=min(nominal,int(row.close_ns)-2_000_000_000)
    reason='时段结束' if deadline<nominal else '到期';trigger=deadline;factor=None
    ot=observations.ts_ns.to_numpy(np.int64)
    obs=observations.iloc[bisect_right(ot,qt[e]):bisect_left(ot,deadline)]
    obs_by_time={int(r.ts_ns):r for r in obs.itertuples(index=False)}
    price_times=qt[e:bisect_left(qt,deadline)]
    events=sorted(set(map(int,price_times))|set(obs_by_time))
    q=e;peak=-float('inf');state={};last=None
    for at in events:
        while q+1<len(qt) and qt[q+1]<=at:q+=1
        closing=int(bid[q]-ex.slip_ticks if sign==1 else ask[q]+ex.slip_ticks)
        net=sign*(closing-op)-fee/TICK_VALUE;peak=max(peak,net)
        # Same timestamp: protective price orders have priority over factor decisions.
        if int(qt[q])==at:
            if net<=-policy['stop']:trigger,reason=at,'止损';break
            if net>=policy['take']:trigger,reason=at,'止盈';break
        r=obs_by_time.get(at)
        if r is None or policy['mode']=='base':continue
        if at-int(qt[q])>1_000_000_000:state={};last=None;continue
        if last is None or at-last>1_000_000_000:state={}
        last=at;own=r.p_up if sign==1 else r.p_down;opp=r.p_down if sign==1 else r.p_up
        pressure=(sign*r.ofi1_3s<0 and sign*r.weighted_imbalance<-.1 and sign*r.micro_offset<0)
        tests=[('方向衰减',own<.33 or opp-own>=.1),('盘口反转',pressure),
            ('动量停滞',at-int(qt[e])>=15_000_000_000 and sign*r.momentum_3s<=0 and own<.4)]
        found=None
        for name,hit in tests:
            if not hit:state.pop(name,None)
            else:
                if name not in state:state[name]=at
                if at-state[name]>=int(policy['confirm']*1e9):found=name;break
        if found is None and peak>=.2 and peak-net>=1. and (opp>own or pressure):found='盈利回撤保护'
        if found is not None:trigger,reason,factor=at,found,at;break
    x=bisect_left(qt,trigger+delay) if delay else bisect_right(qt,trigger)
    if x>=len(qt):return dict(filled=True,exit_ns=None)
    close=int(bid[x]-ex.slip_ticks if sign==1 else ask[x]+ex.slip_ticks)
    path=[0.]+[sign*((int(bid[j])-ex.slip_ticks if sign==1 else int(ask[j])+ex.slip_ticks)-op)*TICK_VALUE-fee for j in range(e,x+1)]
    return dict(filled=True,entry_state='filled',entry_ns=int(qt[e]),exit_ns=int(qt[x]),trigger_ns=trigger,
        entry_price=op*TICK,exit_price=close*TICK,net_cny=float(sign*(close-op)*TICK_VALUE-fee),
        path_min=min(path),path_max=max(path),reason=reason,factor_ns=factor)

def replay(scores,obs,books,policy,ex,fee):
    arrays={sid:book_arrays(books[sid]) for sid in scores.session_id.unique()}
    groups={sid:g for sid,g in obs.groupby('session_id',sort=False)}
    occupied=-1;realized={};count={};stop=set();trades=[]
    audit=dict(signals=0,entry_timeout=0,entry_spread_cancel=0,late_exits=0,unresolved_positions=0,daily_blocks=0)
    for r in scores.sort_values('ts_ns').itertuples(index=False):
        if max(r.pred_long,r.pred_short)<=0 or r.ts_ns<=occupied or r.spread>ex.max_spread+1e-6 or r.close_ns-r.ts_ns<=20_000_000_000:continue
        day=r.trade_date
        if day in stop or realized.get(day,0)<=-ex.daily_loss or count.get(day,0)>=ex.daily_limit:
            audit['daily_blocks']+=1;continue
        audit['signals']+=1;side='long' if r.pred_long>=r.pred_short else 'short'
        q=scalar(r,arrays[r.session_id],groups[r.session_id],side,policy,ex,fee)
        if not q['filled']:
            audit['entry_timeout' if q['entry_state']=='timeout' else 'entry_spread_cancel']+=1;occupied=q['occupied_ns'];continue
        if q['exit_ns'] is None:audit['unresolved_positions']+=1;break
        if realized.get(day,0)+q['path_min']<=-ex.daily_loss:stop.add(day)
        audit['late_exits']+=int(q['exit_ns']-q['trigger_ns']-int(ex.latency*1e9)>2_000_000_000)
        trades.append(dict(decision_ns=int(r.ts_ns),direction=1 if side=='long' else -1,**q))
        occupied=q['exit_ns']+int(ex.cooldown*1e9);realized[day]=realized.get(day,0)+q['net_cny'];count[day]=count.get(day,0)+1
    return trades,audit

def main():
    freeze();books=joblib.load(ROOT/OLD['books_path']);b,_,ready=context();labels=pd.read_parquet(OUT/'labels.parquet')
    all_results=pd.concat([pd.read_csv(OUT/name) for name in ('前日参数搜索.csv','最终策略结果.csv','执行压力测试.csv')],ignore_index=True)
    cached={};checked=0
    for row in all_results.itertuples(index=False):
        key=(row.seconds,row.phase)
        if key not in cached:cached[key]=load_scores(*key)
        obs=cached[key]
        if row.kind=='model':s=signals(obs,row.threshold,row.volatility,row.vol_threshold)
        else:
            s=pd.read_parquet(PRIOR/'signals'/f'{row.kind}_{row.phase}.parquet');s=s[eligible(s)&s[['pred_long','pred_short']].max(axis=1).gt(0)]
        ex=replace(EX,latency=.5) if row.scenario=='latency500ms' else replace(EX,slip_ticks=EX.slip_ticks+1) if row.scenario=='extra_tick' else EX
        fee=40. if row.scenario=='extra_fee40' else 0.
        independent,audit=replay(s,obs,books,POLICIES[row.policy],ex,fee)
        actual=pd.read_csv(OUT/'trades'/f'{row.tag}.csv',dtype={'factor_ns':'Int64'})
        assert len(actual)==len(independent)==row.trades
        assert audit==read(OUT/'trades'/f'{row.tag}.json'),row.tag
        assert audit['unresolved_positions']==0
        for trade,expected in zip(actual.itertuples(index=False),independent):
            for col in ('decision_ns','direction','entry_ns','exit_ns','trigger_ns','entry_price','exit_price','net_cny','path_min','path_max'):
                if col.endswith('_ns'):assert int(getattr(trade,col))==expected[col],(row.tag,col)
                else:np.testing.assert_allclose(getattr(trade,col),expected[col],rtol=1e-12,atol=1e-7)
            assert trade.exit_reason==expected['reason']
            assert (pd.isna(trade.factor_ns) and expected['factor_ns'] is None) or int(trade.factor_ns)==expected['factor_ns']
            assert trade.entry_ns>trade.decision_ns and trade.exit_ns>trade.trigger_ns
            assert abs(trade.entry_price/TICK-round(trade.entry_price/TICK))<1e-8
            assert abs(trade.exit_price/TICK-round(trade.exit_price/TICK))<1e-8
            checked+=1
        np.testing.assert_allclose(actual.net_cny.sum(),row.net_cny)
    # Full-window fitting chronology and fold-fitted normalization are inspectable.
    for phase in FOLDS:
        for seconds in WINDOWS:
            stem=f'gru{seconds}_{phase}';bundle=joblib.load(OUT/'models'/f'{stem}.joblib');record=read(OUT/'models'/f'{stem}.json')
            rows=bundle['training_rows'];inner=bundle['inner_rows'];valid=bundle['inner_validation_rows']
            assert set(b.data.trade_date.iloc[rows])<=set(FOLDS[phase][0])
            assert b.times[rows].max()+10_000_000_000<bundle['next_ns']
            assert max(labels.last_label_ns.iloc[rows].max(),labels.net_exit_ns.iloc[rows].max())<bundle['next_ns']
            assert b.times[inner].max()+120_000_000_000<b.times[valid].min()
            np.testing.assert_array_equal(rows,bundle['scaler']['fit_rows'])
            assert bundle['features']==FEATURES and bundle['parameters']==20742
            assert record['last_label_ns']<record['next_ns']
            for name,h in record['files'].items():assert digest(OUT/name)==h
    # Sparse independent repricing of the auxiliary fixed-eight-second net labels.
    valid=np.flatnonzero(labels.net8_long.notna().to_numpy())
    label_checked=0
    for idx in valid[::max(1,len(valid)//150)]:
        r=b.data.iloc[idx];qt,bid,ask,_,_=book_arrays(books[r.session_id])
        e=bisect_left(qt,int(r.ts_ns)+100_000_000);x=bisect_left(qt,int(r.ts_ns)+8_100_000_000)
        fee=sum(FEES.round_trip(r.trade_date,r.trade_date))/TICK_VALUE
        np.testing.assert_allclose(labels.net8_long.iloc[idx],int(bid[x])-int(ask[e])-2*EX.slip_ticks-fee)
        np.testing.assert_allclose(labels.net8_short.iloc[idx],int(bid[e])-int(ask[x])-2*EX.slip_ticks-fee)
        assert labels.net_exit_ns.iloc[idx]==qt[x];label_checked+=1
    # Legacy baseline must be byte-equivalent in economic decisions to the frozen run.
    for name in ('legacy_rules_direction','direction_only'):
        old=pd.read_csv(PRIOR/'trades'/f'{name}_hold60_final.csv')
        new=pd.read_csv(OUT/'trades'/f'final_{name}_base60.csv')
        pd.testing.assert_frame_equal(old,new[old.columns],check_dtype=False,atol=1e-7,rtol=1e-12)
    dump(OUT/'audit.json',dict(passed=True,independent_replays=len(all_results),independent_trade_records=checked,
        scalar_label_samples=label_checked,model_bundles=6,legacy_baselines=2,independent_unseen=False))
    print('AUDIT',read(OUT/'audit.json'),flush=True)

if __name__=='__main__':main()
