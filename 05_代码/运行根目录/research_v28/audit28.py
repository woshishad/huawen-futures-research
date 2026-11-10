"""Independent chronological event replay; does not call the production exit engine."""
from common28 import *
from evaluate26 import stress_settings


def scalar_one(row,quotes,observations,side,policy,ex=EX,extra_fee=0.):
    times=quotes.ts_ns.to_numpy(np.int64)
    bids=np.rint(quotes.bid_price1.to_numpy()/TICK).astype(int)
    asks=np.rint(quotes.ask_price1.to_numpy()/TICK).astype(int)
    t=int(row.ts_ns);delay=int(ex.latency*1e9)
    possible=np.flatnonzero(times>=t+delay) if delay else np.flatnonzero(times>t)
    timely=len(possible)>0 and times[possible[0]]<=t+delay+int(ex.entry_timeout*1e9)
    occupied=int(times[possible[0]]) if timely else t+delay+int(ex.entry_timeout*1e9)
    q=dict(filled=False,occupied_ns=occupied,entry_state='cancelled' if timely else 'timeout')
    if not timely:return q
    e=int(possible[0])
    if row.spread>ex.max_spread+1e-6 or row.close_ns-t<=20_000_000_000:return q
    if asks[e]-bids[e]>ex.max_spread or min(quotes.bid_volume1.iloc[e],quotes.ask_volume1.iloc[e])<1:return q
    sign=1 if side=='long' else -1
    opening=int(asks[e]+ex.slip_ticks if sign==1 else bids[e]-ex.slip_ticks)
    fee=sum(FEES.round_trip(row.trade_date,row.trade_date))+extra_fee
    nominal=t+int(policy['horizon']*1e9);deadline=min(nominal,int(row.close_ns)-2_000_000_000)
    trigger=deadline;reason='时段结束' if deadline<nominal else '到期'
    pred_ns=None;start=None;last_obs=None;opposite=None;peak=None
    events=[(int(times[k]),0,k) for k in range(e,len(times)) if times[k]<deadline]
    if policy['reverse']:
        observations=observations[(observations.ts_ns>times[e])&(observations.ts_ns<deadline)]
        events.extend((int(r.ts_ns),1,r) for r in observations.itertuples(index=False))
    events.sort(key=lambda item:(item[0],item[1]))
    for now,kind,value in events:
        if kind==0:
            k=value;mark=int(bids[k]-ex.slip_ticks if sign==1 else asks[k]+ex.slip_ticks)
            gross=sign*(mark-opening);net=gross-fee/TICK_VALUE
            peak=gross if peak is None else max(peak,gross)
            stop=net<=-policy['stop'];take=policy['take'] is not None and net>=policy['take']
            trail=policy['arm'] is not None and peak-fee/TICK_VALUE>=policy['arm'] and peak-gross>=policy['back']
            if stop or take or trail:
                trigger=now;reason='止损' if stop else '止盈' if take else '移动止盈';break
        else:
            available=times[times<=now]
            if not len(available) or now-int(available[-1])>1_000_000_000:
                start=None;last_obs=None;continue
            if last_obs is None or now-last_obs>1_000_000_000:start=None
            last_obs=now
            prob=float(value.p_down if sign==1 else value.p_up)
            if prob<=.5:start=None;continue
            if start is None:start=now
            if now-start>=int(policy['confirm']*1e9):
                trigger=now;reason='预测反向' if not policy['confirm'] else '预测反向确认'
                pred_ns=now;opposite=prob;break
    after=np.flatnonzero(times>=trigger+delay) if delay else np.flatnonzero(times>trigger)
    q.update(filled=True,entry_state='filled',entry_ns=int(times[e]),entry_price=opening*TICK,
             trigger_ns=trigger,exit_ns=None,reason=reason,fee_cny=fee,session_clipped=deadline<nominal,
             prediction_ns=pred_ns,exit_opposite_probability=opposite,
             confirmation_start_ns=start if pred_ns is not None else None)
    if not len(after):return q
    x=int(after[0]);closing=int(bids[x]-ex.slip_ticks if sign==1 else asks[x]+ex.slip_ticks)
    path=[0.]
    for k in range(e,x+1):
        mark=int(bids[k]-ex.slip_ticks if sign==1 else asks[k]+ex.slip_ticks)
        path.append(sign*(mark-opening)*TICK_VALUE-fee)
    running=0.;drawdown=0.
    for amount in path:
        running=max(running,amount);drawdown=max(drawdown,running-amount)
    q.update(exit_ns=int(times[x]),exit_price=closing*TICK,net_cny=sign*(closing-opening)*TICK_VALUE-fee,
             path_min=min(path),path_max=max(path),path_drawdown=drawdown,
             max_quote_gap=float(np.diff(times[e:x+1]).max()/1e9) if x>e else 0.)
    return q


def scalar_replay(scores,books,observations,policy,ex=EX,extra_fee=0.):
    obs={sid:g for sid,g in observations.groupby('session_id')}
    occupied=-1;pnl={};counts={};stopped=set();result=[]
    audit=dict(signals=0,entry_timeout=0,entry_spread_cancel=0,late_exits=0,unresolved_positions=0,daily_blocks=0)
    for row in scores.sort_values('ts_ns').itertuples(index=False):
        t=int(row.ts_ns);day=row.trade_date
        if t<=occupied or max(row.pred_long,row.pred_short)<=0 or row.spread>ex.max_spread+1e-6 or row.close_ns-t<=20_000_000_000:continue
        if day in stopped or pnl.get(day,0)<=-ex.daily_loss or counts.get(day,0)>=ex.daily_limit:
            audit['daily_blocks']+=1;continue
        audit['signals']+=1;side='long' if row.pred_long>=row.pred_short else 'short'
        q=scalar_one(row,books[row.session_id],obs[row.session_id],side,policy,ex,extra_fee)
        if not q['filled']:
            audit['entry_timeout' if q['entry_state']=='timeout' else 'entry_spread_cancel']+=1
            occupied=q['occupied_ns'];continue
        if q['exit_ns'] is None:audit['unresolved_positions']+=1;break
        if pnl.get(day,0)+q['path_min']<=-ex.daily_loss:stopped.add(day)
        late=q['exit_ns']-q['trigger_ns']-int(ex.latency*1e9)>2_000_000_000;audit['late_exits']+=int(late)
        item={key:q[key] for key in ['entry_ns','exit_ns','trigger_ns','entry_price','exit_price','fee_cny','net_cny',
            'path_min','path_max','path_drawdown','max_quote_gap','session_clipped','prediction_ns',
            'exit_opposite_probability','confirmation_start_ns']}
        item.update(decision_ns=t,direction=1 if side=='long' else -1,trade_date=day,session_id=row.session_id,
                    exit_reason=q['reason'],late_exit=late,gross_cny=q['net_cny']+q['fee_cny'])
        result.append(item);pnl[day]=pnl.get(day,0)+q['net_cny'];counts[day]=counts.get(day,0)+1
        occupied=q['exit_ns']+int(ex.cooldown*1e9)
    frame=pd.DataFrame(result)
    for col in ['prediction_ns','confirmation_start_ns']:
        if len(frame):frame[col]=pd.array([r[col] for r in result],dtype='Int64')
    return frame,audit


def main():
    plan=freeze();books=joblib.load(ROOT/OLD['books_path']);trades=0;model_exits=0
    rows=pd.concat([pd.read_csv(OUT/f'strategy_results_{phase}.csv') for phase in [EARLY[-1],'final']])
    for r in rows.itertuples(index=False):
        scores=pd.read_parquet(V27/'signals'/f'{r.model}_direction_{r.phase}.parquet')
        obs=pd.read_parquet(OUT/'observations'/f'{r.model}_{r.phase}.parquet')
        original=forecast(r.model,r.phase)
        pd.testing.assert_frame_equal(obs,original[META+['p_down','p_flat','p_up']])
        ex,fee=stress_settings(r.stress)
        actual,audit=scalar_replay(scores,books,obs,POLICIES[r.policy],ex,fee)
        saved=pd.read_csv(OUT/'trades'/f'{r.tag}.csv',dtype={'prediction_ns':'Int64','confirmation_start_ns':'Int64'})
        assert len(actual)==len(saved)==r.trades,r.tag
        if len(actual):
            pd.testing.assert_frame_equal(actual,saved[actual.columns],check_dtype=False,atol=1e-7,rtol=1e-12)
            np.testing.assert_allclose(saved.gross_cny-saved.fee_cny,saved.net_cny,atol=1e-7)
            changed=saved[saved.prediction_ns.notna()]
            assert (changed.prediction_ns>changed.entry_ns).all()
            assert (changed.exit_opposite_probability>.5).all()
            assert (saved.entry_ns>=saved.decision_ns+int(ex.latency*1e9)).all()
            assert (saved.exit_ns>=saved.trigger_ns+int(ex.latency*1e9)).all()
            model_exits+=len(changed)
        assert audit==read(OUT/'trades'/f'{r.tag}.json'),r.tag
        np.testing.assert_allclose(saved.net_cny.sum(),r.net_cny,atol=1e-7)
        trades+=len(saved)
    chosen=[]
    for mid,g in rows[rows.phase.eq(EARLY[-1])].groupby('model'):
        valid=g[g.trades.ge(3)&g.unresolved_positions.eq(0)].sort_values(['utility','policy'],ascending=[False,True])
        r=valid.iloc[0] if len(valid) else None
        chosen.append(dict(model=mid,policy=r.policy if r is not None else 'cash',early_net=float(r.net_cny) if r is not None else None,
                           early_pass=bool(r is not None and r.net_cny>0)))
    assert read(OUT/'frozen_selection.json')['candidates']==chosen
    pair_count=0
    pairs=pd.read_csv(OUT/'paired/individual.csv')
    for mid,g in pairs.groupby('model'):
        scores=pd.read_parquet(V27/'signals'/f'{mid}_direction_final.parquet').set_index('ts_ns')
        obs=forecast(mid,'final')
        for r in g.itertuples(index=False):
            row=scores.loc[r.decision_ns].copy();row['ts_ns']=r.decision_ns
            sign='long' if row.pred_long>=row.pred_short else 'short'
            q=scalar_one(row,books[row.session_id],obs[obs.session_id.eq(row.session_id)],sign,POLICIES[r.new])
            assert q['entry_ns']==r.entry_ns and q['exit_ns']==r.new_exit_ns
            np.testing.assert_allclose(q['net_cny'],r.new_net,atol=1e-7);pair_count+=1
    for name,h in {**plan['inputs'],**plan['protected']}.items():assert digest(WORKSPACE/name)==h,name
    result=dict(passed=True,strategy_replays=len(rows),trade_records=trades,model_exit_records=model_exits,
                paired_entries=pair_count,protected_files=len(plan['protected']),independent_unseen=False)
    dump(OUT/'audit.json',result);print(result,flush=True)


if __name__=='__main__':main()
