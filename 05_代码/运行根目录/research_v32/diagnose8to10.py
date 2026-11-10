"""Retrospective precision of eight-second up signals within ten seconds."""
from common32 import *
from types import SimpleNamespace

DEST=OUT/'diagnostics_8to10'


def opportunities(meta,quotes):
    qt,bid,ask,bv,av=book_arrays(quotes)
    t=meta.ts_ns.to_numpy(np.int64)
    e=np.searchsorted(qt,t+int(EX.latency*1e9))
    safe=np.minimum(e,len(qt)-1)
    filled=(e<len(qt))&(qt[safe]<=t+int((EX.latency+EX.entry_timeout)*1e9))
    filled&=(ask[safe]-bid[safe]<=EX.max_spread)&(np.minimum(bv[safe],av[safe])>=1)
    peak=np.full(len(t),np.nan)
    mark_peak=np.full(len(t),np.nan)
    for i in np.flatnonzero(filled):
        deadline=t[i]+10_000_000_000
        end=np.searchsorted(qt,deadline,side='right')
        triggers=qt[e[i]:end]
        exits=np.searchsorted(qt,triggers+int(EX.latency*1e9))
        exits=exits[(exits<len(qt)) & (exits<end)]
        if len(exits):
            peak[i]=float((bid[exits].max()-ask[e[i]])*TICK_VALUE-COST.fee-COST.slippage)
        if end>e[i]:
            mark_peak[i]=float((bid[e[i]:end].max()-ask[e[i]])*TICK_VALUE-COST.fee-COST.slippage)
    return pd.DataFrame(dict(ts_ns=t,filled=filled,peak_executable_cny=peak,
        peak_mark_cny=mark_peak),index=meta.index)


def verify(meta,books,op):
    count=0
    for i in np.linspace(0,len(meta)-1,101).astype(int):
        r=meta.iloc[i];q=books[r.session_id]
        entries=[v for v in q.itertuples(index=False) if v.ts_ns>=r.ts_ns+100_000_000]
        if not entries or entries[0].ts_ns>r.ts_ns+2_100_000_000:
            assert not op.filled.iloc[i]
            continue
        entry=entries[0]
        filled=round((entry.ask_price1-entry.bid_price1)/TICK)<=EX.max_spread and min(entry.bid_volume1,entry.ask_volume1)>=1
        assert filled==op.filled.iloc[i]
        if not filled:continue
        path=[v for v in entries if v.ts_ns<=r.ts_ns+10_000_000_000]
        values=[]
        for trigger in path:
            exits=[v for v in path if v.ts_ns>=trigger.ts_ns+100_000_000]
            if exits:
                ticks=round(exits[0].bid_price1/TICK)-round(entry.ask_price1/TICK)
                values.append(ticks*TICK_VALUE-120)
        actual=max(values) if values else np.nan
        np.testing.assert_allclose(actual,op.peak_executable_cny.iloc[i],equal_nan=True)
        count+=1
    times=np.arange(0,11,.5)*1e9
    quotes=pd.DataFrame(dict(ts_ns=times.astype(np.int64),bid_price1=100.,ask_price1=100.1,
        bid_volume1=10.,ask_volume1=10.))
    one=pd.DataFrame(dict(ts_ns=[0]))
    assert opportunities(one,quotes).peak_executable_cny.iloc[0]==-220
    quotes.loc[quotes.ts_ns.eq(10_000_000_000),['bid_price1','ask_price1']]+=.3
    assert opportunities(one,quotes).peak_executable_cny.iloc[0]==80
    quotes.loc[quotes.ts_ns.eq(10_000_000_000),['bid_price1','ask_price1']]-=.3
    quotes.loc[quotes.ts_ns.eq(10_500_000_000),['bid_price1','ask_price1']]+=.3
    assert opportunities(one,quotes).peak_executable_cny.iloc[0]==-220
    return count


def main():
    DEST.mkdir(exist_ok=True)
    meta,_,labels=load()
    keep=meta.trade_date.isin(DATES[4:])
    labels=labels.loc[keep].reset_index(drop=True)
    meta=meta.loc[keep].reset_index(drop=True)
    books=joblib.load(ROOT/OLD['books_path'])
    op=pd.concat([opportunities(g,books[sid]) for sid,g in meta.groupby('session_id',sort=False)]).sort_index()
    np.testing.assert_array_equal(op.filled,labels.filled_10)
    checks=verify(meta,books,op)
    known=(labels.direction_valid_8&labels.direction_valid_10&labels.net_valid_10).to_numpy()
    # Unfilled orders are counted as no economic hit, while unknown paths are separate.
    available=known&(~op.filled.to_numpy()|np.isfinite(op.peak_executable_cny.to_numpy()))
    direction=labels.direction_8.eq(2).to_numpy()
    opportunity=op.peak_executable_cny.gt(0).to_numpy()
    fixed=labels.net_10_long.gt(0).to_numpy()
    rows=[]
    source_files=[OUT/'labels.parquet',OUT/'selection.json']
    for config in SPECS:
        p8=OUT/'predictions'/f"{config['id']}_h8_final.parquet"
        p10=OUT/'predictions'/f"{config['id']}_h10_final.parquet"
        source_files.extend([p8,p10])
        pred=pd.read_parquet(p8);net=pd.read_parquet(p10)
        np.testing.assert_array_equal(pred.ts_ns,meta.ts_ns)
        np.testing.assert_array_equal(net.ts_ns,meta.ts_ns)
        predicted_up=pred[['p_down','p_flat','p_up']].to_numpy().argmax(1)==2
        for threshold in [0.,.5,.6]:
            base=predicted_up&(pred.p_up.to_numpy()>threshold)
            for net_gate in [False,True]:
                signals=base&(net.ev_long.to_numpy()>0) if net_gate else base
                for day in ['all',*DATES[4:]]:
                    selected=signals&(True if day=='all' else meta.trade_date.eq(day).to_numpy())
                    evaluable=selected&available
                    n=int(evaluable.sum())
                    row=dict(model=config['id'],up_threshold=threshold,require_predicted_net10_positive=net_gate,
                        day=day,predicted_signals=int(selected.sum()),evaluable=n,unknown=int((selected&~available).sum()),
                        cancelled=int((evaluable&~op.filled.to_numpy()).sum()))
                    for name,hits in [('direction8',direction),('opportunity10',opportunity),
                            ('both8and10',direction&opportunity),('fixed_net10',fixed),
                            ('direction8_and_fixed_net10',direction&fixed)]:
                        count=int((evaluable&hits).sum())
                        row[f'{name}_hits']=count
                        row[f'{name}_precision']=count/n if n else None
                    correct=int((evaluable&direction).sum())
                    row['opportunity_given_correct_direction']=int((evaluable&direction&opportunity).sum())/correct if correct else None
                    rows.append(row)
        if config['id']=='cat_cost':
            samples=meta[['ts_ns','trade_date','session_id']].copy()
            samples['p_up8']=pred.p_up
            samples['predicted_up']=predicted_up
            samples['ev_long10_ticks']=net.ev_long
            samples['evaluable']=available
            samples['actual_up8']=direction
            samples['peak_net_within10_cny']=op.peak_executable_cny
            samples['fixed_net10_cny']=labels.net_10_long
            samples['filled']=op.filled
            samples[samples.predicted_up].to_parquet(DEST/'cat_up_signal_details.parquet',index=False)
    result=pd.DataFrame(rows)
    csv(DEST/'precision_all_models.csv',result)
    primary=result[(result.model=='cat_cost')&result.up_threshold.eq(.6)&~result.require_predicted_net10_positive&result.day.eq('all')].iloc[0]
    trades=pd.read_csv(OUT/'trades/cat_cost_h8_direction_p0.6_e0_final_base.csv')
    actual_longs=trades[trades.direction.eq(1)]
    traded=meta.ts_ns.isin(actual_longs.decision_ns).to_numpy()
    summary=dict(primary=primary.to_dict(),independent_path_checks=checks,
        actual_strategy_long_trades=len(actual_longs),actual_strategy_long_wins=int(actual_longs.net_cny.gt(0).sum()),
        actual_strategy_long_net=float(actual_longs.net_cny.sum()),
        quote_mark_versus_delayed_opportunity_disagreements=int(((op.peak_mark_cny>0)!=(op.peak_executable_cny>0)).sum()),
        model_frozen_before_final=True,threshold_frozen_before_final=True,
        new_retrospective_metric=True,independent_unseen=False,
        assumptions='Long signals; horizon10 measured from current decision, not8+10. Up8 means midpoint >=1 tick higher. Peak uses bid vs entry ask,120CNY,100ms exit latency, fill no later than t+10. Upper opportunity bound, not an implemented exit policy. Unknown future paths excluded and reported; cancelled signals remain failures.',
        inputs={str(p.relative_to(WORKSPACE)):digest(p) for p in source_files},
        code_sha256=digest(Path(__file__)))
    dump(DEST/'summary.json',summary)
    selected=result[(result.model=='cat_cost')&~result.require_predicted_net10_positive&result.day.eq('all')]
    (DEST/'README.md').write_text('# 8秒看涨与10秒内覆盖成本\n\n'
        '固定模型：v32 CatBoost成本特征组；原提前选定门槛P(up8)>0.6，方向为上涨最大概率。评价日期6月22/23/24。\n\n'
        '覆盖成本：从当前时点开始10秒内，买入使用100ms延迟后的ask，平仓按bid并加100ms执行延迟、实际平仓不晚于10秒，扣往返120元。'
        '统计期间最好可执行平仓机会，属于事后机会指标，不是已实现策略胜率。固定10秒退出另列，可能晚于严格10秒期限。\n\n'
        '可评价域同时要求8秒方向和10秒路径完整；未来无效记录单列，取消入场算未命中。相邻信号重叠，非独立交易；七日曾反复研发。\n\n'
        +selected[['up_threshold','predicted_signals','evaluable','unknown','cancelled','direction8_hits','direction8_precision',
            'opportunity10_hits','opportunity10_precision','both8and10_hits','both8and10_precision','fixed_net10_hits','fixed_net10_precision']].to_markdown(index=False)
        +'\n\n全部模型、逐日及同时预测10秒正净收益的补充口径见precision_all_models.csv；0门槛表示仅取上涨最大概率。'
        '8秒方向模型没有专门预测“10秒内最大可执行收益”，补充口径也不能等同这种专用模型。\n',encoding='utf-8')
    print('PRIMARY',json.dumps(summary,ensure_ascii=False),flush=True)
    print('CAT_ALL',selected.to_string(index=False),flush=True)


if __name__=='__main__':main()
