"""Descriptive diagnostics only: no new model fitting or strategy selection."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'research_v43'))
from common43 import *
BASE=OUT
DEST=WORKSPACE/'04_实验结果/v43_改进诊断'
DEST.mkdir(exist_ok=True,parents=True)
MODELS=['catboost','xgboost','lightgbm','blend_equal','blend_stacked','ridge_logistic','huber_logistic']

def blocks(t,sid,mask,seconds=10):
    last={};count=0
    for stamp,session in zip(t[mask],sid[mask]):
        if stamp>last.get(session,-2**63)+seconds*NS:
            last[session]=int(stamp);count+=1
    return count

def main():
    meta,y=load();books=joblib.load(ROOT/OLD['books_path']);results=[];proof=0
    for sid,g in meta.groupby('session_id',sort=False):
        qt,bid,ask,_,_=book_arrays(books[sid]);mid=(bid+ask)/2;t=g.ts_ns.to_numpy(np.int64);i=np.searchsorted(qt,t)
        gap=np.r_[0,np.cumsum(np.diff(qt)>2*NS)];n=len(qt)
        common_good=y.valid.iloc[g.index].to_numpy().copy()
        for horizon in [5,8]:
            endpoint=np.searchsorted(qt,t+horizon*NS,side='right')-1;witness=np.searchsorted(qt,t+horizon*NS);safe=np.minimum(witness,n-1)
            common_good &= (witness<n)&(t+horizon*NS<g.close_ns.to_numpy())&(t+horizon*NS-qt[endpoint]<=NS)&(qt[safe]-t-horizon*NS<=2*NS)&(gap[safe]==gap[i])
        for h in [5,8,10]:
            end=np.searchsorted(qt,t+h*NS,side='right')-1;wit=np.searchsorted(qt,t+h*NS);ws=np.minimum(wit,n-1)
            good=(wit<n)&(t+h*NS<g.close_ns.to_numpy())&(t+h*NS-qt[end]<=NS)&(qt[ws]-t-h*NS<=2*NS)&(gap[ws]==gap[i])
            up=np.array([mid[a:b+1].max()-mid[a] for a,b in zip(i,end)])*100
            down=np.array([mid[a]-mid[a:b+1].min() for a,b in zip(i,end)])*100
            late=np.searchsorted(qt,t+5*NS)
            late_up=np.array([max(0.,mid[a:b+1].max()-mid[c]) if a<=b else 0 for a,b,c in zip(late,end,i)])*100 if h==10 else None
            late_down=np.array([max(0.,mid[c]-mid[a:b+1].min()) if a<=b else 0 for a,b,c in zip(late,end,i)])*100 if h==10 else None
            for scope in ['own_horizon','common_5_8_10']:
                valid=good if scope=='own_horizon' else good & common_good
                for k in [1.2,1.5,1.7]:
                    cost=g.known_cost_cny.to_numpy();u=up>k*cost;d=down>k*cost;hit=(u|d)&valid
                    if h==10 and k==1.5:
                        np.testing.assert_array_equal(good,y.valid.iloc[g.index]);np.testing.assert_array_equal(u[good],y.opportunity_long.iloc[g.index].to_numpy()[good]);proof+=int(good.sum()) if scope=='own_horizon' else 0
                    row=dict(day=str(g.trade_date.iloc[0]),session=sid,horizon=h,multiple=k,scope=scope,valid=int(valid.sum()),long_hits=int((u&valid).sum()),short_hits=int((d&valid).sum()),either_hits=int(hit.sum()),both_hits=int((u&d&valid).sum()),spaced10s_points=blocks(t,np.full(len(t),sid),hit))
                    if h==10:row['late5to10_hits']=int((((late_up>k*cost)|(late_down>k*cost))&valid).sum())
                    results.append(row)
    detail=pd.DataFrame(results);csv(DEST/'label_grid_by_session.csv',detail)
    cols=['valid','long_hits','short_hits','either_hits','both_hits','spaced10s_points','late5to10_hits']
    daily=detail.groupby(['day','horizon','multiple','scope'],as_index=False)[cols].sum(min_count=1);daily['hit_rate']=daily.either_hits/daily.valid
    csv(DEST/'label_grid_daily.csv',daily)
    rows=[]
    for stage,dates in [('early',PHASES[:2]),('final',FOLDS['final'][1])]:
        part=daily[daily.day.isin(dates)];ag=part.groupby(['horizon','multiple','scope'],as_index=False)[cols].sum(min_count=1)
        ag['stage']=stage;ag['hit_rate']=ag.either_hits/ag.valid;rows.append(ag)
    summary=pd.concat(rows,ignore_index=True);csv(DEST/'label_grid_summary.csv',summary)
    # Signal funnels at fixed diagnostic thresholds; these are NOT new backtests.
    signals=[];calibration=[]
    for model in MODELS:
        for phase in PHASES:
            pred=pd.read_parquet(BASE/'predictions'/f'{model}_{phase}.parquet');truth=y.iloc[np.flatnonzero(meta.trade_date.isin(FOLDS[phase][1]))].reset_index(drop=True)
            assert len(pred)==len(truth)
            for day,g in pred.groupby('trade_date',sort=False):
                ix=g.index.to_numpy();valid=truth.valid.iloc[ix].to_numpy();p=g[PRED_COLS].to_numpy();winner=p[:,:3].argmax(1)
                selected=np.where(winner==2,p[:,4],p[:,3]);actual=np.where(winner==2,truth.opportunity_long.iloc[ix],truth.opportunity_short.iloc[ix]);winnerp=p[np.arange(len(p)),winner]
                causal=(g.spread.to_numpy()<=3)&(g.close_ns.to_numpy()-g.ts_ns.to_numpy()>30*NS)
                for q in [.2,.3,.4,.5,.65]:
                    gate=causal&(winner!=1)&(winnerp>=.45)&(selected>=q);scored=gate&valid
                    signals.append(dict(model=model,phase=phase,day=day,cost_probability=q,direction_probability=.45,signals=int(gate.sum()),spaced20s_signals=blocks(g.ts_ns.to_numpy(),g.session_id.to_numpy(),gate,20),scored=int(scored.sum()),hit_rate=float(actual[scored].mean()) if scored.any() else np.nan,mean_pred_probability=float(selected[scored].mean()) if scored.any() else np.nan,unscored_signals=int((gate&~valid).sum())))
                for lo,hi in [(0,.1),(.1,.2),(.2,.3),(.3,.4),(.4,.5),(.5,.65),(.65,1.0001)]:
                    mask=valid&(winner!=1)&(selected>=lo)&(selected<hi)
                    calibration.append(dict(model=model,phase=phase,day=day,prob_min=lo,prob_max=hi,points=int(mask.sum()),mean_pred=float(selected[mask].mean()) if mask.any() else np.nan,hit_rate=float(actual[mask].mean()) if mask.any() else np.nan))
    csv(DEST/'signal_frequency_diagnostics.csv',pd.DataFrame(signals));csv(DEST/'direction_selected_calibration.csv',pd.DataFrame(calibration))
    trades=pd.read_csv(BASE/'all_trades.csv',dtype={c:'Int64' for c in ['decision_ns','entry_ns','exit_ns','trigger_ns','exit_prediction_ns','deadline_ns']})
    trades=trades[trades.phase.eq('final')&trades.stress.eq('base')].copy();metaidx=meta.set_index('ts_ns');labels=y.copy();labels.index=meta.ts_ns
    led=[]
    for r in trades.itertuples():
        qt,bid,ask,_,_=book_arrays(books[r.session_id]);a=np.searchsorted(qt,r.entry_ns);b=np.searchsorted(qt,r.exit_ns)
        marks=bid[a:b+1] if r.direction==1 else ask[a:b+1]
        path_net=r.direction*(marks-r.entry_ticks)*100-120
        lab=labels.loc[int(r.decision_ns)];valid=bool(lab.valid);op=lab.opportunity_long if r.direction==1 else lab.opportunity_short
        led.append(dict(model=r.model,day=r.trade_date,lot_id=r.lot_id,entry_ns=int(r.entry_ns),net_cny=r.net_cny,exit_reason=r.exit_reason,
            holding_seconds=r.holding_seconds,valid_path_label=valid,entry_label_hit=float(op) if valid else np.nan,
            take_cny=r.take_cny,stop_cny=r.stop_cny,entry_cost_cny=r.known_cost_cny,entry_pred_max_gross_cny=r.expected_move_cny,
            max_seen_liquidation_net_cny=float(path_net.max()),min_seen_liquidation_net_cny=float(path_net.min()),
            reached_positive_liquidation=bool((path_net>0).any()),opportunity_label_net_margin=.5*r.known_cost_cny))
    lf=pd.DataFrame(led);csv(DEST/'selected_final_trade_diagnostics.csv',lf)
    exits=lf.groupby(['model','exit_reason'],as_index=False).agg(trades=('net_cny','size'),net_cny=('net_cny','sum'),mean_hold=('holding_seconds','mean'))
    csv(DEST/'exit_attribution.csv',exits)
    roll=lf.groupby('model',as_index=False).agg(trades=('net_cny','size'),net_cny=('net_cny','sum'),valid_entry_labels=('valid_path_label','sum'),label_hits=('entry_label_hit','sum'),ever_positive=('reached_positive_liquidation','sum'),mean_take=('take_cny','mean'),mean_stop=('stop_cny','mean'),mean_cost=('entry_cost_cny','mean'),mean_holding=('holding_seconds','mean'))
    csv(DEST/'trade_summary.csv',roll)
    old=pd.read_csv(BASE/'model_and_strategy_summary.csv');days=pd.read_csv(BASE/'all_daily_results.csv');days=days[(days.phase=='final')&(days.stress=='base')]
    pivot=days.pivot(index='model',columns='day',values='entries').add_prefix('entries_').reset_index();old=old.merge(pivot,on='model');csv(DEST/'baseline_summary.csv',old)
    excel=DEST/'改进方案_诊断依据.xlsx'
    with pd.ExcelWriter(excel,engine='openpyxl') as w:
        for name,frame in [('现有模型与逐日手数',old),('标签期限与倍数',summary),('逐日标签机会',daily),('信号频率诊断',pd.DataFrame(signals)),('方向选定后概率校准',pd.DataFrame(calibration)),('成交诊断',lf),('退出归因',exits),('成交汇总',roll)]:
            frame=frame.copy()
            if 'entry_ns' in frame:frame['entry_ns']=frame.entry_ns.astype(str)
            frame.to_excel(w,sheet_name=name,index=False);sheet=w.sheets[name];sheet.freeze_panes='A2';sheet.auto_filter.ref=sheet.dimensions
    dump(DEST/'diagnostics_manifest.json',dict(new_training=False,new_backtest=False,descriptive_only=True,uses_previously_seen_final_dates=True,
        v43_ten_second_labels_reconciled=proof,inputs={str(p.relative_to(WORKSPACE)):digest(p) for p in [BASE/'labels.parquet',BASE/'metadata.parquet',BASE/'model_and_strategy_summary.csv',BASE/'all_trades.csv',BASE/'all_daily_results.csv']},code_hash=digest(__file__)))
    print('LABEL_GRID_FINAL_COMMON',summary[(summary.stage=='final')&(summary.scope=='common_5_8_10')][['horizon','multiple','valid','either_hits','hit_rate','spaced10s_points','late5to10_hits']].to_string(index=False))
    print('TRADE_SUMMARY',roll.to_string(index=False));print('EXIT_ATTRIBUTION',exits.to_string(index=False))
if __name__=='__main__':main()
