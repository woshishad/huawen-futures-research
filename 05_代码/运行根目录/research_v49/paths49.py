"""Post-entry morphology: training-only, executable marks, explicit censoring."""
from common49 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HORIZONS_PATH=[5,8,10,30,60,120]

def study(scores,books,tag):
    assert set(scores.trade_date).issubset(set(TRAIN))
    selected=scores[scores[['pred_long','pred_short']].max(axis=1)>0].copy()
    # Thin decisions before observing whether they fill or what follows.
    next_ts={};keep=[]
    for r in selected.itertuples():
        independent_event=r.ts_ns>=next_ts.get(r.session_id,-1);keep.append(independent_event)
        if independent_event:next_ts[r.session_id]=r.ts_ns+120*NS
    selected['nonoverlap']=keep
    rows=[];curves=[];cache={}
    for r in selected.itertuples():
        if r.session_id not in cache:cache[r.session_id]=old.book_arrays(books[r.session_id])
        ar=cache[r.session_id];qt,bid,ask,bv,av=ar
        side='long' if r.pred_long>=r.pred_short else 'short';sign=1 if side=='long' else -1
        q=execution.resolve(r,ar,side,DEFAULT)
        base=dict(decision_ns=int(r.ts_ns),day=r.trade_date,session_id=r.session_id,side=side,
                  nonoverlap=r.nonoverlap,filled=q['filled'],entry_ns=q['entry_ns'] if q['filled'] else -1)
        if not q['filled']:rows.append(base);continue
        e=int(np.searchsorted(qt,q['entry_ns']));end=min(qt[e]+120*NS,int(r.close_ns)-2*NS)
        k=int(np.searchsorted(qt,end,side='right'));times=qt[e:k]
        gap=np.flatnonzero(np.diff(times)>2*NS)
        if len(gap):times=times[:gap[0]+1]
        mark=(bid if sign==1 else ask)[e:e+len(times)]
        opening=ask[e] if sign==1 else bid[e]
        cash=sign*(mark-opening)*100-120
        elapsed=(times-times[0])/NS
        censored=bool(len(gap) or qt[e]+120*NS>int(r.close_ns)-2*NS or elapsed[-1]<118)
        base.update(observed_seconds=float(elapsed[-1]),censored=censored,
                    gap_censored=bool(len(gap)),mfe_cny=float(max(0,cash.max())),best_net_cny=float(cash.max()),mae_cny=float(max(0,-cash.min())),
                    peak_seconds=float(elapsed[cash.argmax()]),last_net_cny=float(cash[-1]),
                    peak_giveback_cny=float(cash.max()-cash[-1]),
                    profitable_seconds=float(np.sum(np.diff(elapsed)*(cash[:-1]>0))))
        hit=np.flatnonzero(cash>0);base['first_positive_s']=float(elapsed[hit[0]]) if len(hit) else np.nan
        for value in [200,400,600,-400,-700,-1000]:
            hit=np.flatnonzero(cash>=value if value>0 else cash<=value)
            base[f'first_{value}_s']=float(elapsed[hit[0]]) if len(hit) else np.nan
            if value>0:base[f'mae_before_{value}']=float(-cash[:hit[0]+1].min()) if len(hit) else np.nan
        for h in HORIZONS_PATH:
            ix=int(np.searchsorted(elapsed,h,side='right')-1)
            known=ix>=0 and h-elapsed[ix]<=2 and end>=qt[e]+h*NS and (not len(gap) or h<=elapsed[-1])
            base[f'net_{h}']=float(cash[ix]) if known else np.nan
            base[f'mfe_{h}']=float(max(0,cash[:ix+1].max())) if known else np.nan
            base[f'mae_{h}']=float(max(0,-cash[:ix+1].min())) if known else np.nan
        if censored:shape='censored'
        elif cash.max()<=0:shape='never_profitable'
        elif cash.max()>=200 and cash[-1]<=0:shape='profit_then_giveback'
        elif np.isfinite(base['mae_before_200']) and base['mae_before_200']>=400:shape='deep_pullback_then_profit'
        else:shape='other_profitable_path'
        base['shape']=shape;rows.append(base)
        if r.nonoverlap:
            grid=np.arange(121);ix=np.searchsorted(elapsed,grid,side='right')-1
            limit=elapsed[-1] if len(gap) else (end-qt[e])/NS
            valid=(ix>=0)&(grid<=limit)&(grid-elapsed[np.maximum(ix,0)]<=2)
            aligned=np.full(121,np.nan);aligned[valid]=cash[ix[valid]]
            curves.append(pd.DataFrame(dict(decision_ns=r.ts_ns,seconds=grid,net_cny=aligned,shape=shape,side=side)))
    detail=pd.DataFrame(rows);detail.to_parquet(OUT/'paths'/f'{tag}_points.parquet',index=False)
    # Empty signals still produce a reviewable, explicit artifact.
    if not len(detail):
        dump(OUT/'paths'/f'{tag}_summary.json',dict(signals=0,filled=0,nonoverlap=0));return
    c=pd.concat(curves,ignore_index=True) if curves else pd.DataFrame(columns=['decision_ns','seconds','net_cny','shape','side'])
    c.to_parquet(OUT/'paths'/f'{tag}_curves.parquet',index=False)
    summaries=[]
    for group,mask in [('all_points',np.ones(len(detail),bool)),('nonoverlap',detail.nonoverlap.to_numpy())]:
        d=detail[mask];a=d[d.filled];complete=a[a.censored.eq(False)]
        r=dict(group=group,signals=len(d),filled=len(a),complete=len(complete),censored=len(a)-len(complete))
        if len(a):
            for col in ['mfe_cny','mae_cny','first_positive_s','peak_seconds','profitable_seconds','peak_giveback_cny','mae_before_200','mae_before_400']:
                for quantile in [.25,.5,.75]:r[f'{col}_q{quantile}']=float(complete[col].quantile(quantile)) if len(complete) else np.nan
            for value in [200,400,600,-400,-700,-1000]:r[f'hit_{value}_rate']=float(complete[f'first_{value}_s'].notna().mean()) if len(complete) else np.nan
            r['profit_then_giveback_rate']=float(complete['shape'].eq('profit_then_giveback').mean()) if len(complete) else np.nan
        summaries.append(r)
    csv(OUT/'paths'/f'{tag}_summary.csv',pd.DataFrame(summaries))
    horizon=[]
    for h in HORIZONS_PATH:
        a=detail[detail.nonoverlap&detail.filled&detail[f'net_{h}'].notna()]
        horizon.append(dict(seconds=h,events=len(a),median_net=a[f'net_{h}'].median(),mean_net=a[f'net_{h}'].mean(),
                            positive_rate=a[f'net_{h}'].gt(0).mean(),median_mfe=a[f'mfe_{h}'].median(),median_mae=a[f'mae_{h}'].median()))
    csv(OUT/'paths'/f'{tag}_horizons.csv',pd.DataFrame(horizon))
    if len(c):
        g=c.groupby('seconds').net_cny;q=g.quantile([.1,.25,.5,.75,.9]).unstack();counts=g.count()
        fig,(ax,bx)=plt.subplots(2,1,figsize=(10,7),gridspec_kw={'height_ratios':[3,1]},sharex=True)
        ax.fill_between(q.index,q[.1],q[.9],alpha=.12,color='steelblue',label='10-90%')
        ax.fill_between(q.index,q[.25],q[.75],alpha=.25,color='steelblue',label='25-75%')
        ax.plot(q.index,q[.5],color='navy',label='Median');ax.axhline(0,color='black',lw=.8)
        for level in [200,400,-400,-700,-1000]:ax.axhline(level,color='grey',lw=.5,ls='--')
        ax.set(ylabel='Liquidation net P&L (CNY/lot)',title=f'Training forward entries: {tag} (nonoverlapping decisions)');ax.legend()
        bx.plot(counts.index,counts);bx.set(xlabel='Seconds since entry',ylabel='Observed events')
        fig.tight_layout();fig.savefig(OUT/'plots'/f'{tag}_path_fan.png',dpi=170);plt.close(fig)
        # First chronological event per hindsight category, never hand-pick winners.
        ids=detail[detail.nonoverlap&detail.filled].groupby('shape',sort=True).first().decision_ns
        fig,ax=plt.subplots(figsize=(10,5))
        for shape,i in ids.items():
            a=c[c.decision_ns.eq(i)];ax.plot(a.seconds,a.net_cny,label=shape)
        ax.axhline(0,color='black',lw=.7);ax.legend(fontsize=8)
        ax.set(xlabel='Seconds since entry',ylabel='Liquidation net P&L (CNY/lot)',title='First chronological example of each hindsight shape')
        fig.tight_layout();fig.savefig(OUT/'plots'/f'{tag}_examples.png',dpi=170);plt.close(fig)
    print('PATH_STUDY',tag,[(r['group'],r['signals'],r['complete']) for r in summaries],flush=True)

def main():
    """Reproduce all supporting training-only path panels after primary freeze."""
    from stack49 import augmented,signals
    from run49 import current_signals
    from broad49 import broader
    sel=read(OUT/'selection_frozen.json');policy=sel['exit'];books=joblib.load(ROOT/OLD['books_path'])
    for p,tag in [(DEFAULT,'selected'),(policy,'matched')]:
        path=OUT/'predictions'/f"combined_{p['id']}_2026-06-18.parquet"
        a=pd.read_parquet(path) if path.exists() else augmented(p,'2026-06-18')
        b=pd.read_parquet(OUT/'predictions'/f"combined_{p['id']}_2026-06-22.parquet")
        pooled=pd.concat([a,b],ignore_index=True)
        for f,suffix in [(a,'forward18'),(b,'forward22'),(pooled,'forward18_22')]:
            study(signals(f,sel['signal']),books,tag+'_'+suffix)
        if tag=='selected':study(current_signals(b),books,'current_forward22')
        else:
            for c in read(OUT/'broad_pool_plan.json')['configs']:
                study(broader(b,c['pmin'],c['amplitude']),books,'broad_'+c['id'])
            study(broader(pooled),books,'broad_argmax_net0_forward18_22')
            study(broader(pooled,0.,True),books,'broad_argmax_amp_net0_forward18_22')

if __name__=='__main__':main()
