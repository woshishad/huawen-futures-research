"""Explanatory zero-exit-delay benchmark; not an executable claim or selection."""
from common50 import *
from run50 import stats

def main():
    books=joblib.load(ROOT/OLD['books_path']);f=frame('2026-06-22');summaries=[];details=[];checks=0
    p=next(p for p in policies() if p['family']=='first_positive' and p['stop'] is None and p['horizon']==120)
    for threshold in [0,50]:
        s=entry(f,threshold);s=s[s[['pred_long','pred_short']].max(axis=1)>0];rows=[]
        for r in s.itertuples(index=False):
            book=books[r.session_id];ar=old.book_arrays(book);qt,bid,ask,bv,av=ar
            side='long' if r.pred_long>=r.pred_short else 'short';sign=1 if side=='long' else -1
            original=execution.resolve(r,ar,side,effective(p))
            if not original['filled']:continue
            e=int(np.searchsorted(qt,original['entry_ns']));opening=ask[e] if sign==1 else bid[e]
            deadline=min(int(r.ts_ns)+120*NS,int(r.close_ns)-2*NS);end=int(np.searchsorted(qt,deadline))
            net=sign*((bid if sign==1 else ask)[e:end]-opening)*100-120
            hits=np.flatnonzero(net>0);x=e+int(hits[0]) if len(hits) else end
            cash=float(sign*((bid if sign==1 else ask)[x]-opening)*100-120)
            assert (bv[x] if sign==1 else av[x])>=1
            # Independent forward scan in decimal quoted prices: never choose the maximum.
            expected=end
            entry_price=float(book['ask_price1' if sign==1 else 'bid_price1'].iloc[e])
            for k in range(e,end):
                value=sign*(float(book['bid_price1' if sign==1 else 'ask_price1'].iloc[k])-entry_price)*1000-120
                if value>1e-7:expected=k;break
            assert expected==x;checks+=1
            row=dict(threshold=threshold,decision_ns=int(r.ts_ns),entry_ns=int(qt[e]),exit_ns=int(qt[x]),
                     net_cny=cash,actual100ms_net=float(original['net_cny']),holding_seconds=(qt[x]-qt[e])/NS,
                     max_quote_gap=float(np.diff(qt[e:x+1]).max()/NS) if x>e else 0.,
                     late_exit=bool(not len(hits) and qt[x]-deadline>2*NS),exit_reason='first_positive' if len(hits) else 'timeout')
            rows.append(row);details.append(row)
        a=pd.DataFrame(rows)
        summaries.append(dict(threshold=threshold,candidates=len(s),**stats(a),
            assumption='Hypothetical zero EXIT latency only. Entry remains100ms; no hard stop; timeout120s. Not used to select or claim live performance.'))
    csv(OUT/'ideal_first_profit_summary.csv',pd.DataFrame(summaries));pd.DataFrame(details).to_parquet(OUT/'ideal_first_profit_details.parquet',index=False)
    dump(OUT/'ideal_audit.json',dict(passed=True,independent_forward_checks=checks,training_only=True,no_new_selection=True,
        caveat='Zero-delay fill is an explanatory idealization. Not a mathematical upper bound for all exits; no future maximum is selected.'))
    print(pd.DataFrame(summaries).to_string(index=False),flush=True)

if __name__=='__main__':main()
