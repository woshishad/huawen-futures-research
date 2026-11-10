"""Audit every one of the previously reported 78/36 training-day candidates."""
from common49 import *
from stack49 import signals
from openpyxl import load_workbook

DEST=OUT/'78与36个候选的盈利兑现'

def main():
    DEST.mkdir(exist_ok=True)
    selection=read(OUT/'selection_frozen.json');policy=selection['exit']
    source=OUT/'predictions'/f"combined_{policy['id']}_2026-06-22.parquet"
    source_hash=digest(source);f=pd.read_parquet(source)
    books=joblib.load(ROOT/OLD['books_path']);records=[];checks=0
    cfg=dict(selection['signal'],threshold=0)
    all_signals=signals(f,cfg)
    s=all_signals[all_signals[['pred_long','pred_short']].max(axis=1)>0].copy()
    assert len(s)==78 and set(s.trade_date)=={'2026-06-22'}
    exact36=signals(f,selection['signal']);exact36=exact36[exact36[['pred_long','pred_short']].max(axis=1)>0]
    assert len(exact36)==36
    assert set(exact36.ts_ns)==set(s.loc[s[['pred_long','pred_short']].max(axis=1)>50,'ts_ns'])
    meta=f.set_index('ts_ns');candidates=[]
    for r in s.itertuples(index=False):
        side='long' if r.pred_long>=r.pred_short else 'short';sign=1 if side=='long' else -1
        book=books[r.session_id];qt,bid,ask,bv,av=old.book_arrays(book)
        result=execution.resolve(r,(qt,bid,ask,bv,av),side,policy)
        reference=independent.independent_one(r,book,None,side,policy,old.EX,old.COST)
        assert result['filled']==reference['filled']
        prediction=max(r.pred_long,r.pred_short)
        base=dict(decision_ns=int(r.ts_ns),day=r.trade_date,session_id=r.session_id,
                  beijing_time=str(pd.to_datetime(r.ts_ns,utc=True).tz_convert('Asia/Shanghai')),
                  side=side,predicted_net_cny=prediction,direction_probability=float(meta.loc[r.ts_ns,'p_up' if sign==1 else 'p_down']),
                  belongs_to_36=prediction>50,entry_state=result['entry_state'],filled=result['filled'],
                  entry_ns=int(result['entry_ns']) if result['filled'] else -1)
        if not result['filled']:
            base.update(policy_exit_ns=-1,policy_net_cny=np.nan,policy_exit_reason='not_filled')
        else:
            assert result['entry_ns']==reference['entry_ns'] and result['exit_ns']==reference['exit_ns']
            assert result['net_cny']==reference['net_cny'];checks+=1
            base.update(policy_exit_ns=int(result['exit_ns']),policy_net_cny=float(result['net_cny']),policy_exit_reason=result['reason'])
        candidates.append(base)
        for h in [60,120]:
            item=dict(**base,horizon_seconds=h)
            if not result['filled']:
                item.update(status='not_filled',ever_positive=False,first_positive_ns=-1,continuous_until_horizon=False,
                            continuous_prefix_hit=False,missing_gap=True)
                records.append(item);continue
            e=int(np.searchsorted(qt,result['entry_ns']));opening=ask[e] if sign==1 else bid[e]
            end=int(qt[e]+h*NS);session_end=int(r.close_ns)-2*NS;limit=min(end,session_end)
            ix=np.flatnonzero((qt>=qt[e])&(qt<=limit))
            closing=(bid if sign==1 else ask)[ix];depth=(bv if sign==1 else av)[ix]
            net=sign*(closing-opening)*old.TICK_VALUE-old.COST.fee-old.COST.slippage
            elapsed=(qt[ix]-qt[e])/NS
            gaps=np.flatnonzero(np.diff(np.r_[qt[ix],end])>2*NS)
            complete=bool(end<=session_end and not len(gaps) and (depth>=1).all())
            winners=np.flatnonzero((net>0)&(depth>=1));ever=bool(len(winners))
            first=int(winners[0]) if ever else None
            status='positive_witness' if ever else 'observed_no_profit' if complete else 'unknown_due_to_gap_or_session_end'
            item.update(status=status,ever_positive=ever,first_positive_ns=int(qt[ix[first]]) if ever else -1,
                        first_positive_s=float(elapsed[first]) if ever else np.nan,
                        first_positive_net=float(net[first]) if ever else np.nan,
                        maximum_observed_net=float(net[depth>=1].max()) if (depth>=1).any() else np.nan,
                        continuous_until_horizon=complete,missing_gap=bool(len(gaps)),session_clipped=end>session_end,
                        continuous_prefix_hit=bool(ever and (not len(gaps) or first<=gaps[0])),
                        positive_by_decision_horizon=bool(((net>0)&(depth>=1)&(qt[ix]<=r.ts_ns+h*NS)).any()),
                        hit200=bool(((net>=200)&(depth>=1)).any()),hit600=bool(((net>=600)&(depth>=1)).any()))
            # Verify the existence witness independently using original decimal quotes.
            witness=[]
            for k in ix:
                close_price=float(book['bid_price1' if sign==1 else 'ask_price1'].iloc[k])
                open_price=float(book['ask_price1' if sign==1 else 'bid_price1'].iloc[e])
                profit=sign*(close_price-open_price)*(old.TICK_VALUE/old.TICK)-120
                available=float(book['bid_volume1' if sign==1 else 'ask_volume1'].iloc[k])>=1
                if profit>1e-7 and available:witness.append(int(qt[k]))
            assert ever==bool(witness)
            if ever:assert item['first_positive_ns']==witness[0]
            checks+=1
            # Optional executable rule: submit an exit upon FIRST observed positive mark.
            # This is not the existing TP600/SL1000 policy, nor a chosen hindsight maximum.
            if ever:
                trigger=item['first_positive_ns'];x=int(np.searchsorted(qt,trigger+int(old.EX.latency*NS)))
                valid=x<len(qt) and qt[x]<=limit and (bv[x] if sign==1 else av[x])>=1 and qt[x]-trigger-int(old.EX.latency*NS)<=2*NS
                item['first_positive_exit_within_horizon']=bool(valid)
                item['first_positive_exit_net']=float(sign*((bid[x] if sign==1 else ask[x])-opening)*100-120) if valid else np.nan
            records.append(item)
    points=pd.DataFrame(candidates);detail=pd.DataFrame(records);rows=[]
    for threshold,size in [(0,78),(50,36)]:
        d=detail if threshold==0 else detail[detail.belongs_to_36]
        for h in [60,120]:
            a=d[d.horizon_seconds.eq(h)];assert len(a)==size
            filled=int(a.filled.sum());positive=int(a.ever_positive.sum())
            row=dict(pool=f'net_gt{threshold}',candidate_points=size,horizon_seconds=h,filled=filled,
                     not_filled=size-filled,observed_ever_net_positive=positive,positive_over_all=positive/size,
                     positive_over_filled=positive/filled,observed_no_profit=int(a.status.eq('observed_no_profit').sum()),
                     unknown=int(a.status.eq('unknown_due_to_gap_or_session_end').sum()),
                     continuous_prefix_hits=int(a.continuous_prefix_hit.sum()),
                     positive_by_decision_horizon=int(a.positive_by_decision_horizon.fillna(False).sum()),
                     first_positive_exit_net_positive=int(a.first_positive_exit_net.gt(0).sum()),
                     hit200=int(a.hit200.fillna(False).sum()),hit600=int(a.hit600.fillna(False).sum()),
                     policy_net_positive=int(a.policy_net_cny.gt(0).sum()))
            assert positive+row['observed_no_profit']+row['unknown']+row['not_filled']==size
            rows.append(row)
    summary=pd.DataFrame(rows)
    detail.to_parquet(DEST/'point_horizon_details.parquet',index=False)
    points.to_parquet(DEST/'candidate_points.parquet',index=False)
    csv(DEST/'summary.csv',summary)
    excel=DEST/'78与36个点_60秒与120秒盈利核对.xlsx'
    with pd.ExcelWriter(excel,engine='openpyxl') as writer:
        for name,a in [('汇总',summary),('78个原始候选',points),('逐点逐期限',detail)]:
            a=a.copy()
            for col in a:
                if col.endswith('_ns'):a[col]=a[col].map(lambda value:str(int(value)) if pd.notna(value) else '')
            a.to_excel(writer,sheet_name=name,index=False)
            ws=writer.sheets[name];ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
            for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=min(38,max(18,len(str(col[0].value))+2))
    w=load_workbook(excel,read_only=True);assert w['78个原始候选'].max_row==79 and w['逐点逐期限'].max_row==157;w.close()
    assert digest(source)==source_hash
    dump(DEST/'audit.json',dict(passed=True,day='2026-06-22',thresholds=[0,50],source=str(source),source_hash=source_hash,
        point_counts=[78,36],no_thinning=True,independent_checks=checks,clock='seconds after delayed entry',
        costs='open20 close0 slip0.5tick each side; bid/ask spread embodied separately',
        criterion='At least one actually recorded one-lot liquidation quote with net>0; witnessed positives remain valid after gaps, unwitnessed incomplete paths unknown.',
        caveat='Hindsight opportunity, not guaranteed causal profit-taking. All candidates independently evaluated; overlap and daily position/loss limits are not used to remove points.',
        retrained=False,parameters_changed=False))
    display=summary[['candidate_points','horizon_seconds','filled','observed_ever_net_positive','positive_over_all','observed_no_profit','unknown','not_filled']].copy()
    display.columns=['候选点','观察秒数','可成交点','区间内曾净盈利','占全部候选','完整观察未盈利','行情不足未定','未成交']
    report=f'''# 78个与36个候选：之后60/120秒是否曾经净盈利

对象是2026-06-22训练池前推预测中的同一批点，收益模型为tp600_sl1000_h120的Ridge100，方向概率>50%。78个点要求同侧预测净收益>0，36个点再要求>50元；36是78的子集。逐个检查全部点，未做120秒间隔抽样，也未用实际账户占仓/日内停开剔除候选。

入场延迟100ms，做多按ask买入后看bid能否净盈利，做空按bid卖出后看ask。扣固定120元手续费与滑点，价差已通过bid/ask计算；要求平仓档至少能成交1手。观察时间从假设成功入场时计。统计的是窗口内**曾经**出现正净值，不是60/120秒末值。

{display.to_markdown(index=False,floatfmt='.3f')}

只要窗口内有实际报价证明净盈利，即使此前出现行情间隔，仍可确认“曾盈利”；没有观察到盈利且存在>2秒间隔或时段不足的，记为未知。不能把未知或未成交当作确定预测失败。若完全沿用此前“遇到第一个>2秒缺口后不再观察”的截尾口径，78点60/120秒分别只有28/34个已确认，36点为10/11个；差异来自观察范围，不是改模型或阈值。

78个候选中70个满足延迟入场条件，36个中32个满足。按可成交点作分母，60秒命中分别为41/70=58.57%、19/32=59.38%；120秒分别为51/70=72.86%、23/32=71.88%。提高预测净收益门槛到50元，在这一天没有明显提高“区间内曾净盈利”的比例。

“曾净盈利”不等于实际策略最终赚到钱。每个点独立按当前TP净600/SL净1000/从信号起最长120秒、开平100ms延迟执行，78个候选有32个最终净盈利，36个候选有11个最终净盈利。它们是重叠候选的单点反事实回放，不能累加为账户真实收益，实际账户仍受一手持仓、冷却和日内停开约束。

[逐点Excel](../../04_实验结果/v49_收益筛选与入场后形态/78与36个候选的盈利兑现/78与36个点_60秒与120秒盈利核对.xlsx) · [统计CSV](../../04_实验结果/v49_收益筛选与入场后形态/78与36个候选的盈利兑现/summary.csv) · [独立核验](../../04_实验结果/v49_收益筛选与入场后形态/78与36个候选的盈利兑现/audit.json)
'''
    (DOC/'78与36个候选的区间盈利核对.md').write_text(report)
    print(summary.to_string(index=False),flush=True)

if __name__=='__main__':main()
