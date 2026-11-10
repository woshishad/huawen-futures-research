"""Separate short-horizon direction, hindsight opportunity and executable payoff."""
from common38 import *
from concurrent.futures import ProcessPoolExecutor,as_completed

STUDY=OUT/'label_5to10_study'
HORIZONS=[5,6,7,8,9,10]


def next_liquid(qty):
    index=np.where(qty>=1,np.arange(len(qty)),len(qty))
    return np.minimum.accumulate(index[::-1])[::-1]


def session_compute(meta,quotes):
    qt,bid,ask,bv,av=book_arrays(quotes);n=len(qt);mid=(bid+ask)/2
    gaps=np.r_[0,np.cumsum(np.diff(qt)>2*NS)]
    t=meta.ts_ns.to_numpy(np.int64);current=np.searchsorted(qt,t)
    entry=np.searchsorted(qt,t+int(.1*NS));es=np.minimum(entry,n-1)
    timely=(entry<n)&(qt[es]<=t+int(2.1*NS))&(ask[es]-bid[es]<=3)
    result=meta[['ts_ns','trade_date','session_id','notional_cny']].copy()
    nextclose={'long':next_liquid(bv),'short':next_liquid(av)}
    for h in HORIZONS:
        end=np.searchsorted(qt,t+h*NS,side='right')-1
        witness=np.searchsorted(qt,t+h*NS);safe=np.minimum(witness,n-1)
        good=(witness<n)&(t+h*NS<meta.close_ns.to_numpy())&(t+h*NS-qt[end]<=NS)
        good&=(qt[safe]-(t+h*NS)<=2*NS)&(gaps[safe]==gaps[current])
        result[f'direction_{h}']=np.where(good,np.where(mid[end]-mid[current]>=1,2,np.where(mid[end]-mid[current]<=-1,0,1)),-1)
        for side,sign,opening,mark,depth in [('long',1,ask,bid,av),('short',-1,bid,ask,bv)]:
            filled=timely&(depth[es]>=1)
            closing_depth=bv if side=='long' else av
            rawexit=np.searchsorted(qt,t+h*NS+int(.1*NS));exitidx=nextclose[side][np.minimum(rawexit,n-1)]
            xs=np.minimum(exitidx,n-1)
            fixedgood=good&((~filled)|((exitidx<n)&(rawexit<n)&(qt[xs]<=t+h*NS+int(2.1*NS))&(gaps[xs]==gaps[current])))
            fixed=np.where(filled,sign*(mark[xs]-opening[es])*100-120,0.).astype(float)
            fixed[~fixedgood]=np.nan
            peak=np.full(len(meta),np.nan);interval=np.full(len(meta),np.nan)
            outcomes={80:np.full(len(meta),np.nan),180:np.full(len(meta),np.nan)}
            taus=np.full(len(meta),np.nan);triggerwin=np.zeros(len(meta),bool)
            end_ns=np.full(len(meta),-1,dtype=np.int64)
            for j in np.flatnonzero(good):
                if not filled[j]:
                    peak[j]=0.;interval[j]=0.
                    for margin in outcomes:outcomes[margin][j]=0.
                    end_ns[j]=int(t[j]+int(2.1*NS));continue
                ix=np.arange(entry[j],end[j]+1)
                available=closing_depth[ix]>=1
                liquidation=sign*(mark[ix]-opening[entry[j]])*100-120
                if available.any():peak[j]=liquidation[available].max()
                late=available&(qt[ix]>=t[j]+5*NS)
                if late.any():interval[j]=liquidation[late].max()
                for margin in outcomes:
                    hit=np.flatnonzero((liquidation>=margin)|(liquidation<=-500))
                    trigger=int(qt[ix[hit[0]]]) if len(hit) else int(t[j]+h*NS)
                    k=int(np.searchsorted(qt,trigger+int(.1*NS)))
                    if k>=n:continue
                    k=int(nextclose[side][k])
                    if k>=n or qt[k]>trigger+int(2.1*NS) or gaps[k]!=gaps[current[j]]:continue
                    outcomes[margin][j]=sign*(mark[k]-opening[entry[j]])*100-120
                    if margin==80:
                        end_ns[j]=int(qt[k]);taus[j]=(trigger-t[j])/NS
                        triggerwin[j]=bool(len(hit) and liquidation[hit[0]]>=margin)
            stem=f'h{h}_{side}'
            result[f'{stem}_filled']=filled
            result[f'{stem}_fixed_cny']=fixed
            result[f'{stem}_oracle_cny']=peak
            result[f'{stem}_oracle_after5_cny']=interval
            result[f'{stem}_policy80_cny']=outcomes[80]
            result[f'{stem}_policy180_cny']=outcomes[180]
            result[f'{stem}_first_trigger_seconds']=taus
            result[f'{stem}_profit_trigger']=triggerwin
            result[f'{stem}_label_end_ns']=end_ns
    return result


def anchors(frame,seconds):
    keep=[]
    for _,g in frame.groupby('session_id',sort=False):
        last=-2**63
        for r in g.itertuples():
            if r.ts_ns-last>=seconds*NS:keep.append(r.Index);last=r.ts_ns
    return np.asarray(keep,dtype=int)


def aggregate(frame):
    rows=[]
    for domain,indices in [('all_points',np.arange(len(frame))),('causal_13s_anchors',anchors(frame,13))]:
        sample=frame.iloc[indices]
        for day in ['all','final',*frame.trade_date.unique()]:
            f=sample if day=='all' else sample[sample.trade_date.isin(FOLDS['final'][1])] if day=='final' else sample[sample.trade_date.eq(day)]
            for h in HORIZONS:
                for kind in ['fixed','oracle','policy80','policy180']:
                    a=f[[f'h{h}_{s}_{kind}_cny' for s in ['long','short']]].to_numpy()
                    good=np.isfinite(a).all(1);y=a[good];n=len(y)
                    row=dict(domain=domain,day=day,horizon=h,kind=kind,total_points=len(f),valid_points=n,
                        coverage=n/len(f),long_positive=int((y[:,0]>0).sum()),short_positive=int((y[:,1]>0).sum()),
                        long_positive_rate=float((y[:,0]>0).mean()),short_positive_rate=float((y[:,1]>0).mean()),
                        either_positive=int((y.max(1)>0).sum()),either_positive_rate=float((y.max(1)>0).mean()),
                        either_net_ge100_rate=float((y.max(1)>=100).mean()),either_net_ge200_rate=float((y.max(1)>=200).mean()),
                        mean_long_cny=float(y[:,0].mean()),mean_short_cny=float(y[:,1].mean()))
                    rows.append(row)
    return pd.DataFrame(rows)


def audit(frame,books):
    from execution38 import simulate
    rng=np.random.default_rng(SEED);rows=rng.choice(len(frame),120,replace=False);checks=0
    meta=pd.read_parquet(OUT/'metadata.parquet');arrays={}
    for i in rows:
        row=frame.iloc[i];m=meta.iloc[i];sid=row.session_id
        if sid not in arrays:arrays[sid]=book_arrays(books[sid])
        qt,bid,ask,bv,av=arrays[sid]
        for h in [5,8,10]:
            for side,sign in [('long',1),('short',-1)]:
                actual=row[f'h{h}_{side}_policy80_cny']
                if not np.isfinite(actual):continue
                cut=(qt>=m.ts_ns)&(qt<=m.ts_ns+int((h+5)*NS))
                s=dict(sid=sid,day=row.trade_date,close=int(m.close_ns),pt=np.array([m.ts_ns]),
                    probs=np.array([[.1,.1,.8] if sign==1 else [.8,.1,.1]]),spread=np.array([m.spread]),
                    entry_sign=np.array([sign]),carry=np.zeros((1,2)))
                s.update({k:a[cut] for k,a in zip(['qt','bid','ask','bv','av'],[qt,bid,ask,bv,av])})
                p=dict(horizon=h,take=80,stop=500,manage='price',spacing=0,daily_limit=20)
                t,stats,_,_=simulate([s],p,cap=1)
                # Execution's last70s no-entry guard is unrelated to short-label eligibility.
                if m.close_ns-m.ts_ns<=70*NS:continue
                assert stats['unresolved_positions']==0
                np.testing.assert_allclose(t.net_cny.sum(),actual,atol=1e-8)
                checks+=1
    return checks


def main():
    STUDY.mkdir(parents=True,exist_ok=True)
    plan=dict(horizons=HORIZONS,source_rows='v38 common eligible current decisions',costs=asdict(COST),
        fixed='Executable exit after h+100ms, first positive displayed closing depth; entry first quote after100ms,2s timeout,spread<=3.',
        oracle='Hindsight maximum liquidation quote net from filled entry to h; positive-depth only. No exit latency or ability to time the maximum assumed. Upper bound, not a trading strategy.',
        policy='At each quote from entry until h, first liquidation net>=80/180 or<=-500 triggers exit after100ms; otherwise exit at h+100ms. Targets use realized delayed fills and cancel0.',
        quality='Each h common path no quote gap>2s,known endpoint observed with<=1s staleness and<=2s witness delay; actual exit within trigger+2.1s. Filter used only to measure/train labels.',
        anchors='First eligible prediction, then next at least13s later per session, before seeing any future label; these avoid label overlap but are not statistically independent.',
        code=digest(Path(__file__)),data_hash=digest(OUT/'metadata.parquet'),books_hash=digest(ROOT/OLD['books_path']))
    path=STUDY/'plan.json'
    if path.exists():assert read(path)==plan
    else:dump(path,plan)
    meta=pd.read_parquet(OUT/'metadata.parquet');books=joblib.load(ROOT/OLD['books_path']);parts=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        tasks=[pool.submit(session_compute,g,books[sid]) for sid,g in meta.groupby('session_id',sort=False)]
        for task in as_completed(tasks):
            part=task.result();parts.append(part);print('SESSION',part.session_id.iloc[0],len(part),flush=True)
    frame=pd.concat(parts).sort_index();np.testing.assert_array_equal(frame.ts_ns,meta.ts_ns)
    frame.to_parquet(STUDY/'labels_5to10.parquet',index=False)
    summary=aggregate(frame);csv(STUDY/'opportunity_rates.csv',summary)
    checks=audit(frame,books);dump(STUDY/'audit.json',dict(passed=True,independent_single_lot_policy_checks=checks))
    final=summary[summary.domain.eq('all_points')&summary.day.eq('final')]
    dense=final[final.kind.eq('fixed')][['horizon','valid_points','long_positive_rate','short_positive_rate','either_positive_rate']].copy()
    for c in ['long_positive_rate','short_positive_rate','either_positive_rate']:dense[c]*=100
    ten=final[final.horizon.eq(10)][['kind','valid_points','long_positive_rate','short_positive_rate','either_positive_rate','mean_long_cny','mean_short_cny']].copy()
    for c in ['long_positive_rate','short_positive_rate','either_positive_rate']:ten[c]*=100
    sparse=summary[summary.domain.eq('causal_13s_anchors')&summary.day.eq('final')&summary.horizon.eq(10)]
    # Strictly the [5,10] quote interval is reported separately from within10s.
    f=frame[frame.trade_date.isin(FOLDS['final'][1])]
    a=f[['h10_long_oracle_after5_cny','h10_short_oracle_after5_cny']].dropna().to_numpy()
    interval=dict(n=len(a),long_rate=float((a[:,0]>0).mean()),short_rate=float((a[:,1]>0).mean()),either_rate=float((a.max(1)>0).mean()))
    dump(STUDY/'literal_5to10_interval.json',interval)
    def md(d):return d.to_markdown(index=False,floatfmt='.3f')
    report=f'''# 未来5至10秒标签如何指导交易，以及覆盖成本的机会数量

本附录回答短周期标签问题，不修改v38冻结模型、策略或回测。统计范围使用v38同一批180,512个合格决策点；下表为时间在后的2026-06-22/23/24三日。全部七日和逐日统计在CSV/Excel。未来标签有效性只用于统计和训练，不作为可实时使用的入场条件。

## 成本口径

开仓20元、平仓0元，开平各半跳各50元，往返固定120元。买一卖一价差由多头ask开bid平、空头bid开ask平另外体现。只扣单边半跳加开仓费70元，会漏掉平仓滑点。SC每跳100元；已成交净收益以100元递增，第一次正净收益通常是+80元。若开平价差都为1跳，中价同向约走3跳才可能落袋80元。

## 建议的标签

每个决策点t保留多任务，而不是只标涨跌：

1. `direction_h`，h=5、8、10秒：未来中价相对当前至少上涨1跳为涨，至少下跌1跳为跌，否则平。
2. `net_h_long/short`：按100ms延迟真实报价开仓，h秒后提交平仓，再等待100ms及可成交报价，扣120元，除以当前已知名义本金。这是固定期限经济标签。
3. `cover_h_long/short`：预先固定“净浮盈达到80元或180元止盈、净浮亏达到500元止损、最迟h秒提交平仓”的单手规则，计算实际延迟成交后的净收益；净收益>0才标1。配套保存连续净收益、首次触发时间和标签结束时间，可训练概率与收益两个输出。
4. `opportunity_h_long/short`：在未来路径的有效bid/ask上，是否曾有净收益>0，及最大净收益。这个标签只描述事后存在的空间，缺少最佳时机的可预测性和退出延迟，不能直接等同于可实现胜率。

做多固定净收益为 `(exit_bid-entry_ask)*1000-120`；做空为 `(entry_bid-exit_ask)*1000-120`。本脚本价格内部使用整数跳，对应乘100。收益率分母是决策点中价乘1000，避免使用未来价格分母。可执行规则在每个当时可见报价触发，不知道未来最大值。若触发后下一报价变坏，即使曾达到80元也可能实际亏损，标签保留这个结果。

## 固定5至10秒能覆盖成本的比例

以下比例单位为百分比，分母是两侧该期限标签均有效的候选决策点，包含未成交记零。either表示事后至少一个方向盈利，实际开仓前并不知道正确方向；多空比例不能相加代替策略胜率。

{md(dense)}

## 十秒内的空间与实际规则不同

`fixed`为固定10秒退出；`oracle`为开仓后至10秒的事后最佳可平仓报价上限；`policy80/180`为预先固定止盈止损和延迟成交后的实际单手结果。它们的有效标签数可能略有差别，完整覆盖率已保存，不把报价缺失样本当作亏损或成功。

{md(ten)}

如果严格限定为第5秒至第10秒之间的报价，上限机会的有效点数为{interval['n']:,}，多头机会率{interval['long_rate']:.2%}，空头{interval['short_rate']:.2%}，任一方向{interval['either_rate']:.2%}。这依然是事后报价上限，并未扣除等待平仓延迟造成的择时损失。

每隔至少13秒因果选取一个锚点，降低重复计数，10秒结果如下。锚点在查看标签之前确定，不会挑中未来盈利点。这些点避免短标签重叠，但仍非统计独立的市场机会。

{md(sparse[['kind','total_points','valid_points','long_positive','short_positive','either_positive','either_positive_rate','mean_long_cny','mean_short_cny']])}

## 如何指导实际交易

方向预测负责选多或空；只有对应的预期净收益>0、盈利概率经早期数据校准且达到门槛，才允许开仓。如果用盈利概率和盈亏幅度组合，期望值为 `p_win*mean_win-(1-p_win)*mean_loss`，盈亏幅度必须只从训练历史估计，不能只看准确率是否超过50%。还可加未来一分钟波动空间作为持仓管理辅助。

开仓后滚动重新预测方向和继续价值。5至10秒是标签观察期限，不自动等于持仓必须在8秒平仓；但如果实际允许持有60/120秒，入场经济判断应另建对应退出政策的净收益标签，保留8秒方向作为短线信号。不能拿“10秒后再固定平仓”的收益标签直接声称已优化“一分钟动态退出”的收益。

低命中率不表示完全没有机会；事后路径机会率也不表示模型能事先挑出这些点。v38中原方向准确率41.51%，新方向/收益/空间联合模型的正预期开仓门槛仍未留下交易。当前需要提高对稀少盈利机会的识别和校准，不能为达到日10至20笔而放宽到负预期。

## 产物和核验

新标签见`label_5to10_study/labels_5to10.parquet`，完整机会比例见`opportunity_rates.csv`。单手可执行规则随机抽样与已独立核验的账户执行器比较，共{checks}项通过。开仓共享深度和账户10手限制尚未施加到全部标签机会统计，因此标签点数也不是账户能够完成的交易数。本附录未训练新模型，也没有把事后窗口机会转换为实盘信号。
'''
    (DOC/'补充_5至10秒标签与覆盖成本机会.md').write_text(report,encoding='utf-8')
    with pd.ExcelWriter(STUDY/'5至10秒标签与覆盖成本统计.xlsx',engine='openpyxl') as writer:
        summary.to_excel(writer,sheet_name='完整机会比例',index=False)
        dense.to_excel(writer,sheet_name='后三日固定期限百分比',index=False)
        ten.to_excel(writer,sheet_name='后三日10秒标签百分比',index=False)
        sparse.to_excel(writer,sheet_name='十三秒锚点',index=False)
        for ws in writer.sheets.values():ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
    print('FIXED_FINAL',dense.to_string(index=False),flush=True)
    print('TEN_SECOND_FINAL',ten.to_string(index=False),flush=True)
    print('SPARSE',sparse.to_string(index=False),flush=True)
    print('AUDIT',checks,flush=True)


if __name__=='__main__':main()
