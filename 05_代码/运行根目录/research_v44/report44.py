"""Joined step/model prediction and per-day trading evidence, editable Excel."""
from models44 import *
from backtest44 import specifications
from sklearn.metrics import confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def classification_detail(frame,meta,y,z,cfg,phase,fit):
    idx=frame.label_row.to_numpy(int);out=[]
    for day,mask in [('ALL',np.ones(len(frame),bool)),*[(d,frame.trade_date.eq(d).to_numpy()) for d in frame.trade_date.unique()]]:
        good=mask&y.valid.iloc[idx].to_numpy();a=y.direction.iloc[idx].to_numpy()[good].astype(int);p=frame[['p_down','p_flat','p_up']].to_numpy()[good]
        train=y.direction.iloc[fit].dropna().to_numpy(int);prior=np.bincount(train,minlength=3)/len(train)
        direction=dict(stage=cfg['stage'],model=cfg['id'],phase=phase,day=day,task='direction',side='both',horizon=10,multiple=np.nan,
            points=len(a),accuracy=accuracy_score(a,p.argmax(1)),balanced_accuracy=balanced_accuracy_score(a,p.argmax(1)),macro_f1=f1_score(a,p.argmax(1),average='macro',zero_division=0),
            fit_prior_accuracy=float(np.mean(a==prior.argmax())),logloss=log_loss(a,p,labels=[0,1,2]),rv_rmse=float(np.sqrt(mean_squared_error(y.rv10_bps.iloc[idx].to_numpy()[good],frame.rv10_bps.to_numpy()[good]))),rv_r2=float(r2_score(y.rv10_bps.iloc[idx].to_numpy()[good],frame.rv10_bps.to_numpy()[good])))
        out.append(direction)
        for side in ['short','long']:
            if cfg['branch'] in ['S0','S1']:
                target=y['opportunity_'+side];gg=mask&target.iloc[idx].notna().to_numpy();truth=target.iloc[idx].to_numpy()[gg].astype(int);prob=frame['p_cost_'+side].to_numpy()[gg]
                out.append(dict(stage=cfg['stage'],model=cfg['id'],phase=phase,day=day,task='L1',side=side,horizon=10,multiple=1.5,**binary_metrics(truth,prob,float(target.iloc[fit].mean()))))
            else:
                for h in HORIZONS:
                    for j,k in enumerate(MULTIPLES if cfg['branch']=='L1' else [1.5]):
                        target=z[f"{'path' if cfg['branch']=='L1' else 'win'}_{side}_{h}"];gg=mask&target.iloc[idx].notna().to_numpy();truth=target.iloc[idx].to_numpy()[gg];train=target.iloc[fit].dropna().to_numpy()
                        if cfg['branch']=='L1':truth=truth>j;train=train>j
                        prob=frame[f'path_{side}_{h}_{k}' if cfg['branch']=='L1' else f'win_{side}_{h}'].to_numpy()[gg]
                        out.append(dict(stage=cfg['stage'],model=cfg['id'],phase=phase,day=day,task=cfg['branch'],side=side,horizon=h,multiple=k,**binary_metrics(truth.astype(int),prob,float(train.mean()))))
    return out

def all_accuracy():
    p=OUT/'all_prediction_metrics.csv'
    if p.exists():return pd.read_csv(p)
    meta,y,z=load();rows=[]
    for phase in PHASES:
        fit,_,test=split43(meta,y,phase)
        for name in FAMILIES+['blend_equal','blend_stacked']:
            f=pd.read_parquet(BASE/'predictions'/f'{name}_{phase}.parquet');f['label_row']=test
            rows.extend(classification_detail(f,meta,y,z,dict(id=name,stage='S0',branch='S0'),phase,fit))
        for stage in ['S1','L1','L2','F1','M1']:
            for cfg in specifications(stage):
                if stage=='S1':f=pd.read_parquet(BASE/'predictions'/f"{cfg['family']}_{phase}.parquet");f['label_row']=test
                else:f=pd.read_parquet(OUT/'predictions'/f"{cfg['id']}_{phase}.parquet")
                if stage not in ['S1','M1']:train=joblib.load(OUT/'models'/f"{cfg['id']}_{phase}.joblib")['fit']
                else:train=fit
                rows.extend(classification_detail(f,meta,y,z,cfg,phase,train))
    result=pd.DataFrame(rows);csv(p,result);return result

def trade_tables():
    rows=[];days=[];trades=[]
    for cp in sorted((OUT/'runs').glob('*.json')):
        r=read(cp)['result'];rows.append(r);d=pd.read_csv(cp.with_name(cp.stem+'_daily.csv'));d['net_per_lot']=d.net_cny/d.trades.replace(0,np.nan);days.append(d)
        t=pd.read_parquet(cp.with_suffix('.parquet'))
        for k in ['stage','model','mode','phase','stress','id']:t[k]=r[k]
        trades.append(t)
    old=pd.read_csv(BASE/'strategies_final.csv');old=old[old.stress.isin(['base','slip1','latency500'])].copy();old['stage']='S0';old['mode']='v43_selected';old['net_per_lot']=old.net_cny/old.trades.replace(0,np.nan);old['fixed_extra100_net']=old.net_cny-100*old.trades
    od=pd.read_csv(BASE/'all_daily_results.csv');od=od[od.phase.eq('final')&od.stress.isin(['base','slip1','latency500'])].copy();od['stage']='S0';od['mode']='v43_selected';od['net_per_lot']=od.net_cny/od.trades.replace(0,np.nan);od['in_8_12']=od.entries.between(8,12);od['fixed_extra100_net']=od.net_cny-100*od.trades;od['recipe']=od['id']
    daily=pd.concat([*days,od],ignore_index=True)
    for i,r in old.iterrows():old.loc[i,'entries_by_day']='/'.join(od[(od.model==r.model)&(od.stress==r.stress)].entries.astype(str))
    runs=pd.concat([pd.DataFrame(rows),old],ignore_index=True);ledger=pd.concat(trades,ignore_index=True)
    csv(OUT/'all_replays.csv',runs);csv(OUT/'all_daily_results.csv',daily);ledger.to_parquet(OUT/'all_trades.parquet',index=False)
    return runs,daily,ledger

def joined(accuracy,runs):
    a=accuracy[accuracy.phase.eq('final')&accuracy.day.eq('ALL')];direction=a[a.task=='direction'][['stage','model','accuracy','balanced_accuracy','fit_prior_accuracy','rv_rmse','rv_r2']].rename(columns={'accuracy':'direction_accuracy','balanced_accuracy':'direction_balanced_accuracy','fit_prior_accuracy':'direction_fit_prior_accuracy'})
    cost=a[a.task.isin(['L1','L2'])&a.horizon.eq(10)&a.multiple.eq(1.5)]
    side=cost.pivot(index=['stage','model'],columns='side',values=['accuracy','precision','recall','ap','positive_rate','majority_accuracy']).reset_index();side.columns=['_'.join([str(v) for v in c if v]) for c in side.columns]
    base=runs[runs.phase.eq('final')&runs.stress.eq('base')].copy()
    result=base.merge(direction,on=['stage','model'],how='left').merge(side,on=['stage','model'],how='left')
    for stress in ['slip1','latency500']:
        tmp=runs[runs.phase.eq('final')&runs.stress.eq(stress)][['stage','model','mode','net_cny','trades','max_drawdown','entries_by_day','net_per_lot']].rename(columns={k:stress+'_'+k for k in ['net_cny','trades','max_drawdown','entries_by_day','net_per_lot']})
        result=result.merge(tmp,on=['stage','model','mode'],how='left')
    csv(OUT/'step_model_summary.csv',result);return result

def explanations():
    x=matrix();meta,y,z=load();results=[];interactions=[]
    catalog=pd.read_csv(V38/'feature_catalog.csv');names=catalog.feature.to_list()
    for mp in (OUT/'models').glob('*_final.joblib'):
        b=joblib.load(mp);cfg=b['config'];columns=b['columns'];fn=[names[int(j%515)]+['','__mean5','__std5','__delta5'][int(j//515)] for j in columns]
        if cfg['interactions']:
            selected=b['selected']
            for j in range(6):
                nm=f'tanh({names[selected[j]]})*tanh({names[selected[j]]}__delta5)';fn.append(nm);interactions.append(dict(model=cfg['id'],combination=nm))
            for j in range(6):
                nm=f'tanh({names[selected[j]]}__mean5)*tanh({names[selected[j]]}__std5)';fn.append(nm);interactions.append(dict(model=cfg['id'],combination=nm))
        fn+=['forecast_horizon_div10','side_sign']
        clf=b['clf']
        if hasattr(clf,'feature_importances_'):importance=clf.feature_importances_
        else:importance=np.abs(clf.coef_).mean(axis=0)
        for i in np.argsort(-importance)[:30]:results.append(dict(model=cfg['id'],rank=len([r for r in results if r['model']==cfg['id']])+1,feature=fn[i],importance=float(importance[i]),method='training_tree_importance' if hasattr(clf,'feature_importances_') else 'absolute_standardized_linear_coefficient'))
        # Coefficients offer an exact additive explanation in sparse linear model.
        if cfg['family']=='sparse':
            co=pd.DataFrame(clf.coef_.T,columns=[f'class_{int(c)}' for c in clf.classes_]);co.insert(0,'feature',fn);csv(OUT/'explanations'/'sparse_coefficients.csv',co)
        # Fixed-time sample grouped permutation on historical policy calibration.
        idx=b['policy'][np.linspace(0,len(b['policy'])-1,min(300,len(b['policy'])),dtype=int)]
        a=factor_view(x,idx,columns,cfg['interactions'])
        if b['scaler'] is not None:a=np.clip(b['scaler'].transform(a),-8,8)
        target=z['path_long_10' if cfg['branch']=='L1' else 'win_long_10'].iloc[idx].to_numpy();valid=np.isfinite(target);a=a[valid];target=target[valid].astype(int)
        dim=4 if cfg['branch']=='L1' else 2;basep=aligned_probability(clf,augmented(a,10,1),dim);loss=log_loss(target,basep,labels=list(range(dim)));rng=np.random.default_rng(SEED);perms=[]
        groups={'calendar':[],'spread_cost':[],'flow_depth':[],'price_volatility':[],'other':[]}
        for i,n in enumerate(fn[:-2]):
            group='calendar' if any(v in n for v in ['clock','weekday','minute','scheduled','v38_first','v38_last','v38_night','v38_morning','v38_afternoon']) else 'spread_cost' if any(v in n for v in ['spread','cost']) else 'flow_depth' if any(v in n for v in ['imbalance','flow','depth','pressure','volume','trade']) else 'price_volatility' if any(v in n for v in ['return','momentum','vol','price','range','micro','trend']) else 'other'
            groups[group].append(i)
        for name,inds in groups.items():
            if not inds:continue
            v=a.copy();perm=rng.permutation(len(v));v[:,inds]=a[perm][:,inds];p=aligned_probability(clf,augmented(v,10,1),dim)
            perms.append(dict(model=cfg['id'],group=name,columns=len(inds),points=len(a),historical_policy_cal_logloss_increase=float(log_loss(target,p,labels=list(range(dim)))-loss)))
        csv(OUT/'explanations'/f"{cfg['id']}_group_permutation.csv",pd.DataFrame(perms))
    f=pd.DataFrame(results);cross=pd.DataFrame(interactions);csv(OUT/'feature_explanations.csv',f);csv(OUT/'interaction_definitions.csv',cross)
    return f,cross

def selected_step_rows(summary):
    selected=[]
    for stage in ['S1','L1','L2','F1','M1']:
        ident=read(OUT/f'{stage}_strategy_selection.json')['diagnostic'];f=summary[(summary.stage==stage)&(summary.id==ident)]
        if len(f):selected.append(f.iloc[0])
    return pd.DataFrame(selected)

def funnels(summary):
    meta,y,z=load();rows=[]
    for r in summary[summary.stage.ne('S0')&summary['mode'].eq('diagnostic')].itertuples():
        f=pd.read_parquet(OUT/'predictions'/f'{r.model}_final_strategy.parquet')
        for day,g in f.groupby('trade_date'):
            idx=g.label_row.to_numpy(int);p=g[['p_down','p_flat','p_up']].to_numpy();winner=p.argmax(1);islong=winner==2
            q=np.where(islong,g.p_cost_long,g.p_cost_short);ev=np.where(islong,g.ev_long,g.ev_short)
            direc=(winner!=1)&(p.max(1)>=r.direction_p);liquid=(g.spread.to_numpy()<=3)&(g.close_ns.to_numpy()-g.ts_ns.to_numpy()>30*NS);gate=direc&liquid&(q>=r.cost_p)
            cfg=next(c for c in specifications(r.stage) if c['id']==r.model)
            if cfg['branch']=='L2':actual=np.where(islong,z.win_long_10.iloc[idx],z.win_short_10.iloc[idx])
            else:actual=np.where(islong,y.opportunity_long.iloc[idx],y.opportunity_short.iloc[idx])
            valid=gate&np.isfinite(actual);stamp=g.ts_ns.to_numpy();last=-2**63;events=0
            for t in stamp[gate]:
                if int(t)-last>=20*NS:events+=1;last=int(t)
            rows.append(dict(stage=r.stage,model=r.model,day=day,all_predictions=len(g),direction_points=int(direc.sum()),liquid_direction_points=int((direc&liquid).sum()),probability_threshold=r.cost_p,opportunity_points=int(gate.sum()),spaced20s_events=events,positive_ev_points=int((gate&(ev>0)).sum()),scored_opportunity_points=int(valid.sum()),selected_side_precision=float(actual[valid].mean()) if valid.any() else np.nan,selected_mean_prediction=float(q[valid].mean()) if valid.any() else np.nan))
    f=pd.DataFrame(rows);csv(OUT/'signal_funnel_daily.csv',f);return f

def plots(step,daily):
    plt.rcParams.update({'font.size':9})
    fig,axes=plt.subplots(1,2,figsize=(12,4.4),layout='constrained');x=np.arange(len(step))
    for i,(col,label) in enumerate([('net_cny','Base'),('slip1_net_cny','1 tick each side'),('latency500_net_cny','500 ms')]):axes[0].bar(x+(i-1)*.24,step[col],width=.24,label=label)
    axes[0].set_xticks(x,step.stage);axes[0].set_ylabel('Final 3-day net P&L (CNY)');axes[0].axhline(0,color='black',lw=.7);axes[0].legend(fontsize=8)
    dates=FOLDS['final'][1]
    for i,day in enumerate(dates):
        vals=[]
        for r in step.itertuples():
            a=daily[(daily.recipe==r.id)&(daily.phase=='final')&(daily.stress=='base')&(daily.day==day)];vals.append(float(a.entries.iloc[0]) if len(a) else 0)
        axes[1].bar(x+(i-1)*.24,vals,width=.24,label=day)
    axes[1].axhspan(8,12,color='green',alpha=.12);axes[1].set_xticks(x,step.stage);axes[1].set_ylabel('New one-lot entries/day');axes[1].legend(fontsize=8);fig.savefig(OUT/'plots'/'step_cost_and_daily.png',dpi=170);plt.close(fig)

def markdown_table(f,columns,rename=None):
    a=f[columns].copy()
    if rename:a=a.rename(columns=rename)
    def fmt(v):
        if pd.isna(v):return '不适用'
        if isinstance(v,(float,np.floating)):return f'{v:.2f}'
        return str(v)
    return a.map(fmt).to_markdown(index=False,disable_numparse=True)

def main():
    accuracy=all_accuracy();runs,daily,trades=trade_tables();summary=joined(accuracy,runs);feature,cross=explanations();step=selected_step_rows(summary)
    csv(OUT/'early_selected_step_comparison.csv',step);plots(step,daily);funnel=funnels(summary)
    auc=accuracy[accuracy.phase.eq('final')&accuracy.day.eq('ALL')];simple=summary[summary['mode'].isin(['diagnostic','v43_selected'])].copy();simple['direction_pct']=simple.direction_accuracy*100;simple['short_accuracy_pct']=simple.accuracy_short*100;simple['long_accuracy_pct']=simple.accuracy_long*100
    simple['stage']=pd.Categorical(simple.stage,categories=['S0','S1','L1','L2','F1','M1'],ordered=True);simple=simple.sort_values(['stage','model'])
    gate=summary[summary['mode'].eq('economic')];passed=[]
    for stage in ['S1','L1','L2','F1','M1']:
        ids=read(OUT/f'{stage}_strategy_selection.json')['qualified_ids'];early=pd.read_csv(OUT/f'{stage}_early_with_stress.csv')
        for ident in ids:
            stress=early[(early.id==ident)&early.stress.isin(['slip1','latency500'])].groupby('stress').net_cny.sum()
            if len(stress)==2 and (stress>0).all():passed.append(ident)
    official='cash' if not passed else passed[0]
    audit=read(OUT/'audit.json');count=read(OUT/'training_backtest_complete.json')
    converged=[]
    for p in (OUT/'models').glob('F1_sparse_64_*.joblib'):
        b=joblib.load(p);c=b['convergence'][-1];converged.append(dict(phase=p.stem.rsplit('_',1)[1],solver=c['solver'],iterations=max(c['n_iter']),max_iter=c['max_iter'],tolerance=c['tol'],projected_gradient=c['projected_gradient'],converged=c['converged']))
    convergence=pd.DataFrame(converged);csv(OUT/'sparse_convergence.csv',convergence)
    workbook=OUT/'逐步改进_模型准确率与逐日手数收益回撤成本.xlsx'
    readable=summary[['stage','model','mode','direction_accuracy','accuracy_short','accuracy_long','ap_short','ap_long','entries_by_day','trades','net_cny','net_per_lot','max_drawdown','slip1_entries_by_day','slip1_net_cny','slip1_net_per_lot','slip1_max_drawdown','latency500_entries_by_day','latency500_net_cny','latency500_net_per_lot','latency500_max_drawdown','fixed_extra100_net']].copy()
    for c in ['direction_accuracy','accuracy_short','accuracy_long']:readable[c]*=100
    readable['mode']=readable['mode'].map({'economic':'正净期望门槛','diagnostic':'关闭门槛的研究对照','matched_control':'固定相同策略规则','v43_selected':'v43历史选定策略'})
    readable=readable.rename(columns=dict(stage='实验步骤',model='模型',mode='回测口径',direction_accuracy='方向准确率%',accuracy_short='空头机会准确率%',accuracy_long='多头机会准确率%',ap_short='空头AP',ap_long='多头AP',entries_by_day='22/23/24日开仓手数',trades='完成交易手数',net_cny='累计净收益元',net_per_lot='单手净收益元',max_drawdown='浮动最大回撤元',slip1_entries_by_day='每边一跳逐日手数',slip1_net_cny='每边一跳净收益元',slip1_net_per_lot='每边一跳单手净收益元',slip1_max_drawdown='每边一跳回撤元',latency500_entries_by_day='500ms逐日手数',latency500_net_cny='500ms净收益元',latency500_net_per_lot='500ms单手净收益元',latency500_max_drawdown='500ms回撤元',fixed_extra100_net='固定成交加100元成本后净收益'))
    daily_read=daily[['stage','model','mode','phase','day','stress','entries','trades','net_cny','net_per_lot','mtm_drawdown','fixed_extra100_net']].rename(columns=dict(stage='实验步骤',model='模型',mode='回测口径',phase='前推折',day='交易日',stress='成本情景',entries='开仓手数',trades='完成交易手数',net_cny='当日净收益元',net_per_lot='当日单手净收益元',mtm_drawdown='当日浮动回撤元',fixed_extra100_net='固定成交加100元成本后净收益'))
    explanation=pd.DataFrame([
        ('结论','尚未实现每天约十手且盈利；正净期望门槛下全部空仓。'),
        ('手数','新开一手计一次；每张开平委托一手；实际持仓与待开仓合计最多十手。'),
        ('阅读顺序','先看中文汇总与中文逐日，再看各模型预测准确率、信号筛选和逐笔交易。'),
        ('机会准确率','汇总是十秒1.5倍成本标签；L2为可执行净盈利标签，不能与空间标签直接比较。高准确率可能只反映负例很多。'),
        ('单手收益','完成一笔开平后的净损益；无交易时留空，不算0元/手。'),
        ('压力测试','每边一跳与500ms分别重新成交；固定加100元仅对原成交额外扣成本。'),
        ('S0','v43旧模型及策略复用；本轮重新核算预测指标。'),
        ('S1/L1/L2','仅策略、多期限空间标签、可执行净收益标签。'),
        ('F1/M1','机会因子精简组合、小树等权或任务分工。方向与RV大多沿用旧分支。'),
        ('稀疏模型','三折均已继续优化到收敛，投影梯度低于1e-5，旧未收敛结果不进入正式表。'),
        ('数据边界','七日均是历史开发数据；前推划分不等于新增未见日期验证。')],columns=['项目','说明'])
    sheets=[('阅读说明',explanation),('中文模型汇总',readable),('中文逐日对照',daily_read),('每步每模型总表',summary),('提前选定阶段对照',step),('逐日手数收益回撤',daily),('各模型预测准确率',accuracy),('逐日信号筛选',funnel),('所有回放含压力',runs),('多期限标签覆盖',pd.read_csv(OUT/'label_coverage.csv')),('因子解释',feature),('组合因子定义',cross),('稀疏模型收敛记录',convergence),('推断耗时',pd.read_csv(OUT/'inference_timing.csv')),('逐笔交易',trades)]
    with pd.ExcelWriter(workbook,engine='openpyxl') as writer:
        for name,f in sheets:
            f=f.copy()
            for col in f:
                if col.endswith('_ns'):f[col]=f[col].map(lambda x:str(int(x)) if pd.notna(x) else '')
            f.to_excel(writer,sheet_name=name,index=False);ws=writer.sheets[name];ws.freeze_panes='C2';ws.auto_filter.ref=ws.dimensions
            from openpyxl.styles import Font,PatternFill
            for cell in ws[1]:cell.font=Font(bold=True,color='FFFFFF');cell.fill=PatternFill('solid',fgColor='234F70')
            for j,col in enumerate(f.columns,1):ws.column_dimensions[__import__('openpyxl').utils.get_column_letter(j)].width=min(36,max(14,len(col)+2))
            if name=='阅读说明':ws.column_dimensions['A'].width=20;ws.column_dimensions['B'].width=105
            for j,col in enumerate(f.columns,1):
                if pd.api.types.is_float_dtype(f[col]):
                    for cells in ws.iter_cols(min_col=j,max_col=j,min_row=2):
                        for cell in cells:cell.number_format='0.00E+00' if col in ['tolerance','projected_gradient'] else '0.0000' if 'AP' in col or col.startswith('ap') else '0.00'
    rename={'stage':'步骤','model':'模型','entries_by_day':'22/23/24日开仓手数','trades':'完成手数','net_cny':'净收益元','net_per_lot':'单手净收益元','max_drawdown':'逐行情回撤元','slip1_net_cny':'每边1跳净收益','latency500_net_cny':'500ms净收益','fixed_extra100_net':'固定成交每手加100元后','direction_pct':'方向准确率%','short_accuracy_pct':'空头机会准确率%','long_accuracy_pct':'多头机会准确率%','direction_accuracy':'方向准确率'}
    report=f'''# v44 多期限标签、成本匹配策略与模型精简：训练回测报告

已完成 {count['new_model_bundles']} 个新模型包（八种配置、三折），两种小组合，以及 {count['runs']} 次新策略回放。七个交易日均是之前反复研究的数据；本轮按时间前推重训、提前冻结选择，但**不是新增未见数据验证**。正式研究策略：**{official}**。

**本轮仍未实现“每天约十手且成本后盈利”。** 正净期望门槛下全部候选空仓；关闭门槛的有成交新候选均亏损。稀疏模型已按要求继续优化到三折全部收敛，收敛后的结果也没有改变盈利结论。

64因子XGBoost机会分支在独立历史阈值校准下，后三日6/6/4手、净亏3120元、每手−195元、回撤3420元；每边一跳和500ms延迟分别亏4500、4320元。它可以保留为精简候选，但在**相同数值阈值和EV映射**的控制实验中变为6/8/6手、亏5700元，不能把表面改善全部归因于删减因子。

多期限标签与新模型也没有确认预测提升：L1-XGBoost十秒1.5C双侧平均AP约0.1420，v43同家族约0.1695；稀疏64因子约0.1475。新旧预算不同，不能只把变化归因于标签。机会总准确率约94%主要受“没有机会”占多数影响，并不代表94%的开仓会盈利。

## 每一步的统一对照

下表每步的模型和预算均由6月17/18日选定，再应用于22/23/24日。这里列主动交易的研究诊断；关闭了正净期望准入，因此不具备正式启用资格。启用净期望门槛的候选另在Excel并列，不能把空仓的零亏损称为主动策略盈利。

{markdown_table(step,['stage','model','entries_by_day','trades','net_cny','net_per_lot','max_drawdown','slip1_net_cny','latency500_net_cny','fixed_extra100_net'],rename)}

![阶段收益、成本压力和逐日手数](../../04_实验结果/v44_多期限标签与成本匹配改进/plots/step_cost_and_daily.png)

“手数”指新开仓一手的次数；平仓也逐单一手，完整一轮开平算一笔。单手净收益=全部完成交易净损益/完成手数；零交易时应为不适用。回撤逐行情计浮动盈亏，包含开仓即产生的费用、滑点及价差。每日2000元停开线不保证最终亏损低于2000元，已有仓位及延迟仍可扩大损失。

## 每一种模型的预测准确率和对应交易结果

S0是v43冻结模型与冻结策略重读核算，其他步骤是本轮。方向是十秒末上涨/中性/下跌三分类；**机会标签始终是区间内达到阈值，不是十秒末涨跌幅**。L2机会改为明确执行政策下净盈利。因标签不同，L2与L1准确率不能直接排名。回归任务使用RMSE/R²，不用“准确率”。

{markdown_table(simple,['stage','model','direction_pct','short_accuracy_pct','long_accuracy_pct','entries_by_day','net_per_lot','max_drawdown','slip1_net_cny','latency500_net_cny'],rename)}

## 稀疏模型已继续优化到收敛

按用户要求，原先达到1000轮上限仍未收敛的SGD结果已移至历史目录。SAGA追加到2000轮仍未达到1e-5容差，随后使用同一多分类弹性惩罚逻辑回归目标的确定性约束求解，从旧模型系数继续优化。每个权重分解为非负正/负部分，使L1惩罚精确转为线性项，由L-BFGS-B优化；必须验证约束投影梯度≤1e-5才写正式检查点。独立小数据例与SAGA求解的概率误差小于0.0001。收敛后重新做概率校准、早期策略选择及最终回放。这里是数值收敛，不能据此声称盈利或泛化。

{markdown_table(convergence.assign(tolerance=convergence.tolerance.map(lambda x:f'{x:.0e}'),projected_gradient=convergence.projected_gradient.map(lambda x:f'{x:.2e}')),['phase','solver','iterations','max_iter','tolerance','projected_gradient','converged'])}

该修订发生在初版计算完成前后，触发原因是用户要求解决未收敛，不是依据后三日盈亏改参数。其他树模型保留首次冻结；稀疏分支使用独立的修订冻结文件，重新选定早期策略后才训练它的最终模型。历史v43的线性/SVM收敛限制仍属于S0旧模型记录，本次继续优化的是v44新稀疏分支。

Excel同时给出每个期限、倍数、方向和交易日的准确率、平衡准确率、精确率、召回率、AP、正例率、多数类基准和校准损失。机会正例稀少，“总是没有机会”本身准确率就很高，所以必须结合AP/召回率/成本后的收益阅读。方向和波动率沿用v43对应家族的冻结输出，以隔离本轮机会标签变化；因此部分模型方向准确率相同是设计结果。F1只压缩机会分支，完整系统仍依赖原515因子的方向/RV分支，不能宣称整个策略已只用32/64因子。

另提供F1固定对照：完全沿用早期选定L1-XGBoost的数值入场阈值、EV映射和退出规则，仅换机会预测输出。普通F1表允许历史校准阈值随模型变化；固定对照用于排除这一差异。L1/L2新树统一180轮深度3，而S1复用v43原预算，因此S1到L1的差异同时包含标签结构与机会模型预算变化，不能全部归因于标签。

{markdown_table(summary[summary['mode'].eq('matched_control')],['model','entries_by_day','net_cny','net_per_lot','max_drawdown','slip1_net_cny','latency500_net_cny'],rename)}

## 实验定义与防止前视

- S1：冻结CatBoost/XGBoost/LightGBM预测，改用净止盈0.5C、相对开仓即刻清算亏损再容忍0.5C的止损；20秒订单间隔、持续事件去重；最多15次日开仓、最多十手实际与待成交合计；禁止通过反方向新开仓对冲已有头寸。
- L1：保持515因子及5秒追加窗口，同一浅树模型共享期限和多空条件，输出5/8/10秒区间最大空间的四档：≤1.2C、(1.2C,1.5C]、(1.5C,1.7C]、>1.7C。三个门槛是嵌套事件，不当作互斥三分类。概率满足门槛越高概率越低、期限越长概率越高；交易机会分数取三期限1.5C概率均值。
- L2：100ms后按真实ask/bid开仓，触发后再延迟100ms平仓，含一手盘口深度；训练有限5/8/10秒政策的实际净盈利分类与净收益/C回归。先触及止盈后跳回原价仍可能净亏，标签按真实延迟成交结果计算。取消和未来不可判定分开记录，不把不可判定标成负例。它不是1.5C中间价空间标签的同义替换。
- F1：只用拟合期相关性排序和冗余控制，比较机会分支515、32、64因子，再加12个有明确公式的水平/变化/波动组合，并训练稀疏弹性逻辑分类基线。浅树180轮深度3，标签和预算固定。全部特征列、系数及历史校准段分组置换结果已落盘。
- M1：比较两个树模型等权与任务分工，方向、波动率、机会来源按早期指标冻结。全11模型融合保留为S0对照；未用后三日重新挑权重。
- 因果两秒锚点采样在标签过滤前完成；拟合最多8000个均匀时间锚点，校准历史再分概率校准与政策校准，中间180秒隔离。预测覆盖所有已有因子时间点，未来缺失标签不决定是否开仓。
- 成本C=当时价差×100元+开仓费20元+双边各半跳合计100元；买ask卖bid已体现价差，实际净收益不重复扣价差。阈值只取以前历史的事件频率，不提前对当天分数做Top10。正净期望是历史分箱估计，不保证未来收益；分箱对收益/C裁剪仅用于稳健校准，报告收益均保留完整损益。
- 开仓后每个新因子时点继续预测；反向概率≥0.55即逐手申请退出。十秒后可因持续1秒的负继续持有代理值退出，代理值把已沉没的开仓成本加回；正值可继续，安全上限60秒。它没有使用持仓年龄/浮盈等状态训练，不能冒称已验证的持仓价值模型。

## 成本压力和逐日证据

每个步骤、每个模型均报告基准、每边从半跳增至一跳、延迟从100ms增至500ms的完整策略重放；每一情景有独立的逐日开仓手数、单手净收益与回撤。额外列“固定成交每手再扣100元”，只改变费用不重新成交，不能与完整重放混为一谈。完整逐笔记录包括决策/成交/退出时间、方向、预测概率、止盈止损、费用与退出原因。

## 审计与适用范围

{audit['behavior_tests']}项行为测试通过；独立原始报价复核{audit['independent_raw_quote_labels']}项新标签，并与v43的十秒内标签核对{audit['all_v43_10s_path_labels_reconciled']}个双侧标签。重载{audit['serialized_models']}个新模型、抽样复现{audit['replayed_predictions']}行预测；{audit['independent_ledger_and_mtm_replays']}份账本逐行情重建净值与回撤，{audit['trade_rows']}条交易核对。每单一手、共享盘口深度、实际与待成交≤10手、无遗留仓位。

训练早期发现并修复了事件计数整数溢出和继续持有时重复计开仓成本的问题；受影响的临时输出移入superseded目录，正式早期选择及后三日均使用修复版。相关修订、冻结时间、输入哈希、源代码哈希随结果保存。

七日反复试验、仅两个早期选择日与三个后段日期，不能证明“每天十手且稳定盈利”。当前仍须按经济性、频率、成本稳健性一起验收。未单独训练持仓状态模型：当前前推真实开仓事件不足以支持新的状态模型选择；保留已验证的规则退出和可审计代理值，下一轮增加新日期后再建立持仓状态目标。

## 依据本轮结果，下一轮优先做什么

|方案|本轮依据|具体下一步|通过条件|
|---|---|---|---|
|A：把方向与成交结果统一，优先级最高|目前方向仍是十秒末三分类；区间机会的AP改善未转为盈利，L2也只小幅超过类别先验|保留5/8/10秒，方向改为“可执行上行目标先到/下行目标先到/均未到”；取消、超时、先止损单独记录；以1.2/1.5/1.7C分别定义净目标并同步改退出|同一新日期上，选择方向后的盈利精确率和单手净收益共同提升，压力下仍正|
|B：保留64因子作为精简候选，增加有方向含义的组合|64因子降低了机会分支规模，但固定规则对照没有稳定优势；12个机械水平/变化组合也未形成正收益|优先检验有符号订单流持续、微价格压力与可成交深度恢复等分组；每次只增加一组，并检查与现有515因子重复程度|相同标签、模型、数值阈值下改善，而非仅因手数减少；同时降低推断耗时|
|C：按真实入场候选校准政策净收益，再建持仓增量价值|现有历史EV分箱全部否决开仓；强行关闭门槛后更多成交仍亏；当前继续持有只是成本加回代理|在严格折外候选事件上，条件化方向、价差和成交延迟校准真实政策净收益；积累足够持仓状态后预测“继续5/10秒减立即清算”的增量价值|不重复扣沉没成本；事件去重后仍正期望；持仓退出改动在固定入场配对上有效|
|D：冻结简单模型，增加真正的新交易日|七日反复尝试已经无法承担独立验收；小组合未优于单模型成本收益|优先保留64因子树与已收敛稀疏逻辑作为两个可解释对照，冻结后收集10–20个新增日，再逐步扩展|逐日8–12手达标率、单手净收益、浮动回撤、两档成本压力同时验收；不按累计利润单项过关|

不建议当前直接扩大模型规模、扩大仓位，或为凑每天十手继续下调门槛。接下来更有价值的是统一方向/机会/退出的可执行目标，并用新日期验证；这些是下一轮建议，不计作本轮已完成训练的结果。

## 交付

- [完整Excel：逐步、逐模型、逐日与压力](../../04_实验结果/v44_多期限标签与成本匹配改进/{workbook.name})
- [所有预测指标CSV](../../04_实验结果/v44_多期限标签与成本匹配改进/all_prediction_metrics.csv)
- [逐日手数、净收益和回撤CSV](../../04_实验结果/v44_多期限标签与成本匹配改进/all_daily_results.csv)
- [每步每模型汇总CSV](../../04_实验结果/v44_多期限标签与成本匹配改进/step_model_summary.csv)
- [独立审计](../../04_实验结果/v44_多期限标签与成本匹配改进/audit.json)
'''
    (DOC/'训练回测与逐步改进报告.md').write_text(report)
    (OUT/'README.md').write_text('# v44 已完成训练与回测\n\n[报告](../../02_研究文档/v44/训练回测与逐步改进报告.md) · [完整Excel]('+workbook.name+')\n\nS0为v43复用对照，S1/L1/L2/F1/M1为本輪策略或新模型。正式准入与诊断对照分列；七日均为历史开发数据。\n')
    dump(OUT/'completion.json',dict(official=official,models=count['new_model_bundles'],replays=count['runs'],audit_passed=True,report=str(DOC/'训练回测与逐步改进报告.md'),workbook=str(workbook),economic_final_trades=int(gate.trades.sum()),economic_final_net=float(gate.net_cny.sum())))
    print(step[['stage','model','entries_by_day','net_cny','net_per_lot','max_drawdown','slip1_net_cny','latency500_net_cny']].to_string(index=False),flush=True)

if __name__=='__main__':main()
