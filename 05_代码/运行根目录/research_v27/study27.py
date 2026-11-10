"""Trace all retained prediction components and matched trade differences."""
from common27 import *


def main():
    selection=read(OUT/'model_selection.json')
    old=pd.read_csv(WORKSPACE/'04_实验结果/v18_规则模型融合/预测指标_final.csv')
    old=old[old.policy.eq('take2')].set_index('model')
    vol=pd.read_csv(V21/'预测指标_final.csv').query("scope=='final'").iloc[0]
    scores=pd.read_csv(OUT/'direction_scores_final.csv').query("scope=='final'").set_index('model')
    rows=[]
    for name,key,desc,params in [
        ('基础收益CatBoost','cat','当前438因子；成交概率、多空条件盈利概率；训练期条件盈亏均值合成净值','100轮/深度4/lr0.05/L2=30'),
        ('完整60秒GRU','gru','每条快照438因子+age/gap/present；输出多空盈利概率，复用同折成交及幅度','441→32投影/单层GRU32/AdamW lr0.0006/最多12轮'),
        ('规则收益融合','stack_rules','54列基础模型分数、规则、交互；多空收益及辅助概率头','Ridge alpha100；Logistic C0.02；OOF前推分数训练')]:
        r=old.loc[key]
        rows.append(dict(component=name,input_task=desc,params=params,domain=int(r.samples),
            metric='profit_AP',score=float(r.event_ap),source='v18/预测指标_final.csv:take2'))
        rows.append(dict(component=name,input_task=desc,params=params,domain=int(r.samples),
            metric='net_RMSE_ticks',score=float(r.net_rmse),source='v18/预测指标_final.csv:take2'))
    for role,mid in [('原方向基线','base_n250')]+[(k,r['id']) for k,r in selection['roles'].items()]:
        r=scores.loc[mid]
        for metric,col in [('direction_accuracy','accuracy'),('direction_LogLoss','logloss'),('balanced_accuracy','balanced_accuracy')]:
            rows.append(dict(component=f'方向CatBoost/{role}',input_task='当前440因子/未来8秒涨平跌',params=mid,
                domain=int(r.samples),metric=metric,score=float(r[col]),source='v27/direction_scores_final.csv'))
    for metric,col in [('range_MAE_ticks','range_mae'),('range_RMSE_ticks','range_rmse'),('large_range_precision','gate_precision')]:
        rows.append(dict(component='可选振幅CatBoost',input_task='当前440因子/未来8秒中间价峰谷振幅',
            params='250轮/深度4/lr0.04/L2=30',domain=int(vol.samples),metric=metric,score=float(vol[col]),source='v21/预测指标_final.csv'))
    csv(OUT/'模型组件与评分.csv',pd.DataFrame(rows))
    comps=[]
    ids=sorted(set(CONTROLS)|{r['id'] for r in selection['roles'].values()})
    for mid in ids:
        for variant in VARIANTS:
            base=pd.read_csv(OUT/'trades'/f'base_n250_{variant}_final_base.csv')
            own=pd.read_csv(OUT/'trades'/f'{mid}_{variant}_final_base.csv')
            cols=['decision_ns','entry_ns','exit_ns','direction','entry_price','exit_price','net_cny']
            comps.append(dict(model=mid,variant=variant,same_trades=base[cols].equals(own[cols]),
                new_entries=len(set(own.decision_ns)-set(base.decision_ns)),removed_entries=len(set(base.decision_ns)-set(own.decision_ns)),
                net_cny=float(own.net_cny.sum()),baseline_net=float(base.net_cny.sum())))
    csv(OUT/'matched_trade_comparison.csv',pd.DataFrame(comps))
    print(pd.DataFrame(comps).to_string(index=False),flush=True)


if __name__=='__main__':main()
