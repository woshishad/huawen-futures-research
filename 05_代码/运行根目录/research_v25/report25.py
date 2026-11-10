"""Report figures and aggregate outcomes without selecting on final dates."""
from common25 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    models=list(MODELS);names=['GRU 120s','LSTM 120s','LSTM 300s'];x=np.arange(3)
    metrics=pd.read_csv(OUT/'模型方向与经济得分.csv');values=pd.read_csv(OUT/'多空净收益预测得分.csv')
    tails=pd.read_csv(OUT/'净收益尾部与覆盖.csv');strategies=pd.read_csv(OUT/'最终策略结果.csv')
    fig,axes=plt.subplots(1,2,figsize=(12,5.5),constrained_layout=True)
    final=metrics[metrics.phase.eq('final')].set_index('model').loc[models]
    axes[0].bar(x,final.accuracy*100,color=['#657b83','#268b83','#aa6c4d'])
    axes[0].axhline(41.1354,color='#555555',linestyle='--',label='Prior tree on matched rows: 41.14%')
    axes[0].set(xticks=x,xticklabels=names,ylabel='Three-class direction accuracy (%)',ylim=(30,43),title='Same 40,639 valid direction labels')
    axes[0].legend(fontsize=8,loc='lower left')
    v=values[values.phase.eq('final')&values.model.eq('lstm300')]
    xx=np.arange(4);axes[1].bar(xx-.17,v.constant_rmse,.33,label='Historical-mean predictor',color='#939b9e')
    axes[1].bar(xx+.17,v.rmse,.33,label='LSTM 300s',color='#268b83')
    axes[1].set(xticks=xx,xticklabels=v.target,ylabel='Net-return RMSE (ticks)',title='Economic prediction improves only slightly')
    axes[1].legend(fontsize=8,loc='lower left');fig.savefig(OUT/'方向和收益预测得分.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5.5),constrained_layout=True)
    for offset,target,label,color in [(-.17,'long120','Long 120s policy','#4381a2'),(.17,'short120','Short 120s policy','#aa6c4d')]:
        t=tails[tails.target.eq(target)].set_index('model').loc[models]
        axes[0].bar(x+offset,t.ev_max,.33,label=label,color=color)
    axes[0].axhline(0,color='#333333',lw=1);axes[0].set(xticks=x,xticklabels=names,ylabel='Highest predicted after-cost return (ticks)',title='No model forecasts positive net value')
    axes[0].legend(fontsize=8,loc='lower left')
    for offset,mode,label,color in [(-.24,'direction','Direction only','#4381a2'),(0.,'rank','Historical q99 ranking','#aa6c4d'),(.24,'net','Positive net gate (0 trades)','#268b83')]:
        t=strategies[strategies['mode'].eq(mode)].set_index('model').loc[models]
        axes[1].bar(x+offset,t.net_cny,.22,label=label,color=color)
        if mode=='net':axes[1].scatter(x+offset,t.net_cny,color=color,marker='s',s=22)
    axes[1].set(xticks=x,xticklabels=names,ylabel='Net CNY, one contract',ylim=(-8200,600),title='Rejecting losses is not a profitable strategy')
    axes[1].legend(fontsize=8,loc='lower left');fig.savefig(OUT/'正收益门槛和策略结果.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5.5),constrained_layout=True)
    bins=pd.read_csv(OUT/'收益与概率分箱.csv')
    for side,color in [('long120','#4381a2'),('short120','#aa6c4d')]:
        z=bins[bins.model.eq('lstm300')&bins.target.eq(side)]
        axes[0].plot(z.historical_quantile_bin,z.actual_net,marker='o',color=color,label=f'{side}: actual net')
        axes[0].plot(z.historical_quantile_bin,z.predicted_net,linestyle='--',color=color,label=f'{side}: predicted net')
    axes[0].axhline(0,color='#333333',lw=1);axes[0].set(xlabel='Score bins fixed from June18 (0=lowest)',ylabel='Average net return (ticks)',title='Higher predicted values still lose on average')
    axes[0].set_xticks(range(5));axes[0].legend(fontsize=8,loc='upper left')
    history=pd.read_csv(OUT/'长历史依赖诊断.csv')
    axes[1].plot(history.zero_features_older_than_seconds,history.mean_net_ticks_change,marker='o',color='#268b83')
    axes[1].set(xticks=[8,60,120],xlabel='Zero normalized features older than N seconds',ylabel='Mean absolute net prediction change (ticks)',title='The LSTM does use older snapshots')
    fig.savefig(OUT/'收益校准和长历史依赖.png',dpi=150);plt.close(fig)
    resources=pd.read_csv(OUT/'模型资源.csv')
    summary=dict(version='v25',model_bundles=9,architectures=['gru120','lstm120','lstm300'],
        windows=[120,300],features=438,common_complete_anchors=read(OUT/'prepared.json')['common_ready'],
        final_prediction_rows=54128,final_valid_direction_rows=40639,selection=read(OUT/'frozen_selection.json'),
        all_net_models_zero_trades=bool(strategies[strategies['mode'].eq('net')].trades.eq(0).all()),
        lstm300_direction_net=float(strategies.set_index('tag').loc['final_lstm300_direction','net_cny']),
        lstm300_rank_net=float(strategies.set_index('tag').loc['final_lstm300_rank','net_cny']),
        training_inference_seconds=float(resources.elapsed_seconds.sum()),gpu_peak_gib=float(resources.gpu_peak_gib.max()),
        rss_peak_gib=float(resources.rss_gib.max()),audit=read(OUT/'audit.json'),production_policy='cash',independent_unseen=False)
    dump(OUT/'summary.json',summary);print('SUMMARY',summary,flush=True)

if __name__=='__main__':main()
