"""Generate compact charts and report tables from verified records."""
from common24 import *
from model24 import metrics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    m=pd.read_csv(OUT/'全部模型得分.csv');final=m[m.phase.eq('final')].set_index('model')
    paths=pd.read_parquet(OUT/'上轮实际持仓路径.parquet')
    losses=pd.read_csv(OUT/'上轮方向正确亏损归因.csv').query("entry=='direction_only' and correct==True and final_net<0")
    fig,ax=plt.subplots(figsize=(11,5.8),constrained_layout=True)
    for i,r in enumerate(losses.itertuples(index=False),1):
        p=paths[paths.entry.eq(r.entry)&paths.decision_ns.eq(r.decision_ns)]
        ax.plot(p.elapsed,p.net_cny,label=f'Trade {i}: peak {r.peak_net:.0f}, final {r.final_net:.0f}')
    ax.axhline(0,color='#222222',lw=1,label='Net break-even');ax.axhline(200,color='#22846f',linestyle='--',label='Take-profit trigger +200')
    ax.set(xlabel='Seconds since entry fill',ylabel='Opposing bid/ask net liquidation value (CNY)',
        title='Five correct 8-second directions: none became net profitable during actual holding')
    ax.legend(fontsize=8,ncol=2,loc='lower left');ax.grid(alpha=.2)
    fig.savefig(OUT/'方向正确亏损路径.png',dpi=150);plt.close(fig)
    names=['GRU60','GRU120','MultiScale120'];x=np.arange(3)
    fig,axes=plt.subplots(1,2,figsize=(11,5.5),constrained_layout=True)
    axes[0].bar(x,final.loc[names].accuracy*100,color=['#4381a2','#268b83','#b17848'])
    axes[0].axhline(36.2778,color='#777777',linestyle='--',label='Largest observed class 36.28%')
    axes[0].axhline(41.4412,color='#b14343',linestyle=':',label='Prior current-vector tree 41.44%')
    axes[0].set(xticks=x,xticklabels=names,ylabel='Three-class accuracy (%)',ylim=(30,44),title='Jun 22-24: weak predictive signal')
    axes[0].legend(fontsize=8,loc='lower left')
    axes[1].bar(x-.17,final.loc[names].net8_long_mae,.33,label='Long net8 MAE',color='#4381a2')
    axes[1].bar(x+.17,final.loc[names].net8_short_mae,.33,label='Short net8 MAE',color='#b17848')
    axes[1].axhline(1.5396,color='#777777',linestyle='--',label='Historical mean baseline ~1.54')
    axes[1].set(xticks=x,xticklabels=names,ylabel='MAE (ticks)',title='Executable 8s return estimates')
    axes[1].legend(fontsize=8,loc='lower left');fig.savefig(OUT/'预测得分比较.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,5.8),constrained_layout=True)
    names=['Old rule control','Old direction + base','Old direction + factors','GRU120 + base','GRU120 + factors','MultiScale + selected','Rule + new GRU','Rule + MultiScale']
    values=[560,-8660,-7460,-5900,-7120,-6580,-1560,-740]
    ax.barh(names,values,color=['#268b83']+['#aa6457']*7);ax.axvline(0,color='#333333',lw=.8)
    ax.set(xlabel='Net CNY, one contract including fees/spread/slippage',title='Longer holding and causal factor exits: no new profitable strategy')
    ax.grid(axis='x',alpha=.2);fig.savefig(OUT/'策略与融合结果.png',dpi=150);plt.close(fig)
    dependence=pd.concat([pd.read_csv(OUT/'长历史依赖诊断.csv'),pd.read_csv(OUT/'多尺度历史依赖诊断.csv')])
    fig,ax=plt.subplots(figsize=(9.5,5),constrained_layout=True)
    for model,g in dependence.groupby('model',sort=False):
        ax.plot(g.historical_features_zeroed_before_seconds,g.mean_absolute_probability_change,marker='o',label=model)
    ax.set_yscale('log');ax.set_xticks([8,30,60]);ax.set(xlabel='Replace feature snapshots older than N seconds by training-center values',
        ylabel='Mean absolute probability change (log scale)',title='Inputting long history does not guarantee a GRU uses it')
    ax.legend();ax.grid(alpha=.2);fig.savefig(OUT/'历史依赖对照.png',dpi=150);plt.close(fig)
    # Keep timestamp columns integer even when different model records omit a field.
    records=[read(p) for p in sorted((OUT/'models').glob('*.json'))]
    resource=pd.DataFrame([{k:v for k,v in r.items() if k not in ('files','metrics')} for r in records])
    for name in ('last_train_ns','last_label_ns','next_ns'):
        resource[name]=pd.array([r.get(name) for r in records],dtype='Int64')
    csv(OUT/'全部模型资源.csv',resource)
    labels=pd.read_parquet(OUT/'labels.parquet');day_records=[]
    for stem in ('gru60','gru120','multiscale120'):
        bundle=joblib.load(OUT/'models'/f'{stem}_final.joblib');f=pd.read_parquet(OUT/'predictions'/f'{stem}_final.parquet')
        for day,g in f.groupby('trade_date'):
            day_records.append(dict(model=stem,day=day,**metrics(g,labels,bundle['class_prior'],bundle['target_means'])))
    csv(OUT/'逐日模型得分.csv',pd.DataFrame(day_records))
    audits=[read(OUT/p) for p in ('audit.json','multiscale_audit.json','fusion_audit.json')]
    dump(OUT/'summary.json',dict(version='v24',models=9,architectures=3,full_snapshot_features=438,window_seconds=[60,120],
        direction_label_seconds=8,holding_caps_seconds=[60,120],no_eight_second_forced_exit=True,
        original_selection=read(OUT/'frozen_selection.json'),multiscale_selection=read(OUT/'multiscale_selection.json'),
        correct_direction_losers=5,losers_ever_net_positive=0,protected_files=len(read(OUT/'plan.json')['protected']),
        independent_strategy_replays=sum(a['independent_replays'] for a in audits),
        independent_trade_records=sum(a['independent_trade_records'] for a in audits),
        fixed_entry_independent_replays=read(OUT/'窗口差异与配对核验.json')['paired_replays'],
        total_training_and_inference_seconds=float(resource.elapsed_seconds.sum()),max_pytorch_gpu_gib=float(resource.gpu_peak_gib.max()),
        production_policy='cash',independent_unseen=False))
    print('REPORT',read(OUT/'summary.json'),flush=True)

if __name__=='__main__':main()
