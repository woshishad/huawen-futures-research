"""展示实际规则成交与排序脆弱性，不用未来图形产生新信号。"""

from common13 import *
from sc_data_research import chinese_plot_style
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from zoneinfo import ZoneInfo


NAMES = {"build_follow":"增仓趋势延续","unwind_follow":"减仓趋势延续","burst_breakout":"放量突破",
         "exhaustion_reverse":"减仓衰竭反转","opening_follow":"开盘冲击延续","pullback_resume":"趋势回撤恢复"}


def main():
    """只读取已冻结结果，图中成交价为bid/ask及滑点后的实际回测价格。"""
    chinese_plot_style()
    results = pd.read_csv(OUT/"策略回测.csv")
    rules = results[(results.kind=="rule")&(results.phase=="final")].set_index("strategy").loc[list(NAMES)]
    sensitivity = pd.read_csv(OUT/"删日与局部敏感性.csv")
    chosen = sensitivity[sensitivity.model=="cat_event_added"].set_index("omitted")
    fig,axes = plt.subplots(1,2,figsize=(14,5.5))
    y = np.arange(len(rules))
    axes[0].barh(y-.18,rules.gross_cny,height=.32,color="#24748a",label="扣费前，已含价差和滑点")
    axes[0].barh(y+.18,rules.net_cny,height=.32,color="#b95147",label="扣手续费后")
    axes[0].set_yticks(y,[NAMES[n] for n in rules.index])
    axes[0].invert_yaxis()
    axes[0].axvline(0,color="#555555",linewidth=.8)
    axes[0].set(title="后三日：六条规则诊断回测均亏损",xlabel="人民币，单手；未通过历史门控，不是部署成绩")
    axes[0].legend(fontsize=8,loc="lower left")
    rows = ["无","2026-06-22","最高净预测时点正负0秒，事后诊断","最高净预测时点正负8秒，事后诊断"]
    labels = ["完整后三日","剔除6月22日","剔除最高排名1个时点","剔除该点前后8秒"]
    axes[1].barh(np.arange(4),chosen.loc[rows,"lift"],color=["#24748a","#c3a24e","#b95147","#94668c"])
    axes[1].set_yticks(np.arange(4),labels)
    axes[1].invert_yaxis()
    axes[1].axvline(1,color="#666666",linestyle="--")
    axes[1].set(title="新增因子事件模型：排序提升依赖单个时点",xlabel="金额AP / 金额基准；不是收益倍数")
    for i,value in enumerate(chosen.loc[rows,"lift"]):
        axes[1].text(value+.03,i,f"{value:.2f}",va="center",fontsize=10)
    axes[1].set_xlim(0,3.8)
    fig.tight_layout()
    fig.savefig(OUT/"01_规则损益与排序敏感性.png",dpi=160)
    plt.close(fig)
    # 选择已冻结规则的第一笔真实诊断交易作解释，不据此反调规则。
    t = pd.read_csv(OUT/"trades/build_follow_final.csv").iloc[0]
    books = joblib.load(ROOT/OLD["books_path"])
    q = books[t.session_id]
    clock = pd.to_datetime(q.ts_ns,utc=True).dt.tz_convert("Asia/Shanghai")
    decision,entry,exit_time = [pd.Timestamp(int(t[n]),unit="ns",tz="UTC").tz_convert("Asia/Shanghai") for n in ("decision_ns","entry_ns","exit_ns")]
    fig,axes = plt.subplots(2,1,figsize=(14,8),gridspec_kw={"height_ratios":[1.1,1]})
    fig.subplots_adjust(left=.08,right=.97,top=.86,bottom=.09,hspace=.42)
    fig.suptitle("日内下跌，不等于此刻做空8秒能盈利",x=.08,ha="left",y=.965,fontsize=20)
    fig.text(.08,.913,f"增仓延续规则首笔：卖出 {t.entry_price:.1f}，买回 {t.exit_price:.1f}；成交价差损益 {t.gross_cny:.0f}元，手续费 {t.fee_cny:.0f}元，净损益 {t.net_cny:.0f}元",fontsize=11)
    axes[0].plot(clock,(q.bid_price1+q.ask_price1)/2,color="#24748a",linewidth=.85)
    axes[0].axvline(decision,color="#b95147",linestyle="--",label="09:08:28规则发单")
    axes[0].set(title="6月22日早盘一：中间价仅作走势观察",ylabel="元/桶")
    axes[0].legend(loc="upper right")
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M",tz=ZoneInfo("Asia/Shanghai")))
    keep = (q.ts_ns>=int(t.decision_ns)-20*10**9)&(q.ts_ns<=int(t.exit_ns)+20*10**9)
    axes[1].step(clock[keep],q.bid_price1[keep],where="post",color="#24748a",label="买一bid")
    axes[1].step(clock[keep],q.ask_price1[keep],where="post",color="#569182",label="卖一ask")
    axes[1].axvspan(entry,exit_time,color="#f1e1df",alpha=.8)
    axes[1].scatter(entry,t.entry_price,marker="v",s=75,color="#b95147",zorder=4,label="实际卖出价（含滑点）")
    axes[1].scatter(exit_time,t.exit_price,marker="^",s=75,color="#915c88",zorder=4,label="实际买回价（含滑点）")
    axes[1].annotate(f"卖出 {t.entry_price:.1f}",(entry,t.entry_price),xytext=(-65,-26),textcoords="offset points",arrowprops=dict(arrowstyle="->",color="#b95147"),fontsize=10)
    axes[1].annotate(f"买回 {t.exit_price:.1f}",(exit_time,t.exit_price),xytext=(22,23),textcoords="offset points",arrowprops=dict(arrowstyle="->",color="#915c88"),fontsize=10)
    axes[1].set(title=f"局部盘口：{t.exit_reason}退出，实际持仓 {t.holding_seconds:.3f}秒",xlabel="北京时间",ylabel="元/桶")
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S",tz=ZoneInfo("Asia/Shanghai")))
    axes[1].legend(loc="lower right",fontsize=8,ncol=2)
    for ax in axes:
        ax.ticklabel_format(axis="y",useOffset=False,style="plain")
    fig.savefig(OUT/"02_实际交易局部复盘.png",dpi=160)
    plt.close(fig)
    print("两张实证复盘图已生成",flush=True)


if __name__=="__main__":
    main()
