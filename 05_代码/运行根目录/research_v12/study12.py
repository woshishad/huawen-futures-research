"""先研究原始结构、采样、样本重叠、尾部裁剪及概率和盈亏幅度失配。"""

from common12 import *
from sc_data_research import read_raw, prepare_stream, md_table


def main():
    """诊断读取标签但不训练；发现的问题将写入下一阶段冻结计划。"""
    OUT.mkdir(exist_ok=True)
    raw=read_raw();stream=prepare_stream(raw)
    schema=[]
    for c in raw:
        schema.append(dict(字段=c,类型=str(raw[c].dtype),缺失=int(raw[c].isna().sum()),唯一值=int(raw[c].nunique()),
                           全零=bool((raw[c]==0).all()) if pd.api.types.is_numeric_dtype(raw[c]) else False))
    csv(OUT/"原始字段结构.csv",pd.DataFrame(schema))
    active=stream[(stream.session_name!="非连续竞价")&stream.top_valid].copy()
    d=load_data();labels=load_labels();np.testing.assert_array_equal(d.ts_ns,labels.ts_ns)
    daily=[];clusters=[];exit_rows=[]
    for day,g in active.groupby("trade_date",sort=True):
        gaps=g.groupby("session_id").ts_ns.diff().dropna()/1e9
        same=g.groupby("session_id")[["bid_price1","ask_price1"]].diff().eq(0).all(axis=1)
        rows=np.flatnonzero((d.trade_date==day).to_numpy());lab=labels.iloc[rows];filled=lab.filled
        y=lab.loc[filled,["net_long","net_short"]].to_numpy()
        pos=y[y>0];neg=-y[y<0]
        daily.append(dict(交易日=day,有效报价=len(g),决策数=len(rows),报价间隔中位秒=float(gaps.median()),
                          报价间隔P90秒=float(gaps.quantile(.9)),超过5秒间隔=int((gaps>5).sum()),
                          买卖一价格均不变比例=float(same.mean()),入场可成交=int(filled.sum()),盈利方向样本=int((y>0).sum()),
                          盈利方向比例=float((y>0).mean()),平均盈利跳=float(pos.mean()),平均亏损跳=float(neg.mean()),
                          盈亏均值对应保本概率=float(neg.mean()/(pos.mean()+neg.mean())),
                          盈利中仅0点2跳比例=float(np.isclose(pos,.2).mean())))
        for side in SIDES:
            z=d.iloc[rows][["ts_ns","session_id"]].copy();z["net"]=lab[f"net_{side}"].to_numpy()
            z=z[z.net>0]
            group=((z.session_id!=z.session_id.shift())|(z.ts_ns.diff()>int(8e9))).cumsum()
            for _,part in z.groupby(group,sort=False):
                clusters.append(dict(交易日=day,方向=side,开始纳秒=int(part.ts_ns.iloc[0]),结束纳秒=int(part.ts_ns.iloc[-1]),
                                     时点数=len(part),最优净跳=float(part.net.max())))
            for reason,q in lab[lab.filled].groupby(f"reason_{side}",sort=True):
                exit_rows.append(dict(交易日=day,方向=side,退出原因=reason,样本数=len(q),盈利数=int((q[f"net_{side}"]>0).sum()),
                                      平均净跳=float(q[f"net_{side}"].mean()),
                                      持仓P99秒=float(((q[f"exit_{side}"]-q.entry_ns)/1e9).quantile(.99))))
    daily=pd.DataFrame(daily);clusters=pd.DataFrame(clusters)
    csv(OUT/"逐日数据形态.csv",daily);csv(OUT/"盈利聚集片段.csv",clusters);csv(OUT/"退出触发与兑现.csv",pd.DataFrame(exit_rows))
    density=clusters.groupby("交易日").agg(盈利方向时点=("时点数","sum"),机会片段数=("时点数","size"),最大片段时点=("时点数","max")).reset_index()
    csv(OUT/"盈利样本独立程度.csv",density)
    calibration=[];tails=[];saturation=[]
    for _,days,suffix in FOLDS:
        bundle=joblib.load(SOURCE/"models"/f"cat_dense_extra12_{suffix}.joblib")
        rawscore=pd.read_parquet(SOURCE/"predictions"/f"cat_dense_extra12_{suffix}.parquet")
        adjusted=pd.read_parquet(SOURCE/"adjusted"/f"cat_dense_extra12_{suffix}.parquet")
        lab=labels.set_index("ts_ns").loc[rawscore.ts_ns].reset_index(drop=True)
        current=d.set_index("ts_ns").loc[rawscore.ts_ns].reset_index()
        filled=lab.filled.to_numpy()&eligible(current).to_numpy()
        for title,s in (("原始",rawscore),("校准",adjusted)):
            for side in SIDES:
                for bucket,left,right in (("全部",0,1), ("低于1%",0,.01),("1%-5%",.01,.05),("5%-20%",.05,.2),("20%以上",.2,1)):
                    ok=filled&(s[f"p_{side}"].to_numpy()>=left)&(s[f"p_{side}"].to_numpy()<right+1e-12)
                    if not ok.any():continue
                    y=lab.loc[ok,f"net_{side}"];prob=s.loc[ok,f"p_{side}"];gain=s.loc[ok,f"gain_{side}"];loss=s.loc[ok,f"loss_{side}"]
                    calibration.append(dict(阶段=suffix,口径=title,方向=side,概率分组=bucket,样本数=int(ok.sum()),
                                            平均预测概率=float(prob.mean()),实际盈利率=float((y>0).mean()),
                                            预测平均盈利幅度=float(gain.mean()),实际盈利幅度=float(y[y>0].mean()) if (y>0).any() else None,
                                            预测平均亏损幅度=float(loss.mean()),实际亏损幅度=float(-y[y<0].mean()) if (y<0).any() else None,
                                            平均预测保本概率=float((loss/(gain+loss)).mean()),平均实际净跳=float(y.mean())))
        # 模型常用的因子在训练尾部裁剪外是否恰好承载更多盈利事件。
        pre=bundle["preprocess"];names=pre["features"]
        x=current[names].to_numpy(float);clipped=(x<pre["lower"])|(x>pre["upper"])
        wins=(lab[["net_long","net_short"]].to_numpy()>0).any(axis=1)&filled
        for j,name in enumerate(names):
            saturation.append(dict(阶段=suffix,因子=name,全体越界率=float(clipped[filled,j].mean()),
                                   盈利时点越界率=float(clipped[wins,j].mean()),
                                   盈利且越界点=int(clipped[wins,j].sum())))
        for side in SIDES:
            y=lab[f"net_{side}"].to_numpy();event=adjusted[f"event_{side}"].to_numpy()
            order=np.flatnonzero(filled)[np.argsort(-event[filled],kind="stable")]
            for n in (10,50,200):
                ix=order[:n];positive=y[ix]>0
                tails.append(dict(阶段=suffix,方向=side,高分点数=len(ix),盈利数=int(positive.sum()),平均净跳=float(y[ix].mean()),
                                  平均盈利概率=float(adjusted[f"p_{side}"].iloc[ix].mean()),
                                  最大盈利概率=float(adjusted[f"p_{side}"].iloc[ix].max())))
    csv(OUT/"概率校准与幅度失配.csv",pd.DataFrame(calibration));csv(OUT/"罕见机会与裁剪.csv",pd.DataFrame(saturation));csv(OUT/"尾部盈利分布.csv",pd.DataFrame(tails))
    constants=[r["字段"] for r in schema if r["唯一值"]<=1]
    result=dict(raw_rows=len(raw),raw_columns=len(raw.columns)-1,valid_book_rows=len(active),feature_rows=len(d),
                constant_columns=constants,profitable_side_points=int(clusters.时点数.sum()),opportunity_clusters=len(clusters),
                independent_unseen=False)
    dump(OUT/"结构诊断摘要.json",result)
    print(daily.to_string(index=False),flush=True)
    print(density.to_string(index=False),flush=True)
    print("常量字段",constants,flush=True)
    print(pd.DataFrame(calibration).query("阶段=='final' and 口径=='校准'").to_string(index=False),flush=True)


if __name__=="__main__":main()
