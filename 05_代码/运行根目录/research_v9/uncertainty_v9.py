"""选型期块重采样诊断：保留时间相关结构，不参与模型或策略训练。"""

import numpy as np
import pandas as pd
from env_v9 import *
from policy_v9 import calibrated


def run():
    """在相同时间锚点上比较方向赢家与固定基线，区间不作选型后显著性保证。"""
    d=pd.read_parquet(OUT/"dataset.parquet")
    frozen=read(OUT/"frozen_selection.json")
    rows=[]
    for h in HS:
        name=frozen[str(h)]["direction"]
        matrices=[]
        for day in DATES[2:4]:
            keep=spaced_sample(d[(d.trade_date==day)&eligible(d,h)],seconds=h+3)
            y=keep[[f"target_{h}_{s}" for s in SIDES]].to_numpy()
            move=(y[:,0]-y[:,1])/2
            truth=np.where(move>.5,2,np.where(move<-.5,0,1))
            guesses=[]
            for model in ("lgb_base",name):
                scores=pd.read_parquet(OUT/"predictions"/f"{model}_{day}.parquet").set_index("ts_ns").loc[keep.ts_ns].reset_index()
                calibration=read(OUT/"calibration"/f"{model}_{h}.json")["before17" if day==DATES[2] else "before18"]
                p,_,_,_=calibrated(scores,h,calibration)
                guesses.append(p.argmax(1))
            groups=keep.session_id.astype(str)+"_"+(keep.ts_ns//int(300e9)).astype(str)
            for key in groups.unique():
                ix=groups.to_numpy()==key
                matrix=np.zeros((2,3,3),dtype=np.int64)
                for j,guess in enumerate(guesses):
                    np.add.at(matrix[j],(truth[ix],guess[ix]),1)
                matrices.append(matrix)
        blocks=np.stack(matrices)
        def score(m):
            """混淆矩阵计算各类召回平均，不随机切分训练数据。"""
            recall=np.diagonal(m,axis1=-2,axis2=-1)/np.maximum(m.sum(-1),1)
            return np.mean(recall,axis=-1)
        rng=np.random.default_rng(2026)
        samples=[]
        for _ in range(500):
            sample=blocks[rng.integers(0,len(blocks),len(blocks))].sum(0)
            a,b=score(sample)
            samples.append(float(b-a))
        actual=score(blocks.sum(0))
        rows.append({"期限秒":h,"候选模型":name,"基线模型":"lgb_base","时间块数量":len(blocks),
                     "平衡准确率差百分点":100*float(actual[1]-actual[0]),
                     "描述性区间下界百分点":100*float(np.quantile(samples,.025)),
                     "描述性区间上界百分点":100*float(np.quantile(samples,.975)),
                     "注意":"17/18日已用于选型；区间不校正多重选择偏差，也不是未见数据显著性"})
    pd.DataFrame(rows).to_csv(OUT/"选型期时间块不确定性.csv",index=False,encoding="utf-8-sig")
    print(pd.DataFrame(rows).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
