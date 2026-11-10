"""最终审计：独立重建预处理、时序因果索引、神经预测和组合权重。"""

from common11 import *
from neural11 import infer,indexes
from model11 import compose,apply_calibration
from coverage11 import history_factors
from execution11 import simulate


def run():
    """旧标签执行已分阶段审核；本文件补充训练预处理和深度组合核验。"""
    scalers=0
    for stage in (1,2,3,4,30):
        path=OUT/f"stage{stage}";plan=read(path/"plan.json");d=pd.read_parquet(ROOT/plan["dataset"])
        assert read(path/"audit.json")["status"]=="通过"
        for c in plan["configs"]:
            labels=pd.read_parquet(path/f"labels_{c['policy']}.parquet")
            ends=labels[["exit_long","exit_short"]].max(axis=1).fillna(0).to_numpy(np.int64)
            for days,valid,suffix in FOLDS:
                bundle=joblib.load(path/"models"/f"{c['id']}_{suffix}.joblib")
                first=int(d.loc[d.trade_date.isin(valid),"ts_ns"].min())
                ok=d.trade_date.isin(days).to_numpy()&eligible(d).to_numpy()&np.isfinite(labels[["net_long","net_short"]]).all(axis=1).to_numpy()
                ok&=(d.ts_ns.to_numpy()+int(10e9)<first)&(ends<first)
                assert int(ok.sum())==bundle["training_rows"]
                fitted=fitted_scale(d[ok],bundle["preprocess"]["features"])
                for key in ("lower","upper","mean","std"):
                    np.testing.assert_allclose(fitted[key],bundle["preprocess"][key],atol=1e-10,rtol=0)
                scalers+=1
    path=OUT/"stage5";plan=read(path/"plan.json");source=OUT/f"stage{plan['source_stage']}"
    d=pd.read_parquet(ROOT/plan["dataset"]);labels=pd.read_parquet(path/f"labels_{plan['policy_ids'][0]}.parquet")
    neural_count=0;sequence_checks=0;combined=0
    for c in plan["configs"]:
        if c["kind"]=="ensemble":continue
        ix,age=indexes(d,c["steps"])
        valid=ix>=0;times=d.ts_ns.to_numpy(np.int64);contexts=d.context_id.to_numpy()
        assert (times[np.maximum(ix,0)][valid]<=np.broadcast_to(times[:,None],ix.shape)[valid]).all()
        assert (contexts[np.maximum(ix,0)][valid]==np.broadcast_to(contexts[:,None],ix.shape)[valid]).all()
        for _,g in d.groupby("trade_date",sort=False):
            end=g.index[len(g)//2]
            pi,pa=indexes(d.iloc[:end+1],c["steps"])
            np.testing.assert_array_equal(pi,ix[:end+1]);np.testing.assert_array_equal(pa,age[:end+1]);sequence_checks+=1
        for days,valid_days,suffix in FOLDS:
            stem=f"{c['id']}_{suffix}";b=joblib.load(path/"models"/f"{stem}.joblib")
            assert b["dates"]==days and max(b["last_decision_ns"]+int(10e9),b["last_exit_ns"])<b["next_ns"]
            assert max(b["inner_last_ns"]+int(10e9),b["inner_last_exit_ns"])<b["inner_validation_ns"]
            rows=np.flatnonzero(d.trade_date.isin(valid_days).to_numpy())
            tree=pd.read_parquet(source/"predictions"/f"{plan['source_model']}_{suffix}.parquet")
            rebuilt=infer(b,d,rows,tree)
            stored=pd.read_parquet(path/"predictions"/f"{stem}.parquet")
            pd.testing.assert_frame_equal(rebuilt,stored,atol=1e-8,rtol=1e-8)
            cal=joblib.load(path/"calibration"/f"{stem}.joblib")
            pd.testing.assert_frame_equal(apply_calibration(rebuilt,cal),pd.read_parquet(path/"adjusted"/f"{stem}.parquet"),atol=1e-8,rtol=1e-8)
            neural_count+=1
            print(f"深度独立复现 {stem}",flush=True)
    for c in plan["configs"]:
        if c["kind"]!="ensemble":continue
        for _,_,suffix in FOLDS:
            tree=pd.read_parquet(source/"predictions"/f"{plan['source_model']}_{suffix}.parquet")
            neural=pd.read_parquet(path/"predictions"/f"{c['members'][1]}_{suffix}.parquet")
            s=tree.copy()
            for name in SIDES:s[f"p_{name}"]=(tree[f"p_{name}"]+neural[f"p_{name}"])/2
            s=compose(s);stem=f"{c['id']}_{suffix}"
            pd.testing.assert_frame_equal(s,pd.read_parquet(path/"predictions"/f"{stem}.parquet"),atol=1e-10,rtol=1e-10)
            cal=joblib.load(path/"calibration"/f"{stem}.joblib")
            pd.testing.assert_frame_equal(apply_calibration(s,cal),pd.read_parquet(path/"adjusted"/f"{stem}.parquet"),atol=1e-10,rtol=1e-10)
            combined+=1
    counts={}
    for version in (9,10):
        old=ROOT/f"output_v{version}";manifest=read(old/"output_manifest.json")
        for name,h in manifest.items():assert digest(old/name)==h
        counts[f"v{version}"]=len(manifest)
    for section in ("inputs","code","upstream_code"):
        for name,h in OLD[section].items():assert digest(ROOT/name)==h
    result=dict(status="通过",training_scalers_rebuilt=scalers,neural_predictions_reproduced=neural_count,
                ensemble_predictions_reproduced=combined,sequence_prefix_days=sequence_checks,old_manifests=counts,
                model_training_performed=False,independent_unseen=False)
    dump(path/"audit.json",result);dump(OUT/"最终审计.json",result)
    print(result,flush=True)


if __name__=="__main__":run()
