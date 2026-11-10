"""独立重算新增因子、模型边界与实际成交；旧产物只验证哈希不改写。"""

from common13 import *
from model13 import infer, calibrate, adjust
from rules13 import directions, scores as rule_scores
from features13 import build
from preprocess import fitted_scale
from sc_data_research import read_raw, prepare_stream
from audit12 import average_precision, replay_strategy, compare_trades, check_labels
from scipy.special import expit, logit
from dataclasses import replace
import gc


def check_feature_math(stream, data, names):
    """不调用生产滚动函数，在原始片段中用布尔时间筛选独立重算代表点。"""
    active = stream[stream.session_name != "非连续竞价"]
    stored = data.set_index("ts_ns")
    checks = 0
    for _, session in active.groupby("session_id",sort=False):
        reset = ~session.feature_valid | ~session.feature_valid.shift(fill_value=False)
        reset |= (session.ts_ns.diff()>5*10**9)|(session.trade_volume.diff()<0)|(session.trade_balance.diff()<0)
        for _, block in session[session.feature_valid].groupby(reset.cumsum()[session.feature_valid],sort=False):
            available = np.flatnonzero(block.ts_ns.isin(stored.index).to_numpy())
            if not len(available):
                continue
            ts = block.ts_ns.to_numpy(np.int64)
            mid = block.mid.to_numpy()
            move = np.r_[0., np.diff(mid)/TICK]
            dv = np.r_[0.,np.diff(block.trade_volume)]
            db = np.r_[0.,np.diff(block.trade_balance)]
            oi = np.r_[0.,np.diff(block.open_interest)]
            changed = np.r_[True,(np.diff(block.bid_price1)!=0)|(np.diff(block.ask_price1)!=0)]
            for i in sorted(set([available[0],available[len(available)//2],available[-1]])):
                t = ts[i]
                r = stored.loc[int(t)]
                cost = block.spread_ticks.iloc[i]+2*EX.slip_ticks+sum(FEES.round_trip(block.trade_date.iloc[i],block.trade_date.iloc[i]))/TICK_VALUE
                expected = {}
                for seconds in (60,180):
                    indices = (ts>t-seconds*10**9)&(ts<=t)
                    prior = (ts>=t-seconds*10**9)&(ts<t)
                    volume, net = dv[indices].sum(),move[indices].sum()
                    share = oi[indices].sum()/max(volume,1.)
                    vwap = db[indices].sum()/(volume*1000) if volume else mid[i]
                    high = mid[prior].max() if prior.any() else mid[i]
                    low = mid[prior].min() if prior.any() else mid[i]
                    for prefix,value in (("trend_cost",net/cost),("efficiency",net/max(abs(move[indices]).sum(),.5)),
                                          ("oi_share",share),("build_trend",net/cost*max(share,0)),
                                          ("unwind_trend",net/cost*max(-share,0)),("vwap_distance",(mid[i]-vwap)/TICK/cost),
                                          ("above_prior_high",(mid[i]-high)/TICK/cost),("below_prior_low",(low-mid[i])/TICK/cost),
                                          ("history_share",min((t-ts[0])/1e9/seconds,1))):
                        expected[f"v13_{prefix}_{seconds}"] = value
                m5 = (ts>t-5*10**9)&(ts<=t)
                m60 = (ts>t-60*10**9)&(ts<=t)
                age = (t-ts[0])/1e9
                v5,v60 = dv[m5].sum(),dv[m60].sum()
                ratio = (v5/max(min(age,5),.5)+1)/((v60-v5)/max(min(age,60)-5,.5)+1)
                oi5 = oi[m5].sum()/max(v5,1.)
                previous_changes = np.flatnonzero(changed[:i])
                prior_change = ts[previous_changes[-1]] if len(previous_changes) else ts[0]
                length = {"夜盘":19800,"早盘一":4500,"早盘二":3600,"午盘":5400}[block.session_name.iloc[i]]
                opening = max((int(t)-int(block.close_ns.iloc[i]))/1e9+length,0)<=300
                expected.update(v13_burst_5_previous55=np.log(ratio),v13_oi_rotation_5_60=oi5-expected["v13_oi_share_60"],
                                v13_short_move_cost_5=move[m5].sum()/cost,v13_step_cost=move[i]/cost,
                                v13_quiet_release=np.sign(move[i])*np.log1p((t-prior_change)/1e9)*changed[i],
                                v13_opening_impulse=opening*move[m5].sum()/cost,v13_opening_oi_rotation=opening*oi5,
                                v13_burst_pressure=np.log(ratio)*(block.bid_volume1.iloc[i]-block.ask_volume1.iloc[i])/(block.bid_volume1.iloc[i]+block.ask_volume1.iloc[i]))
                for name in names:
                    np.testing.assert_allclose(r[name],expected[name],rtol=1e-8,atol=2e-8,err_msg=f"{t} {name}")
                    checks += 1
                expected_event = changed[i] and (ratio>=2 or abs(move[m5].sum())>=2 or opening) and age>=30
                assert bool(r.v13_event) == expected_event
                assert bool(r.v13_opening) == opening
    return checks


def strategy_source(name, suffix, data, rule_map):
    """按冻结名称取输入；规则重算当前因果条件而不是读取事后盈亏。"""
    if name in rule_map:
        valid = next(f[1] for f in FOLDS if f[2]==suffix)
        keep = data.trade_date.isin(valid).to_numpy()
        return rule_scores(data[keep],rule_map[name][keep])
    return reference(suffix) if name=="v11_cat" else pd.read_parquet(OUT/"adjusted"/f"{name}_{suffix}.parquet")


def run():
    """等待训练完整结束后串行核验，避免抢占训练内存。"""
    assert read(OUT/"complete.json")["completed"]
    plan = read(OUT/"plan.json")
    for name,h in {**plan["inputs"],**plan["code"]}.items():
        assert digest(ROOT/name)==h,name
    data,labels = load_data(),load_labels()
    np.testing.assert_array_equal(data.ts_ns,labels.ts_ns)
    base = pd.read_parquet(ROOT/PLAN11["dataset"])
    pd.testing.assert_frame_equal(data[base.columns],base)
    del base
    stream = prepare_stream(read_raw())
    extra,names = build(stream)
    rebuilt = extra.set_index("ts_ns").loc[data.ts_ns].reset_index(drop=True)
    pd.testing.assert_frame_equal(rebuilt,data[rebuilt.columns].reset_index(drop=True))
    factor_checks = check_feature_math(stream,data,list(names))
    del extra,rebuilt,stream
    gc.collect()
    print(f"新增因子全量复现，独立数学核验 {factor_checks} 项",flush=True)
    books = joblib.load(ROOT/OLD["books_path"])
    label_checks = check_labels(data,labels,books)
    models_checked,calibration_checked,boundaries = 0,0,[]
    last_exits = labels[["exit_long","exit_short"]].max(axis=1).fillna(0).to_numpy(np.int64)
    for config in plan["configs"]:
        history = []
        for days,valid,suffix in FOLDS:
            stem = f"{config['id']}_{suffix}"
            b = joblib.load(OUT/"models"/f"{stem}.joblib")
            c = read(OUT/"checkpoints"/f"{stem}.json")
            assert c["plan_hash"]==digest(OUT/"plan.json")
            for name,h in c["files"].items():
                assert digest(OUT/name)==h,name
            future = data[data.trade_date.isin(valid)]
            first = int(future.ts_ns.min())
            ok = data.trade_date.isin(days).to_numpy() & eligible(data).to_numpy()
            ok &= np.isfinite(labels[["net_long","net_short"]]).all(axis=1).to_numpy()
            ok &= (data.ts_ns.to_numpy()+10*10**9<first)&(last_exits<first)
            if config["event"]:
                ok &= data.v13_event.to_numpy(bool)
            train = data[ok]
            assert b["dates"]==days and b["training_rows"]==len(train)
            assert b["last_decision_ns"]==int(train.ts_ns.max()) and b["last_exit_ns"]==int(last_exits[ok].max())
            assert max(b["last_decision_ns"]+10*10**9,b["last_exit_ns"])<first==b["next_ns"]
            features = plan["base_features"]+(plan["new_features"] if config["added"] else [])
            assert b["preprocess"]["features"]==[n for n in features if train[n].std()>1e-9]
            pre = fitted_scale(train,b["preprocess"]["features"])
            for key in ("lower","upper","mean","std"):
                np.testing.assert_allclose(pre[key],b["preprocess"][key],rtol=0,atol=1e-10)
            raw = pd.read_parquet(OUT/"predictions"/f"{stem}.parquet")
            pd.testing.assert_frame_equal(infer(b,future,reference(suffix,raw=True)),raw,rtol=1e-10,atol=1e-10)
            cal = joblib.load(OUT/"calibration"/f"{stem}.joblib")
            if history:
                rebuilt_cal = calibrate(pd.concat(history,ignore_index=True),labels)
                assert rebuilt_cal["last_ns"]==cal["last_ns"] and rebuilt_cal["last_exit_ns"]==cal["last_exit_ns"]
                assert max(cal["last_ns"],cal["last_exit_ns"])<first
                for name,m in rebuilt_cal["models"].items():
                    if m is None:
                        assert cal["models"][name] is None
                    else:
                        np.testing.assert_allclose(m.coef_,cal["models"][name].coef_,atol=1e-10)
                        np.testing.assert_allclose(m.intercept_,cal["models"][name].intercept_,atol=1e-10)
            else:
                assert cal is None
            actual = pd.read_parquet(OUT/"adjusted"/f"{stem}.parquet")
            baseline = reference(suffix)
            pd.testing.assert_frame_equal(adjust(raw,cal,baseline),actual,rtol=1e-10,atol=1e-10)
            on = raw.expert_active.to_numpy(bool)
            pd.testing.assert_frame_equal(actual.loc[~on,baseline.columns].reset_index(drop=True),baseline.loc[~on].reset_index(drop=True))
            # 独立用系数计算校准概率，并复核事件概率及收益合成恒等式。
            expert = raw[on].copy()
            if cal:
                for name,m in cal["models"].items():
                    if m is not None:
                        expert[name] = expit(logit(np.clip(expert[name],1e-6,1-1e-6))*m.coef_[0,0]+m.intercept_[0])
            for side in SIDES:
                net = expert.p_fill*(expert[f"p_{side}"]*expert[f"gain_{side}"]-(1-expert[f"p_{side}"])*expert[f"loss_{side}"])
                np.testing.assert_allclose(actual.loc[on,f"pred_{side}"],net,rtol=1e-10,atol=1e-10)
                np.testing.assert_allclose(actual.loc[on,f"event_{side}"],expert.p_fill*expert[f"p_{side}"],rtol=1e-10,atol=1e-10)
            boundaries.append(dict(model=stem,rows=len(train),last_decision_ns=b["last_decision_ns"],last_exit_ns=b["last_exit_ns"],first_prediction_ns=first))
            if suffix!="final":
                history.append(raw)
            models_checked += 1
            calibration_checked += 1
            print(f"模型时间边界、路由及校准 {models_checked}/16 {stem}",flush=True)
            del b,train,future
            gc.collect()
    csv(OUT/"训练边界核验.csv",pd.DataFrame(boundaries))
    metrics = pd.read_csv(OUT/"预测指标.csv")
    rules = directions(data)
    metric_checks = 0
    for row in metrics.itertuples(index=False):
        suffix = "final" if row.phase in DATES[4:] else row.phase
        s = strategy_source(row.model,suffix,data,rules)
        if row.phase in DATES[4:]:
            s = s[s.trade_date==row.phase]
        state = data.set_index("ts_ns").loc[s.ts_ns,"v13_event"].to_numpy(bool)
        if row.scope!="全部":
            s = s[state if row.scope=="事件" else ~state]
        lab = labels.set_index("ts_ns").loc[s.ts_ns]
        ok = eligible(s).to_numpy() & np.isfinite(lab[["net_long","net_short"]]).all(axis=1).to_numpy()
        y = lab[["net_long","net_short"]].to_numpy()[ok]
        net = s[["pred_long","pred_short"]].to_numpy()[ok]
        event = s[["event_long","event_short"]].to_numpy()[ok]
        for expected,actual in ((row.event_ap,average_precision(y>0,event)),(row.net_ap,average_precision(y>0,net)),
                               (row.payoff_ap,average_precision(y>0,net,abs(y))),
                               (row.payoff_base,np.maximum(y,0).sum()/abs(y).sum()),(row.max_net,net.max()),
                               (row.rmse,np.sqrt(np.mean((y-net)**2)))):
            np.testing.assert_allclose(expected,actual,rtol=1e-8,atol=1e-12)
        assert row.positive_predictions==int((net.max(axis=1)>0).sum())
        metric_checks += 1
    selection = read(OUT/"frozen_selection.json")
    ranked = []
    for name in [c["id"] for c in plan["configs"]]+["v11_cat"]:
        z = metrics[(metrics.model==name)&metrics.phase.isin(DATES[2:4])&(metrics.scope=="全部")]
        values = z.payoff_ap/z.payoff_base
        ranked.append(dict(model=name,score=float(values.mean()-.25*values.std(ddof=1))))
    assert max(ranked,key=lambda r:r["score"])["model"]==selection["prediction_candidate"]
    trade_checks,strategies_checked = 0,0
    final_results = pd.read_csv(OUT/"策略回测.csv")
    for choice in selection["choices"]:
        for _,_,suffix in FOLDS:
            s = strategy_source(choice["name"],suffix,data,rules)
            actual,a = replay_strategy(s,books,choice["threshold"])
            saved = pd.read_csv(OUT/"trades"/f"{choice['name']}_{suffix}.csv")
            compare_trades(actual,saved)
            assert a==read(OUT/"trades"/f"{choice['name']}_{suffix}.json")
            summary = final_results[(final_results.strategy==choice["name"])&(final_results.phase==suffix)].iloc[0]
            assert summary.trades==len(actual)
            np.testing.assert_allclose(summary.net_cny,actual.net_cny.sum() if len(actual) else 0.,atol=1e-7)
            if len(actual):
                np.testing.assert_allclose(saved.fee_cny,280.,atol=0)
                np.testing.assert_allclose(saved.gross_cny-saved.fee_cny,saved.net_cny,atol=1e-7)
                np.testing.assert_allclose(saved.direction*(saved.exit_price-saved.entry_price)*1000,saved.gross_cny,atol=1e-7)
                np.testing.assert_allclose(actual.entry_price/TICK,np.rint(actual.entry_price/TICK),atol=1e-8)
                np.testing.assert_allclose(actual.exit_price/TICK,np.rint(actual.exit_price/TICK),atol=1e-8)
            trade_checks += len(actual)
            strategies_checked += 1
        # 所有17日阈值都独立重放，再核验18日资格，不能只检查最终赢家。
        for item in choice["grid17"]:
            trades,detail = replay_strategy(strategy_source(choice["name"],DATES[2],data,rules),books,item["threshold"])
            assert len(trades)==item["trades"]
            np.testing.assert_allclose(trades.net_cny.sum() if len(trades) else 0.,item["net_cny"],atol=1e-7)
        one,two = choice["chosen17"],choice["check18"]
        expected = one["trades"]>=5 and two["trades"]>=5 and one["net_cny"]>0 and two["net_cny"]>0 and two["unresolved_positions"]==0
        assert choice["approved"]==expected
    print(f"实际候选交易独立核验 {trade_checks} 笔，策略折 {strategies_checked} 组",flush=True)
    stress = []
    for choice in selection["choices"]:
        s = strategy_source(choice["name"],"final",data,rules)
        for title,ex,extra in (("基准",EX,0.),("延迟500ms",replace(EX,latency=.5),0.),
                               ("每边2跳",replace(EX,slip_ticks=2),0.),("往返额外40元",EX,40.)):
            trades,a = replay_strategy(s,books,choice["threshold"],ex,extra)
            stress.append(dict(strategy=choice["name"],kind=choice["kind"],scenario=title,trades=len(trades),
                               net_cny=float(trades.net_cny.sum()) if len(trades) else 0.,
                               win_rate=float((trades.net_cny>0).mean()) if len(trades) else None,unresolved=a["unresolved_positions"],approved=choice["approved"]))
    csv(OUT/"成本延迟压力回测.csv",pd.DataFrame(stress))
    old_counts = {}
    for version in (11,12):
        manifest = read(ROOT/f"output_v{version}/本轮最终清单.json")
        for name,h in manifest.items():
            assert digest(ROOT/name)==h,name
        old_counts[f"v{version}"] = len(manifest)
    for version in (9,10):
        path = ROOT/f"output_v{version}"
        manifest = read(path/"output_manifest.json")
        for name,h in manifest.items():
            assert digest(path/name)==h,name
        old_counts[f"v{version}"] = len(manifest)
    for section in ("inputs","code","upstream_code"):
        for name,h in OLD[section].items():
            assert digest(ROOT/name)==h,name
    result = dict(status="通过",features_reproduced_rows=len(data),feature_math_checks=factor_checks,
                  label_side_checks=label_checks,models_reproduced=models_checked,calibrations_reproduced=calibration_checked,
                  metrics_independently_checked=metric_checks,strategy_folds_checked=strategies_checked,actual_candidate_trades_checked=trade_checks,
                  old_manifests=old_counts,independent_unseen=False,tree_training_performed=False,
                  raw_inputs={str(p.relative_to(ROOT)):digest(p) for p in sorted((ROOT/"sc(1)").glob("*.parquet"))})
    dump(OUT/"audit.json",result)
    print(result,flush=True)


if __name__=="__main__":
    run()
