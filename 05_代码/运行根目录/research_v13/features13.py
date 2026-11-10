"""将图像形态转换为历史可知因子，不使用全天收盘、日高低或未来片段。"""

from common13 import *
from sc_data_research import read_raw, prepare_stream


def block_factors(g):
    """只在一个连续有效片段内计算，长窗口不足时显式输出历史占比。"""
    ts = g.ts_ns.to_numpy(np.int64)
    clock = pd.to_datetime(ts)
    mid = g.mid.to_numpy(float)
    ret = np.r_[0., np.diff(mid)/TICK]
    dv = np.r_[0., np.diff(g.trade_volume)]
    db = np.r_[0., np.diff(g.trade_balance)]
    doi = np.r_[0., np.diff(g.open_interest)]
    assert (dv >= 0).all() and (db >= 0).all()
    cost = g.spread_ticks.to_numpy()+2*EX.slip_ticks+sum(FEES.round_trip(g.trade_date.iloc[0], g.trade_date.iloc[0]))/TICK_VALUE
    raw = pd.DataFrame(dict(ret=ret, absret=abs(ret), volume=dv, balance=db, oi=doi), index=clock)
    age = (ts-ts[0])/1e9
    values, info = {}, {}

    def add(name, value, meaning):
        """记录因子中文含义，名称与原始手数、对数手数明确区分。"""
        values["v13_"+name] = np.asarray(value, float)
        info["v13_"+name] = meaning

    sums = {}
    for sec in (5, 60, 180):
        sums[sec] = raw.rolling(f"{sec}s", min_periods=1).sum()
    for sec in (60, 180):
        r = sums[sec]
        movement = r.ret.to_numpy()
        volume = r.volume.to_numpy()
        oi = r.oi.to_numpy()/np.maximum(volume, 1.)
        vwap = np.divide(r.balance.to_numpy(), volume*1000, out=mid.copy(), where=volume>0)
        # 突破参照严格排除当前价格，否则突破幅度会被当前高低点吞掉。
        p = pd.Series(mid, index=clock).rolling(f"{sec}s", closed="left", min_periods=1)
        high = p.max().fillna(pd.Series(mid, index=clock)).to_numpy()
        low = p.min().fillna(pd.Series(mid, index=clock)).to_numpy()
        add(f"trend_cost_{sec}", movement/cost, f"过去{sec}秒净价格变动跳数/当前往返成本代理")
        add(f"efficiency_{sec}", movement/np.maximum(r.absret.to_numpy(), .5), f"过去{sec}秒净变动/绝对价格路径长度")
        add(f"oi_share_{sec}", oi, f"过去{sec}秒持仓净变化/真实成交手数；增仓不等于新空或新多")
        add(f"build_trend_{sec}", movement/cost*np.maximum(oi, 0), f"{sec}秒趋势×正持仓变化比例，检验增仓行情延续")
        add(f"unwind_trend_{sec}", movement/cost*np.maximum(-oi, 0), f"{sec}秒趋势×负持仓变化绝对比例，检验减仓行情延续或衰竭")
        add(f"vwap_distance_{sec}", (mid-vwap)/TICK/cost, f"当前价格距已观察{sec}秒成交均价/当前往返成本代理")
        add(f"above_prior_high_{sec}", (mid-high)/TICK/cost, f"当前价格距不含当前的过去{sec}秒最高价/成本，正值为向上突破")
        add(f"below_prior_low_{sec}", (low-mid)/TICK/cost, f"不含当前的过去{sec}秒最低价减当前价格/成本，正值为向下突破")
        add(f"history_share_{sec}", np.minimum(age/sec, 1), f"当前连续片段已观察历史/{sec}秒，上限1")
    r5, r60 = sums[5], sums[60]
    recent = r5.volume.to_numpy()/np.maximum(np.minimum(age, 5), .5)
    previous = (r60.volume.to_numpy()-r5.volume.to_numpy())/np.maximum(np.minimum(age, 60)-5, .5)
    burst = (recent+1)/(previous+1)
    add("burst_5_previous55", np.log(burst), "最近5秒真实成交速率相对更早55秒速率之比取对数；分母不含最近5秒")
    oi5 = r5.oi.to_numpy()/np.maximum(r5.volume.to_numpy(), 1)
    add("oi_rotation_5_60", oi5-values["v13_oi_share_60"], "最近5秒增减仓比例减60秒增减仓比例，识别状态切换")
    add("short_move_cost_5", r5.ret.to_numpy()/cost, "过去5秒净价格变化/当前往返成本代理")
    add("step_cost", ret/cost, "本次快照中间价变动/当前往返成本代理，非未来价格")
    changed = np.r_[True, (np.diff(g.bid_price1)!=0)|(np.diff(g.ask_price1)!=0)]
    last_change = np.maximum.accumulate(np.where(changed, ts, ts[0]))
    prior_change = np.r_[ts[0], last_change[:-1]]
    add("quiet_release", np.sign(ret)*np.log1p((ts-prior_change)/1e9)*changed, "价格更新方向×更新前停留秒数log1p")
    lengths = g.session_name.map({"夜盘":19800, "早盘一":4500, "早盘二":3600, "午盘":5400}).to_numpy()
    elapsed = np.maximum((ts-g.close_ns.to_numpy(np.int64))/1e9+lengths, 0)
    opening = elapsed <= 300
    add("opening_impulse", opening*r5.ret.to_numpy()/cost, "已知时段开盘后5分钟内的5秒位移/成本")
    add("opening_oi_rotation", opening*oi5, "已知时段开盘后5分钟内的5秒增减仓比例")
    add("burst_pressure", np.log(burst)*(g.bid_volume1.to_numpy()-g.ask_volume1.to_numpy())/(g.bid_volume1.to_numpy()+g.ask_volume1.to_numpy()), "放量突变与当前一档买卖压力交互")
    result = pd.DataFrame(values, index=g.index)
    # 事件门只看当前报价更新、历史放量/位移或已知开盘时段，不看标签。
    result["v13_event"] = changed & ((burst>=2)|(abs(r5.ret.to_numpy())>=2)|opening) & (age>=30)
    result["v13_opening"] = opening
    result["ts_ns"] = ts
    assert np.isfinite(result[list(info)].to_numpy()).all()
    return result, info


def build(stream):
    """跨异常、断流、成交计数器回退和交易时段均重新起算。"""
    active = stream[stream.session_name != "非连续竞价"]
    parts, info = [], {}
    for _, g in active.groupby("session_id", sort=False):
        reset = ~g.feature_valid | ~g.feature_valid.shift(fill_value=False)
        reset |= (g.ts_ns.diff()>5*10**9)|(g.trade_volume.diff()<0)|(g.trade_balance.diff()<0)
        for _, block in g[g.feature_valid].groupby(reset.cumsum()[g.feature_valid], sort=False):
            extra, info = block_factors(block)
            parts.append(extra)
    return pd.concat(parts).sort_values("ts_ns").reset_index(drop=True), info


def prepare():
    """先生成因子及前缀验证，输出独立数据集，不改旧412因子数值。"""
    OUT.mkdir(exist_ok=True)
    stream = prepare_stream(read_raw())
    extra, info = build(stream)
    # 每个交易日截断后重算，所有更早因子必须与完整数据的前缀相同。
    checks = []
    for day, g in stream.groupby("trade_date", sort=False):
        end = int(g.ts_ns.iloc[len(g)//2])
        prefix, _ = build(g[g.ts_ns<=end])
        expected = extra[extra.ts_ns.isin(prefix.ts_ns)].reset_index(drop=True)
        pd.testing.assert_frame_equal(prefix, expected, rtol=0, atol=0)
        checks.append(dict(day=day, last_ns=end, rows=len(prefix)))
        print(f"新增因子因果前缀通过 {day}", flush=True)
    base = pd.read_parquet(ROOT/PLAN11["dataset"])
    aligned = extra.set_index("ts_ns").loc[base.ts_ns].reset_index(drop=True)
    result = base.join(aligned)
    np.testing.assert_array_equal(result.ts_ns, base.ts_ns)
    np.testing.assert_array_equal(result[PLAN11["features"]].to_numpy(), base[PLAN11["features"]].to_numpy())
    assert np.isfinite(result[list(info)].to_numpy()).all()
    result.to_parquet(OUT/"data.parquet", index=False)
    csv(OUT/"图像启发因子字典.csv", pd.DataFrame([dict(因子=k,含义=v) for k,v in info.items()]))
    event = result.groupby("trade_date").agg(决策数=("ts_ns","size"),事件数=("v13_event","sum"))
    event["事件占比"] = event.事件数/event.决策数
    csv(OUT/"逐日事件覆盖.csv", event.reset_index())
    dump(OUT/"prepared.json", dict(rows=len(result),new_features=list(info),base_features=412,prefix_checks=checks,
                                    event_rows=int(result.v13_event.sum()),independent_unseen=False,
                                    source_hash=digest(ROOT/PLAN11["dataset"]),dataset_hash=digest(OUT/"data.parquet"),
                                    source_code_hash=digest(Path(__file__))))
    print(event.to_string(), flush=True)


if __name__ == "__main__":
    prepare()
