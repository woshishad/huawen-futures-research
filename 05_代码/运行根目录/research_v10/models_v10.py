"""A/B均值与分位数模型，同一因子、同一目标、同一时间前推评价。"""

from common_v10 import *


def fit(config, data, days, plan, suffix):
    """树模型固定轮数；神经网络另做内部顺序早停，均不查看评价日。"""
    rows = training_rows(data, days)
    d = data.iloc[rows]
    bundle = dict(config=config, training_dates=days, training_rows=len(rows),
                  training_last_ns=int(d.ts_ns.max()), suffix=suffix)
    if config["kind"] in NEURAL:
        from net_v10 import train
        bundle.update(train(config, data, rows, plan, suffix))
        return bundle
    pre = preprocess(config, d, plan, suffix)
    x, y, w = transform(d, pre["current"]), target(d), weights(d)
    means, quantiles = [], []
    for side in range(2):
        if config["kind"] == "lgb":
            from lightgbm import LGBMRegressor
            params = dict(n_estimators=config["rounds"], max_depth=config["depth"], num_leaves=config["leaves"],
                          min_child_samples=config["minimum"], reg_lambda=config["regularization"],
                          learning_rate=.04, n_jobs=plan["cpu_threads"], random_state=2026,
                          deterministic=True, force_col_wise=True, verbosity=-1)
            means.append(LGBMRegressor(objective="regression", **params).fit(x, y[:, side], sample_weight=w))
            quantiles.append([LGBMRegressor(objective="quantile", alpha=q, **params).fit(x, y[:, side], sample_weight=w)
                              for q in QUANTILES])
        else:
            from catboost import CatBoostRegressor
            params = dict(iterations=config["rounds"], depth=config["depth"], learning_rate=.04,
                          l2_leaf_reg=config["regularization"], thread_count=plan["cpu_threads"],
                          random_seed=2026, verbose=False, allow_writing_files=False)
            means.append(CatBoostRegressor(loss_function="RMSE", **params).fit(x, y[:, side], sample_weight=w))
            quantiles.append(CatBoostRegressor(loss_function="MultiQuantile:alpha=0.1,0.5,0.9", **params)
                             .fit(x, y[:, side], sample_weight=w))
    bundle.update(preprocess=pre, means=means, quantiles=quantiles,
                  training_mean=np.average(y, axis=0, weights=w),
                  training_quantiles=np.quantile(y, QUANTILES, axis=0).T)
    return bundle


def predict(bundle, data, rows, device="cpu"):
    """推理只读取白名单特征；保存预测统一CPU数值口径。"""
    if bundle["config"]["kind"] in NEURAL:
        from net_v10 import infer
        mean, quantiles = infer(bundle, data, rows, device)
    else:
        x = transform(data.iloc[rows], bundle["preprocess"]["current"])
        mean = np.column_stack([model.predict(x) for model in bundle["means"]])
        if bundle["config"]["kind"] == "lgb":
            quantiles = np.stack([np.column_stack([model.predict(x) for model in models])
                                  for models in bundle["quantiles"]], axis=1)
        else:
            quantiles = np.stack([model.predict(x) for model in bundle["quantiles"]], axis=1)
    return package(data.iloc[rows], mean, quantiles)
