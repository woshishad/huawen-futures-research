"""小型收益分布网络：当前因子分支与因果历史分支，专注8秒标签。"""

import torch
from torch import nn
from common_v10 import *


class LeftConv(nn.Module):
    """卷积只向左补零，任何位置都不能读后续时刻。"""
    def __init__(self, channels, dilation):
        super().__init__()
        self.padding = 2*dilation
        self.conv = nn.Conv1d(channels, channels, 3, dilation=dilation)

    def forward(self, x):
        return self.conv(nn.functional.pad(x, (self.padding, 0)))


class Network(nn.Module):
    """两侧分别输出均值与有序10/50/90分位数，不强行提高盈利类别权重。"""
    def __init__(self, kind, dimension):
        super().__init__()
        self.kind = kind
        self.current = nn.Sequential(nn.Linear(dimension, 64), nn.LayerNorm(64), nn.GELU(),
                                     nn.Dropout(.15), nn.Linear(64, 32), nn.GELU())
        self.embed = nn.Linear(len(SEQUENCE)+2, 32)
        if kind == "tcn":
            self.temporal = nn.Sequential(*[layer for dilation in (1, 2, 4, 8)
                                            for layer in (LeftConv(32, dilation), nn.GELU())])
        elif kind == "gru":
            self.temporal = nn.GRU(32, 32, batch_first=True)
        self.head = nn.Sequential(nn.Linear(32 if kind == "mlp" else 64, 48), nn.GELU(), nn.Linear(48, 8))

    def forward(self, current, history=None):
        now = self.current(current)
        if self.kind != "mlp":
            past = self.embed(history)
            past = self.temporal(past)[0][:, -1] if self.kind == "gru" else self.temporal(past.transpose(1, 2))[:, :, -1]
            now = torch.cat([now, past], dim=1)
        value = self.head(now).reshape(-1, 2, 4)
        median = value[:, :, 2]
        quantiles = torch.stack([median-nn.functional.softplus(value[:, :, 1]), median,
                                median+nn.functional.softplus(value[:, :, 3])], dim=-1)
        return value[:, :, 0], quantiles


def purge(data, rows):
    """内层80/20顺序早停，实际标签退出及10秒保守边界均先于验证起点。"""
    cut = int(len(rows)*.8)
    train_rows, valid = rows[:cut], rows[cut:]
    exits = data.iloc[train_rows].target_8_exit_ns.fillna(0).to_numpy(np.int64)
    latest = np.maximum(data.ts_ns.iloc[train_rows].to_numpy()+int(10e9), exits)
    train_rows = train_rows[latest < int(data.ts_ns.iloc[valid[0]])]
    assert min(len(train_rows), len(valid)) >= 100
    return train_rows, valid


def train(config, data, rows, plan, suffix):
    """GPU常驻输入减少小批次拷贝；CPU与GPU任务并行，标签无随机切分。"""
    torch.set_num_threads(plan["gpu_cpu_threads"])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = plan["device"]
    yall = target(data)
    window = config["window"]
    indexes, ages = sequence_index(data, window, 1) if window else (None, None)
    inner, valid = purge(data, rows)

    def stage(fit_rows, check_rows, epochs):
        """内层预处理独立拟合，确定轮数后用全部历史重新拟合并重训。"""
        torch.manual_seed(2026)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(2026)
        d = data.iloc[fit_rows]
        pre = preprocess(config, d, plan, suffix)
        w = weights(d)
        center = np.average(yall[fit_rows], axis=0, weights=w)
        scale = np.maximum(np.sqrt(np.average((yall[fit_rows]-center)**2, axis=0, weights=w)), 1.)
        current = torch.as_tensor(transform(data, pre["current"]), device=device)
        frames = torch.as_tensor(transform(data, pre["sequence"]), device=device)
        truth = torch.as_tensor((yall-center)/scale, dtype=torch.float32, device=device)
        weight = torch.as_tensor(w, dtype=torch.float32, device=device)
        lookup = torch.as_tensor(np.maximum(indexes, 0), dtype=torch.long, device=device) if window else None
        missing = torch.as_tensor(indexes < 0, device=device) if window else None
        age = torch.as_tensor(ages/window, device=device) if window else None
        tau = torch.as_tensor(QUANTILES, dtype=torch.float32, device=device)
        model = Network(config["kind"], current.shape[1]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0007, weight_decay=.01)
        best, chosen, stale, log = float("inf"), 1, 0, []

        def loss(batch):
            """均值平方误差加分位数损失，各侧在训练期尺度上归一化。"""
            ix = torch.as_tensor(batch, dtype=torch.long, device=device)
            seq = None
            if window:
                seq = frames[lookup[ix]].masked_fill(missing[ix, :, None], 0.)
                seq = torch.cat([seq, age[ix, :, None], missing[ix, :, None].float()], dim=-1)
            mean, quantiles = model(current[ix], seq)
            residual = truth[ix, :, None]-quantiles
            return ((mean-truth[ix])**2).mean(1) + torch.maximum(tau*residual, (tau-1)*residual).mean((1, 2))

        for epoch in range(1, epochs+1):
            model.train()
            total = 0.
            for start in range(0, len(fit_rows), plan["batch_size"]):
                batch = fit_rows[start:start+plan["batch_size"]]
                optimizer.zero_grad(set_to_none=True)
                value = (loss(batch)*weight[start:start+len(batch)]).mean()
                assert torch.isfinite(value)
                value.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 3.)
                optimizer.step()
                total += float(value.detach())*len(batch)
            validation = None
            if check_rows is not None:
                model.eval()
                with torch.inference_mode():
                    validation = sum(float(loss(check_rows[i:i+2048]).sum()) for i in range(0, len(check_rows), 2048))/len(check_rows)
                if validation < best-1e-4:
                    best, chosen, stale = validation, epoch, 0
                else:
                    stale += 1
            log.append(dict(epoch=epoch, train_loss=total/len(fit_rows), validation_loss=validation))
            print(f"{config['id']} {suffix} {'早停' if check_rows is not None else '重训'} {epoch}/{epochs} 损失={total/len(fit_rows):.4f}", flush=True)
            if check_rows is not None and stale >= 4:
                break
        return dict(state={k: v.detach().cpu() for k, v in model.state_dict().items()}, preprocess=pre,
                    target_mean=center, target_scale=scale, training_mean=center,
                    training_quantiles=np.quantile(yall[fit_rows], QUANTILES, axis=0).T), chosen, log

    _, epochs, early_log = stage(inner, valid, plan["epochs"])
    bundle, _, full_log = stage(rows, None, epochs)
    bundle.update(epochs=epochs, early_log=early_log, full_log=full_log,
                  inner_last_ns=int(data.ts_ns.iloc[inner].max()), inner_valid_ns=int(data.ts_ns.iloc[valid].min()))
    return bundle


def infer(bundle, data, rows, device="cpu"):
    """正式预测在CPU复算；历史只来自当前及更早的同连续片段。"""
    torch.set_num_threads(2)
    config, pre = bundle["config"], bundle["preprocess"]
    x, history = transform(data, pre["current"]), transform(data, pre["sequence"])
    window = config["window"]
    indexes, ages = sequence_index(data, window, 1) if window else (None, None)
    model = Network(config["kind"], x.shape[1]).to(device)
    model.load_state_dict(bundle["state"])
    model.eval()
    means, quantiles = [], []
    with torch.inference_mode():
        for start in range(0, len(rows), 1024):
            batch = rows[start:start+1024]
            seq = None if not window else torch.as_tensor(sequence_batch(history, indexes, ages, batch, window), device=device)
            mean, q = model(torch.as_tensor(x[batch], device=device), seq)
            means.append(mean.cpu().numpy()*bundle["target_scale"]+bundle["target_mean"])
            quantiles.append(q.cpu().numpy()*bundle["target_scale"][None, :, None]+bundle["target_mean"][None, :, None])
    return np.concatenate(means), np.concatenate(quantiles)
