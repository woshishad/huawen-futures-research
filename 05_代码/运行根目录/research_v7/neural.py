"""小型MLP、GRU和因果TCN，训练函数仅由用户运行入口调用。"""

import numpy as np
import torch
from torch import nn

from preprocess import fit_preprocess, transform, components, weights, sequence_batch
from common import HORIZONS


class CausalConv(nn.Module):
    """卷积只向左补零，任意位置不访问其右侧帧。"""

    def __init__(self, inputs, outputs, dilation):
        super().__init__()
        self.pad = 2 * dilation
        self.conv = nn.Conv1d(inputs, outputs, 3, dilation=dilation)

    def forward(self, x):
        return self.conv(torch.nn.functional.pad(x, (self.pad, 0)))


class SmallNet(nn.Module):
    """当前特征分支与可选历史序列分支合并，输出3个方向项和3个成本项。"""

    def __init__(self, kind, current_dim, sequence_dim=34):
        super().__init__()
        self.kind = kind
        self.current = nn.Sequential(nn.Linear(current_dim, 64), nn.GELU(), nn.Dropout(.1), nn.Linear(64, 24), nn.GELU())
        if kind == "gru":
            self.temporal = nn.GRU(sequence_dim, 24, batch_first=True)
        elif kind == "tcn":
            self.temporal = nn.Sequential(CausalConv(sequence_dim, 24, 1), nn.GELU(), nn.Dropout(.1),
                                          CausalConv(24, 24, 2), nn.GELU(), CausalConv(24, 24, 4), nn.GELU())
        elif kind != "mlp":
            raise ValueError("不支持的神经网络类型。")
        self.head = nn.Sequential(nn.Linear(24 if kind == "mlp" else 48, 32), nn.GELU(), nn.Linear(32, 6))

    def forward(self, current, sequence=None):
        now = self.current(current)
        if self.kind == "gru":
            past, _ = self.temporal(sequence)
            now = torch.cat([now, past[:, -1]], dim=1)
        elif self.kind == "tcn":
            past = self.temporal(sequence.transpose(1, 2))[:, :, -1]
            now = torch.cat([now, past], dim=1)
        return self.head(now)


def purge_split(data, rows):
    """最后20%的训练时间用于早停，拟合段标签实际结束须早于验证起点。"""
    cutoff = max(1, int(len(rows) * .8))
    validation = rows[cutoff:]
    first = int(data.ts_ns.iloc[validation[0]])
    fit = rows[:cutoff]
    exits = data.iloc[fit][[f"target_{h}_exit_ns" for h in HORIZONS]]
    # 取消订单没有持仓退出时间，按最长计划期限保守处理，不能以空值绕开隔离。
    latest = data.ts_ns.iloc[fit].to_numpy(np.int64) + int(12e9)
    for c in exits:
        valid = exits[c].notna().to_numpy()
        v = exits[c].fillna(0).to_numpy(np.int64)
        latest[valid] = np.maximum(latest[valid], v[valid])
    fit = fit[latest < first]
    if min(len(fit), len(validation)) < 100:
        raise ValueError("深度模型的顺序早停样本不足。")
    return fit, validation


def train_network(config, data, rows, features, indexes, ages, device, threads, max_epochs):
    """先在训练内部顺序早停，再按选定轮数重训完整训练段，不看外部验证日。"""
    torch.set_num_threads(threads)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("请求CUDA但当前不可用，请检查环境或显式使用--device cpu。")
    inner, validation = purge_split(data, rows)
    kind, steps = config["kind"], config.get("steps", 1)
    yall = components(data)

    def stage(fit_rows, check_rows, epochs, early_stop):
        """缩放与选因子在本阶段拟合段单独计算；验证只用于确定训练轮数。"""
        torch.manual_seed(2026)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(2026)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        pre = fit_preprocess(data, fit_rows, features, config["feature_set"] == "训练内精选96")
        now = transform(data, pre["current"])
        frame = transform(data, pre["sequence"])
        sample_weight = weights(data.iloc[fit_rows])
        mean = np.average(yall[fit_rows], axis=0, weights=sample_weight)
        scale = np.maximum(np.sqrt(np.average((yall[fit_rows] - mean) ** 2, axis=0, weights=sample_weight)), 1.)
        normalized = ((yall - mean) / scale).astype(np.float32)
        network = SmallNet(kind, now.shape[1]).to(device)
        optimizer = torch.optim.AdamW(network.parameters(), lr=.001, weight_decay=.001)
        best_loss, best_epoch, stale, history = float("inf"), 1, 0, []
        for epoch in range(1, epochs + 1):
            network.train()
            train_loss, total = 0., 0
            # 按时间顺序遍历，不随机切分或打乱高频样本。
            for begin in range(0, len(fit_rows), 512):
                batch = fit_rows[begin:begin + 512]
                x = torch.from_numpy(now[batch]).to(device)
                seq = None if kind == "mlp" else torch.from_numpy(sequence_batch(frame, indexes, ages, batch, steps)).to(device)
                target = torch.from_numpy(normalized[batch]).to(device)
                weight = torch.as_tensor(sample_weight[begin:begin + 512], dtype=torch.float32, device=device)
                optimizer.zero_grad(set_to_none=True)
                error = ((network(x, seq) - target) ** 2).mean(dim=1)
                loss = (error * weight).mean()
                if not torch.isfinite(loss):
                    raise ValueError("神经网络损失非有限。")
                loss.backward()
                nn.utils.clip_grad_norm_(network.parameters(), 5.)
                optimizer.step()
                train_loss += float(loss.detach()) * len(batch)
                total += len(batch)
            value = train_loss / total
            validation_loss = None
            if early_stop:
                network.eval()
                total_error, count = 0., 0
                with torch.inference_mode():
                    for begin in range(0, len(check_rows), 2048):
                        batch = check_rows[begin:begin + 2048]
                        x = torch.from_numpy(now[batch]).to(device)
                        seq = None if kind == "mlp" else torch.from_numpy(sequence_batch(frame, indexes, ages, batch, steps)).to(device)
                        y = torch.from_numpy(normalized[batch]).to(device)
                        total_error += float(((network(x, seq) - y) ** 2).sum())
                        count += len(batch) * 6
                validation_loss = total_error / count
                if validation_loss < best_loss - 1e-5:
                    best_loss, best_epoch, stale = validation_loss, epoch, 0
                else:
                    stale += 1
            history.append({"epoch": epoch, "train_loss": value, "validation_loss": validation_loss})
            print(f"{config['id']} {'内部早停' if early_stop else '全段重训'} {epoch}/{epochs} loss={value:.4f}", flush=True)
            if early_stop and stale >= 3:
                break
        state = {k: v.detach().cpu() for k, v in network.state_dict().items()}
        return pre, state, mean, scale, best_epoch, history

    _, _, _, _, best_epoch, early_history = stage(inner, validation, max_epochs, True)
    pre, state, mean, scale, _, full_history = stage(rows, None, best_epoch, False)
    return {"preprocess": pre, "state": state, "target_mean": mean, "target_scale": scale,
            "chosen_epochs": best_epoch, "early_history": early_history, "full_history": full_history,
            "inner_train_last_ns": int(data.ts_ns.iloc[inner].max()),
            "inner_validation_first_ns": int(data.ts_ns.iloc[validation].min()), "inner_train_rows": len(inner),
            "inner_validation_rows": len(validation), "device_trained": device}


def infer_network(bundle, data, rows, indexes, ages, device="cpu"):
    """只执行前向计算，模型加载不隐式触发训练。"""
    pre, config = bundle["preprocess"], bundle["config"]
    now, frame = transform(data, pre["current"]), transform(data, pre["sequence"])
    network = SmallNet(config["kind"], now.shape[1]).to(device)
    network.load_state_dict(bundle["state"])
    network.eval()
    pieces = []
    with torch.inference_mode():
        for begin in range(0, len(rows), 2048):
            batch = rows[begin:begin + 2048]
            seq = None if config["kind"] == "mlp" else torch.from_numpy(sequence_batch(frame, indexes, ages, batch, config["steps"])).to(device)
            value = network(torch.from_numpy(now[batch]).to(device), seq).cpu().numpy()
            pieces.append(value * bundle["target_scale"] + bundle["target_mean"])
    return np.concatenate(pieces)
