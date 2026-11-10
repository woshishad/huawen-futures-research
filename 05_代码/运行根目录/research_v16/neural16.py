"""All factors at every observed timestamp, with shared temporal parameters."""

from common16 import *
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
import time
import gc


def sequence_index(b, rows, seconds):
    rows = np.asarray(rows, np.int64)
    begin, _, counts, ready = b.indices[seconds]
    assert ready[rows].all()
    steps = {0: 1, 60: 128, 120: 256}[seconds]
    ix = begin[rows, None] + np.arange(steps)[None, :]
    present = ix <= rows[:, None]
    safe = np.minimum(ix, rows[:, None])
    age = ((b.times[rows, None] - b.times[safe]) / 1e9).astype(np.float32)
    gap = b.data.gap_seconds.to_numpy(np.float32)[safe]
    extra = np.stack([age / 120., gap / 5., present.astype(np.float32)], axis=-1)
    extra[~present] = 0
    return safe.astype(np.int64), extra, counts[rows].astype(np.int64)


def fit_scaler(b, rows):
    # Training anchors only; no validation/test rows fit preprocessing parameters.
    x = np.asarray(b.values[rows], np.float64)
    return dict(mean=x.mean(axis=0).astype(np.float32),
                std=np.maximum(x.std(axis=0), 1e-5).astype(np.float32),
                fit_rows=np.asarray(rows, np.int64))


def normalized(b, scaler):
    x = (np.asarray(b.values, np.float32) - scaler["mean"]) / scaler["std"]
    assert np.isfinite(x).all()
    # Smoothly compress extremes without clipping distinct tail observations together.
    return np.arcsinh(x).astype(np.float32)


class Model(nn.Module):
    def __init__(self, n_features=438, projection=32, hidden=32):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(n_features+3, projection), nn.LayerNorm(projection), nn.GELU())
        self.temporal = nn.GRU(projection, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 2)

    def forward(self, sequence, lengths, representation=False):
        z = self.project(sequence)
        packed = pack_padded_sequence(z, lengths.cpu(), batch_first=True, enforce_sorted=False)
        h = self.temporal(packed)[1][-1]
        return h if representation else self.head(h)


def inner_split(b, labels, rows):
    split = int(len(rows)*.8)
    train, valid = rows[:split], rows[split:]
    cutoff = int(b.times[valid[0]])
    exits = labels[["exit_long", "exit_short"]].max(axis=1).fillna(0).to_numpy(np.int64)
    train = train[(b.times[train]+10_000_000_000 < cutoff) & (exits[train] < cutoff)]
    assert len(train) and len(valid)
    return train, valid


def tensor_batch(frames, indexes, extras, lengths, positions):
    ix = indexes[positions]
    side = extras[positions]
    x = torch.cat([frames[ix], side], dim=-1)
    x = x.masked_fill(side[:, :, -1:] == 0, 0)
    return x, lengths[positions]


def fit_phase(b, labels, rows, validation, seconds, epochs, suffix):
    device = "cuda"
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    scaler = fit_scaler(b, rows)
    frames = torch.as_tensor(normalized(b, scaler), device=device)
    joined = np.r_[rows, validation] if validation is not None else rows
    ix, extra, lengths = sequence_index(b, joined, seconds)
    indexes = torch.as_tensor(ix, device=device)
    extras = torch.as_tensor(extra, device=device)
    length_tensor = torch.as_tensor(lengths)
    y = (labels.iloc[joined][["net_long", "net_short"]].to_numpy() > 0).astype(np.float32)
    truth = torch.as_tensor(y, device=device)
    weights = torch.as_tensor(day_weights(b.data.iloc[rows]), device=device, dtype=torch.float32)
    raw_weights = weights.cpu().numpy()
    rate = np.average(y[:len(rows)], axis=0, weights=raw_weights)
    positive_weight = np.minimum(np.sqrt((1-rate)/np.maximum(rate, 1e-6)), NEURAL["positive_weight_cap"])
    pw = torch.as_tensor(positive_weight, device=device, dtype=torch.float32)
    model = Model(projection=NEURAL["projection"], hidden=NEURAL["hidden"]).to(device)
    with torch.no_grad():
        prior = np.clip(rate, 1e-6, 1-1e-6)
        model.head.bias.copy_(torch.as_tensor(np.log(prior/(1-prior))+np.log(positive_weight), device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=NEURAL["learning_rate"], weight_decay=NEURAL["weight_decay"])
    best, chosen, stale, history = float("inf"), 1, 0, []
    batch = NEURAL["batch"]
    for epoch in range(1, epochs+1):
        start = time.monotonic()
        model.train()
        total = 0.
        for begin in range(0, len(rows), batch):
            positions = slice(begin, min(begin+batch, len(rows)))
            x, lens = tensor_batch(frames, indexes, extras, length_tensor, positions)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, lens)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, truth[positions], pos_weight=pw, reduction="none").mean(1)
            loss = (loss*weights[positions]).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step()
            total += float(loss.detach()) * len(x)
        metric = None
        if validation is not None:
            model.eval()
            val_loss = 0.
            with torch.inference_mode():
                for begin in range(len(rows), len(joined), batch):
                    positions = slice(begin, min(begin+batch, len(joined)))
                    x, lens = tensor_batch(frames, indexes, extras, length_tensor, positions)
                    logits = model(x, lens) - torch.log(pw)
                    val_loss += float(nn.functional.binary_cross_entropy_with_logits(logits, truth[positions], reduction="sum"))
            metric = val_loss/(2*len(validation))
            if metric < best-1e-6:
                best, chosen, stale = metric, epoch, 0
            else:
                stale += 1
        entry = dict(epoch=epoch, train_loss=total/len(rows), validation_logloss=metric,
                     seconds=time.monotonic()-start)
        history.append(entry)
        print(f"GPU {suffix} window={seconds}s {'early' if validation is not None else 'refit'} {entry}", flush=True)
        if validation is not None and stale >= NEURAL["patience"]:
            break
    bundle = dict(state={k:v.detach().cpu() for k,v in model.state_dict().items()}, scaler=scaler,
                  positive_weight=positive_weight, history=history,
                  parameters=sum(p.numel() for p in model.parameters()))
    del frames, indexes, extras, truth, weights, model, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    return bundle, chosen


def infer_prob(bundle, b, rows, device="cuda", representations=False):
    torch.set_num_threads(2)
    model = Model(projection=NEURAL["projection"], hidden=NEURAL["hidden"]).to(device)
    model.load_state_dict(bundle["state"])
    model.eval()
    frames = torch.as_tensor(normalized(b, bundle["scaler"]), device=device)
    parts = []
    with torch.inference_mode():
        for start in range(0, len(rows), NEURAL["batch"]):
            ix, extra, lengths = sequence_index(b, rows[start:start+NEURAL["batch"]], bundle["seconds"])
            indexes = torch.as_tensor(ix, device=device)
            extras = torch.as_tensor(extra, device=device)
            x, lens = tensor_batch(frames, indexes, extras, torch.as_tensor(lengths), slice(None))
            logits = model(x, lens, representation=representations)
            if not representations:
                logits = torch.sigmoid(logits-torch.as_tensor(np.log(bundle["positive_weight"]), device=device))
            parts.append(logits.cpu().numpy())
    del model, frames
    if device == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(parts)


def infer(bundle, b, rows, base, device="cuda"):
    p = infer_prob(bundle, b, rows, device)
    s = base.set_index("ts_ns").loc[b.times[rows]].reset_index()
    s["p_long"], s["p_short"] = p[:, 0], p[:, 1]
    return compose(s)


def train(seconds, stride, suffix):
    stem = f"gru_{seconds}s_{suffix}"
    previous = cached(stem)
    if previous:
        return previous
    assert torch.cuda.is_available(), "GPU required for the frozen resource plan"
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    b, labels, ready = context()
    all_rows, test, next_ns = fold_rows(b, labels, ready, suffix, stride)
    rows = all_rows[labels.filled.iloc[all_rows].to_numpy(bool)]
    inner, valid = inner_split(b, labels, rows)
    early, epochs = fit_phase(b, labels, inner, valid, seconds, NEURAL["epochs"], suffix)
    bundle, _ = fit_phase(b, labels, rows, None, seconds, epochs, suffix)
    bundle.update(kind="gru", seconds=seconds, stride=stride, features=FEATURES, training_rows=all_rows,
                  probability_training_rows=rows, inner_rows=inner, inner_validation_rows=valid,
                  epochs=epochs, early_history=early["history"], constants=constants(b.data, labels, all_rows),
                  **boundaries(b, labels, all_rows, next_ns))
    base = pd.read_parquet(OUT / "predictions" / f"cat_s{stride}_{suffix}.parquet")
    scores = infer(bundle, b, test, base)
    result = save_checkpoint(stem, bundle, scores, start, device=torch.cuda.get_device_name(0),
                             gpu_peak_gib=torch.cuda.max_memory_allocated()/1024**3, epochs=epochs,
                             parameters=bundle["parameters"])
    print(f"GPU COMPLETE {stem}: {result['elapsed_seconds']:.1f}s", flush=True)
    return result
