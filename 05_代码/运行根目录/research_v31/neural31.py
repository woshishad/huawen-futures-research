"""New-cost sequence models retain every factor snapshot inside each window."""
from common31 import *
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from sklearn.metrics import mean_squared_error, average_precision_score, accuracy_score, log_loss
import argparse
import gc

NEURAL_CONFIGS = [
    dict(id='mlp262', kind='mlp', seconds=0, count=262, versions=[7, 10]),
    dict(id='gru8_262', kind='gru', seconds=8, count=262, versions=[7]),
    dict(id='tcn8_262', kind='tcn', seconds=8, count=262, versions=[7]),
    dict(id='attention60_400', kind='attention', seconds=60, count=400, versions=[9]),
    dict(id='gru0_438', kind='gru', seconds=0, count=438, versions=[16]),
    dict(id='gru60_438', kind='gru', seconds=60, count=438, versions=[11, 16, 18, 19]),
    dict(id='gru120_438', kind='gru', seconds=120, count=438, versions=[24, 25]),
    dict(id='lstm120_438', kind='lstm', seconds=120, count=438, versions=[25]),
    dict(id='lstm300_438', kind='lstm', seconds=300, count=438, versions=[25]),
]
TARGETS = [f'h{h}_{s}' for h in [8, 30, 60, 120] for s in SIDES]
CAPACITY = {0: 1, 8: 32, 60: 128, 120: 256, 300: 640}


class Model(nn.Module):
    def __init__(self, kind, count):
        super().__init__()
        self.kind = kind
        self.project = nn.Sequential(nn.Linear(count + 3, 32), nn.LayerNorm(32), nn.GELU())
        if kind in ['gru', 'lstm']:
            self.temporal = (nn.GRU if kind == 'gru' else nn.LSTM)(32, 32, batch_first=True)
        elif kind == 'tcn':
            self.temporal = nn.ModuleList([nn.Conv1d(32, 32, 3, dilation=d) for d in [1, 2]])
        elif kind == 'attention':
            self.temporal = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(32, 4, 64, dropout=.1, batch_first=True), 1,
                enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 19))

    def forward(self, x, lengths):
        z = self.project(x)
        present = x[:, :, -1] > 0
        if self.kind in ['gru', 'lstm']:
            packed = pack_padded_sequence(z, lengths.cpu(), batch_first=True, enforce_sorted=False)
            _, state = self.temporal(packed)
            h = state[0][-1] if self.kind == 'lstm' else state[-1]
        elif self.kind == 'tcn':
            z = z.transpose(1, 2)
            for i, conv in enumerate(self.temporal):
                z = nn.functional.gelu(conv(nn.functional.pad(z, (2 * (2**i), 0))))
            z = z.transpose(1, 2)
            h = (z * present[:, :, None]).sum(1) / lengths.to(z.device)[:, None]
        elif self.kind == 'attention':
            z = self.temporal(z, src_key_padding_mask=~present)
            h = (z * present[:, :, None]).sum(1) / lengths.to(z.device)[:, None]
        else:
            h = z[:, 0]
        return self.head(h)


def window(full, rows, seconds):
    t = full.ts_ns.to_numpy(np.int64)
    begin = np.searchsorted(t, np.maximum(t[rows] - seconds * 10**9,
                                         full.factor_start_ns.to_numpy()[rows]))
    length = rows - begin + 1
    assert (length <= CAPACITY[seconds]).all()
    ix = begin[:, None] + np.arange(CAPACITY[seconds])[None, :]
    present = ix <= rows[:, None]
    safe = np.minimum(ix, rows[:, None])
    age = ((t[rows, None] - t[safe]) / 300e9).astype(np.float32)
    gap = full.gap_seconds.to_numpy(np.float32)[safe] / 5.
    extra = np.stack([age, gap, present.astype(np.float32)], axis=-1)
    extra[~present] = 0
    return safe, extra, length


def fit(config, full, factors, meta, labels, train, valid, epochs):
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    count = config['count']
    source_rows = meta.factor_row.to_numpy(np.int64)
    sample = np.asarray(factors[source_rows[train], :count], float)
    mean, std = sample.mean(0).astype(np.float32), np.maximum(sample.std(0), 1e-5).astype(np.float32)
    values = np.arcsinh((factors[:, :count] - mean) / std).astype(np.float32)
    frames = torch.as_tensor(values, device='cuda')
    joined = np.r_[train, valid] if valid is not None else train
    ix, ex, ln = window(full, source_rows[joined], config['seconds'])
    ix = torch.as_tensor(ix, device='cuda')
    extras = torch.as_tensor(ex, device='cuda')
    lengths = torch.as_tensor(ln)
    y = torch.as_tensor(labels[TARGETS].iloc[joined].to_numpy(np.float32) / 10., device='cuda')
    direction = torch.as_tensor(labels.direction.iloc[joined].to_numpy(np.int64), device='cuda')
    weights = torch.as_tensor(day_weights(meta.iloc[train]), device='cuda', dtype=torch.float32)
    model = Model(config['kind'], count).cuda()
    means = y[:len(train)].mean(0)
    with torch.no_grad():
        model.head[-1].weight[3:11].zero_()
        model.head[-1].bias[3:11].copy_(means)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0006, weight_decay=.03)
    history, best, chosen, stale = [], float('inf'), 1, 0
    batch = 128 if config['seconds'] == 300 else 256
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.
        for start in range(0, len(train), batch):
            sl = slice(start, min(start + batch, len(train)))
            x = torch.cat([frames[ix[sl]], extras[sl]], dim=-1)
            x = x.masked_fill(extras[sl, :, -1:] == 0, 0.)
            out = model(x, lengths[sl])
            loss = nn.functional.mse_loss(out[:, 3:11], y[sl], reduction='none').mean(1)
            loss += .25 * nn.functional.binary_cross_entropy_with_logits(out[:, 11:], (y[sl] > 0).float(), reduction='none').mean(1)
            loss += .25 * nn.functional.cross_entropy(out[:, :3], direction[sl], reduction='none')
            loss = (loss * weights[sl]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step()
            loss_sum += float(loss.detach()) * len(x)
        score = None
        if valid is not None:
            model.eval()
            total = 0.
            with torch.inference_mode():
                for start in range(len(train), len(joined), batch):
                    sl = slice(start, min(start + batch, len(joined)))
                    x = torch.cat([frames[ix[sl]], extras[sl]], dim=-1)
                    x = x.masked_fill(extras[sl, :, -1:] == 0, 0.)
                    out = model(x, lengths[sl])
                    loss = nn.functional.mse_loss(out[:, 3:11], y[sl], reduction='none').mean(1)
                    loss += .25 * nn.functional.binary_cross_entropy_with_logits(out[:, 11:], (y[sl] > 0).float(), reduction='none').mean(1)
                    loss += .25 * nn.functional.cross_entropy(out[:, :3], direction[sl], reduction='none')
                    total += float(loss.sum())
            score = total / len(valid)
            if score < best - 1e-5:
                best, chosen, stale = score, epoch, 0
            else:
                stale += 1
        history.append(dict(epoch=epoch, train_loss=loss_sum / len(train), validation_loss=score))
        print('GPU', config['id'], 'select' if valid is not None else 'refit', history[-1], flush=True)
        if valid is not None and stale >= 3:
            break
    bundle = dict(config=config, mean=mean, std=std,
                  state={k: v.detach().cpu() for k, v in model.state_dict().items()}, history=history)
    del model, frames, ix, extras, y, optimizer, weights
    gc.collect()
    torch.cuda.empty_cache()
    return bundle, chosen


def predict(bundle, full, factors, meta, rows):
    config = bundle['config']
    model = Model(config['kind'], config['count']).cuda()
    model.load_state_dict(bundle['state'])
    model.eval()
    values = np.arcsinh((factors[:, :config['count']] - bundle['mean']) / bundle['std']).astype(np.float32)
    frames = torch.as_tensor(values, device='cuda')
    source = meta.factor_row.to_numpy(np.int64)
    parts = []
    with torch.inference_mode():
        for start in range(0, len(rows), 256):
            rr = rows[start:start+256]
            ix, ex, ln = window(full, source[rr], config['seconds'])
            extra = torch.as_tensor(ex, device='cuda')
            x = torch.cat([frames[torch.as_tensor(ix, device='cuda')], extra], -1)
            x = x.masked_fill(extra[:, :, -1:] == 0, 0.)
            out = model(x, torch.as_tensor(ln))
            parts.append(torch.cat([out[:, :3].softmax(1), out[:, 3:11]*10, out[:, 11:].sigmoid()], 1).cpu().numpy())
    del model, frames
    torch.cuda.empty_cache()
    return np.concatenate(parts)


def train(config, phase, full, factors):
    stem = f"{config['id']}_{phase}"
    checkpoint = OUT / 'checkpoints' / f'{stem}.json'
    if checkpoint.exists():
        old = read(checkpoint)
        for name, h in old['files'].items():
            assert digest(OUT / name) == h
        return
    start = time.monotonic()
    meta, _, labels = load()
    train_rows, test, boundary = split(meta, labels, phase, 8, TARGETS)
    factor_rows = meta.factor_row.to_numpy(np.int64)
    complete = (meta.ts_ns.to_numpy() - full.factor_start_ns.to_numpy()[factor_rows]) >= config['seconds']*10**9
    known = labels.direction.isin([0, 1, 2]).to_numpy()
    train_rows = train_rows[complete[train_rows] & known[train_rows]]
    test = test[complete[test]]
    cut = int(len(train_rows)*.8)
    inner, valid = train_rows[:cut], train_rows[cut:]
    limit = int(meta.ts_ns.iloc[valid[0]])
    inner = inner[(labels.last_ns.iloc[inner].to_numpy() < limit) &
                  (meta.ts_ns.iloc[inner].to_numpy() + 300_000_000_000 < limit)]
    early, epochs = fit(config, full, factors, meta, labels, inner, valid, 10)
    bundle, _ = fit(config, full, factors, meta, labels, train_rows, None, epochs)
    bundle.update(train_rows=train_rows, inner_rows=inner, validation_rows=valid,
                  early_history=early['history'], epochs=epochs, boundary=boundary,
                  labels_last_ns=int(labels.last_ns.iloc[train_rows].max()))
    pred = predict(bundle, full, factors, meta, test)
    scores = meta.iloc[test].copy().reset_index(drop=True)
    scores[['p_down', 'p_flat', 'p_up'] + [f'ev_{n}' for n in TARGETS] + [f'profit_{n}' for n in TARGETS]] = pred
    records = []
    for j, n in enumerate(TARGETS):
        y = labels[n].iloc[test].to_numpy()
        valid_y = np.isfinite(y)
        baseline = float(labels[n].iloc[train_rows].mean())
        records.append(dict(model=config['id'], phase=phase, target=n, samples=int(valid_y.sum()),
            rmse=float(np.sqrt(mean_squared_error(y[valid_y], pred[valid_y, 3+j]))),
            constant_rmse=float(np.sqrt(np.mean((y[valid_y]-baseline)**2))),
            profit_ap=float(average_precision_score(y[valid_y] > 0, pred[valid_y, 11+j])),
            positive_rate=float((y[valid_y] > 0).mean()), predicted_positive=int((pred[valid_y, 3+j] > 0).sum())))
    mp, pp = OUT/'models'/f'{stem}.joblib', OUT/'predictions'/f'{stem}.parquet'
    joblib.dump(bundle, mp)
    scores.to_parquet(pp, index=False)
    csv(OUT/'checkpoints'/f'{stem}_scores.csv', pd.DataFrame(records))
    dump(checkpoint, dict(model=config['id'], phase=phase, train_rows=len(train_rows), test_rows=len(test),
        features=config['count'], seconds=time.monotonic()-start, history_seconds=config['seconds'], epochs=epochs,
        new_fits=2, labels_last_ns=bundle['labels_last_ns'], boundary=boundary,
        training_last_ns=int(meta.ts_ns.iloc[train_rows].max()),
        files={str(p.relative_to(OUT)): digest(p) for p in [mp, pp]}))
    print('NEURAL COMPLETE', stem, round(time.monotonic()-start, 1), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['early', 'final'])
    args = parser.parse_args()
    freeze()
    if args.phase == 'final':
        assert (OUT/'frozen_selection.json').exists()
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    full = pd.read_parquet(ROOT/'output_v15/metadata.parquet')
    factors, _ = cost_factors(np.load(ROOT/'output_v15/factors.npy', mmap_mode='r'))
    for config in NEURAL_CONFIGS:
        for phase in PHASES[:2] if args.phase == 'early' else ['final']:
            train(config, phase, full, factors)


if __name__ == '__main__':
    main()
