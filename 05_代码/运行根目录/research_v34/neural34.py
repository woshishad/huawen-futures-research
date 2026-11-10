"""Lower-rate, longer-budget refits with the exact v33 sequence architectures."""
from common34 import *
from sequence33 import indices
from neural33 import Model, predict
import torch
from torch import nn
import gc
import argparse


def fit(config, full, factors, meta, labels, train, valid, epochs):
    torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    source = meta.factor_row.to_numpy(np.int64)
    sample = np.asarray(factors[source[train]], float)
    mean = sample.mean(0).astype(np.float32); std = np.maximum(sample.std(0), 1e-5).astype(np.float32)
    del sample
    values = np.arcsinh((factors-mean)/std).astype(np.float32)
    frames = torch.as_tensor(values, device='cuda'); del values
    joined = np.r_[train, valid] if valid is not None else train
    ix, ex, ln = indices(full, source[joined], config['seconds'])
    indexes = torch.as_tensor(ix, device='cuda'); extras = torch.as_tensor(ex, device='cuda')
    lengths = torch.as_tensor(ln)
    target = torch.as_tensor(labels[NET].iloc[joined].to_numpy(np.float32)/5., device='cuda')
    direction = torch.as_tensor(labels.direction_8.iloc[joined].to_numpy(np.int64), device='cuda')
    weights = torch.as_tensor(day_weights(meta.iloc[train]), device='cuda', dtype=torch.float32)
    vw = torch.as_tensor(day_weights(meta.iloc[valid]), device='cuda', dtype=torch.float32) if valid is not None else None
    model = Model(config['kind']).cuda(); prior_p, initial = constants(meta, labels, train)
    with torch.no_grad():
        model.head[-1].weight.zero_()
        model.head[-1].bias[:3].copy_(torch.as_tensor(np.log(prior_p), device='cuda'))
        model.head[-1].bias[3:].copy_(torch.as_tensor(initial/5., device='cuda'))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=.03)
    batch = 128 if config['seconds'] == 120 else 256
    history = []; best = float('inf'); chosen = 1; stale = 0

    def losses(sl):
        x = torch.cat([frames[indexes[sl]], extras[sl]], dim=-1)
        x = x.masked_fill(extras[sl, :, -1:] == 0, 0.)
        out = model(x, lengths[sl])
        mse = (out[:, 3:]-target[sl]).square().mean(1)
        ce = nn.functional.cross_entropy(out[:, :3], direction[sl], reduction='none')
        return mse+.25*ce, mse, ce

    for epoch in range(1, epochs+1):
        model.train(); total = 0.
        for start in range(0, len(train), batch):
            sl = slice(start, min(start+batch, len(train)))
            loss, _, _ = losses(sl); loss = (loss*weights[sl]).mean()
            optimizer.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.); optimizer.step()
            total += float(loss.detach())*(sl.stop-sl.start)
        val_loss = val_mse = val_ce = None
        if valid is not None:
            model.eval(); parts = np.zeros(3)
            with torch.inference_mode():
                for offset in range(0, len(valid), batch):
                    end = min(offset+batch, len(valid)); sl = slice(len(train)+offset, len(train)+end)
                    loss, mse, ce = losses(sl); weight = vw[offset:end]
                    parts += [float((v*weight).sum()) for v in [loss, mse, ce]]
            val_loss, val_mse, val_ce = (parts/len(valid)).tolist()
            if val_loss < best-1e-5: best, chosen, stale = val_loss, epoch, 0
            else: stale += 1
        history.append(dict(epoch=epoch, train_loss=total/len(train), validation_loss=val_loss,
                            validation_mse_normalized=val_mse, validation_direction_ce=val_ce))
        print('EPOCH', config['id'], 'select' if valid is not None else 'refit', history[-1], flush=True)
        if valid is not None and stale >= config['patience']: break
    bundle = dict(config=config, mean_features=mean, std_features=std,
        state={k: v.detach().cpu() for k, v in model.state_dict().items()}, history=history,
        prior=prior_p, mean=initial, parameter_count=sum(p.numel() for p in model.parameters()))
    del model, frames, indexes, extras, target, direction, optimizer, weights
    gc.collect(); torch.cuda.empty_cache()
    return bundle, chosen


def train(config, phase, meta, labels, full, factors):
    stem = f"{config['id']}_{phase}"
    if cached(stem): return
    started = time.monotonic(); train_rows, test, boundary = split(meta, labels, phase)
    inner, valid = inner_split(meta, labels, train_rows)
    early, epochs = fit(config, full, factors, meta, labels, inner, valid, config['max_epochs'])
    bundle, _ = fit(config, full, factors, meta, labels, train_rows, None, epochs)
    bundle.update(train_rows=train_rows, inner_rows=inner, validation_rows=valid, epochs=epochs,
        early_history=early['history'], boundary=boundary, labels_last_ns=int(labels.last_ns_8.iloc[train_rows].max()))
    mp = OUT / 'models' / f'{stem}.joblib'; joblib.dump(bundle, mp)
    pred = meta.iloc[test][META + ['notional_cny']].copy().reset_index(drop=True)
    pred[OUTPUTS] = predict(bundle, full, factors, meta, test)
    files = [mp] + save_prediction(config, phase, pred, labels.iloc[test].reset_index(drop=True), bundle['prior'], bundle['mean'])
    checkpoint(stem, config, phase, bundle, files, started, epochs=epochs,
               searched_epochs=len(early['history']), parameter_count=bundle['parameter_count'], estimator_fits=2)


def main(phase):
    freeze(); torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    assert torch.cuda.is_available()
    meta, labels, full, factors = load()
    chosen = read(OUT / 'model_selection.json')['models'] if phase == 'final' else [c['id'] for c in NEURAL]
    for ph in (PHASES[:2] if phase == 'early' else ['final']):
        for c in NEURAL:
            if c['id'] in chosen: train(c, ph, meta, labels, full, factors)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('phase', choices=['early', 'final'])
    main(p.parse_args().phase)
