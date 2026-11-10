"""Forward-only CatBoost direction tuning with frozen v21 trading controls."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'research_v21'))
from common21 import (WORKSPACE, DATES, META, SIDES, FEES, EX, TICK, TICK_VALUE,
    OLD, np, pd, joblib, read, dump, digest, csv, eligible, statistics,
    context, FEATURES, day_weights, feature_matrix, apply_filter, PARAMS, FOLDS,
    POLICIES, simulate)
from dataclasses import asdict
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss, confusion_matrix

SOURCE = Path(__file__).parent
OUT = WORKSPACE / '04_实验结果/v26_CatBoost方向调参'
DOC = WORKSPACE / '02_研究文档/v26'
LOG = WORKSPACE / '06_运行日志/v26'
PRIOR = WORKSPACE / '04_实验结果/v21_方向波动联合过滤'
SIGNALS = WORKSPACE / '04_实验结果/v20_短标签长持仓'
ROUNDS = [250, 500, 1000, 2000, 3000]
CONFIGS = {
    'base': {},
    'lr02': dict(learning_rate=.02),
    'lr01': dict(learning_rate=.01),
    'lr08': dict(learning_rate=.08),
    'depth5': dict(depth=5, learning_rate=.03),
    'depth6': dict(depth=6, learning_rate=.02),
    'regularized': dict(learning_rate=.02, l2_leaf_reg=100.),
    'borders128': dict(learning_rate=.02, border_count=128),
}
VARIANTS = ['direction', 'past_amplitude', 'predicted_amplitude']
PROB = ['p_down', 'p_flat', 'p_up']
EARLY = DATES[2:4]


def folders():
    for p in (OUT, DOC, LOG, OUT/'models', OUT/'predictions', OUT/'checkpoints',
              OUT/'curves', OUT/'signals', OUT/'trades'):
        p.mkdir(parents=True, exist_ok=True)


def freeze():
    folders()
    path = OUT/'plan.json'
    code = {name: digest(SOURCE/name) for name in ('common26.py', 'run26.py', 'evaluate26.py')}
    if path.exists():
        plan = read(path)
        assert plan['code'] == code, 'Training/evaluation code changed after freeze'
        return plan
    previous = WORKSPACE/'04_实验结果/v25_长历史LSTM净收益'
    protected = read(previous/'plan.json')['protected'].copy()
    manifest = previous/'本轮最终清单.json'
    protected.update(read(manifest))
    protected[str(manifest.relative_to(WORKSPACE))] = digest(manifest)
    for name, h in protected.items():
        assert digest(WORKSPACE/name) == h, name
    inputs = [ROOT/'output_v15/factors.npy', ROOT/'output_v15/metadata.parquet',
              PRIOR/'方向振幅标签.parquet', ROOT/OLD['books_path']]
    inputs += [PRIOR/'predictions'/f'{task}_{phase}.parquet'
               for task in ('direction', 'range') for phase in [*EARLY, 'final']]
    inputs += [SIGNALS/'signals'/f'stack_rules_positive_{phase}.parquet' for phase in [EARLY[-1], 'final']]
    plan = dict(version='v26', configs=CONFIGS, rounds=ROUNDS, original_params=PARAMS,
        features=FEATURES+['past_range8', 'past_rv8'], folds=FOLDS,
        input='Exact v21 current440 causal factors. Frozen fusion still includes full60s GRU; no new sequence input claimed.',
        target='Unchanged v21 direction8: down<=-1 tick, up>=1 tick, otherwise flat; mid only as label.',
        training='First eligible and resolved sample per session/1s bucket; day-balanced weights; decision+10s and actual label confirmation before next fold.',
        search='8 fixed parameter paths x5 tree counts x2 early folds. All paths fit3000 trees, no test-set early stopping. Select only declared checkpoints.',
        selection='Primary: max mean June17/18 accuracy, tie min mean LogLoss then fewer trees/name. Secondary: min mean LogLoss, tie accuracy/fewer trees/name.',
        final_roles='Frozen accuracy winner, frozen LogLoss winner, baseline250 and baseline3000; deduplicate identical configurations. Fit15-18, evaluate22-24 only after selection is saved.',
        controls='Change direction predictions only; v18 net signals and v21 amplitude predictions, p>.5, cost+1 amplitude gates, TP2/SL10,60s policy unchanged; past/predicted amplitude are parallel branches.',
        strategy_selection='No strategy retuning. June18 selected-direction branch >=3 trades, net>0, no unresolved for descriptive eligibility. All dates previously researched; production cash.',
        stress='All final model/variant combinations:500ms latency, extra1 tick each side, extra40 CNY roundtrip. Also fixed-fill costs.',
        resources=dict(workers=3, threads_per_model=6, gpu='Not used: preserve v21 CPU/rsm feature sampling; CPU search parallelism18 threads'),
        fees=asdict(FEES), execution=asdict(EX), independent_unseen=False, production_policy='cash',
        inputs={str(p.resolve().relative_to(WORKSPACE)):digest(p) for p in inputs},
        protected=protected, code=code)
    dump(path, plan)
    return plan


def load_context():
    b, _, ready = context()
    lab = pd.read_parquet(PRIOR/'方向振幅标签.parquet')
    np.testing.assert_array_equal(b.times, lab.ts_ns)
    return b, lab, ready


def split_rows(b, lab, ready, phase):
    days, test_days = FOLDS[phase]
    test = np.flatnonzero(b.data.trade_date.isin(test_days).to_numpy() & ready)
    boundary = int(b.times[test].min())
    valid = (b.data.trade_date.isin(days).to_numpy() & ready & eligible(b.data).to_numpy()
             & lab.resolved.to_numpy(bool) & (b.times+10_000_000_000 < boundary)
             & (lab.last_label_ns.to_numpy(np.int64) < boundary))
    anchors = b.data.loc[valid, ['ts_ns', 'session_id']].copy()
    anchors['bucket'] = anchors.ts_ns//1_000_000_000
    train = anchors.drop_duplicates(['session_id', 'bucket']).index.to_numpy()
    return train, test, boundary


def model_id(config, rounds):
    return f'{config}_n{int(rounds)}'


def metrics(scores, labels, prior):
    aligned = labels.set_index('ts_ns').loc[scores.ts_ns].reset_index(drop=True)
    valid = eligible(scores).to_numpy() & aligned.resolved.to_numpy(bool)
    y = aligned.direction.to_numpy(int)[valid]
    p = scores[PROB].to_numpy()[valid]
    pred = p.argmax(axis=1)
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    directional = ((p[:, 0] > .5) | (p[:, 2] > .5))
    result = dict(samples=len(y), accuracy=float(accuracy_score(y, pred)),
        balanced_accuracy=float(balanced_accuracy_score(y, pred)),
        logloss=float(log_loss(y, p, labels=[0, 1, 2])),
        majority_accuracy=float(np.mean(y == np.argmax(prior))),
        directional_calls=int(directional.sum()),
        directional_accuracy=float(np.mean(y[directional] == pred[directional])) if directional.any() else None)
    for cls, name in enumerate(('down', 'flat', 'up')):
        result[f'{name}_recall'] = float(cm[cls, cls]/cm[cls].sum()) if cm[cls].sum() else None
        result[f'{name}_precision'] = float(cm[cls, cls]/cm[:, cls].sum()) if cm[:, cls].sum() else None
        for j in range(3):
            result[f'cm_{cls}_{j}'] = int(cm[cls, j])
    return result


def ranking(records):
    assert set(records.phase.unique()) == set(EARLY)
    assert not records.duplicated(['config', 'rounds', 'phase']).any()
    counts = records.groupby(['config', 'rounds']).phase.nunique()
    assert counts.eq(2).all() and len(counts) == len(CONFIGS)*len(ROUNDS)
    return records.groupby(['config', 'rounds'], as_index=False).agg(
        mean_accuracy=('accuracy', 'mean'), mean_logloss=('logloss', 'mean'),
        mean_balanced_accuracy=('balanced_accuracy', 'mean'), min_day_accuracy=('accuracy', 'min'))


def winners(table):
    acc = table.sort_values(['mean_accuracy', 'mean_logloss', 'rounds', 'config'], ascending=[False, True, True, True]).iloc[0]
    loss = table.sort_values(['mean_logloss', 'mean_accuracy', 'rounds', 'config'], ascending=[True, False, True, True]).iloc[0]
    return {role: dict(config=r.config, rounds=int(r.rounds), id=model_id(r.config, r.rounds))
            for role, r in [('accuracy', acc), ('logloss', loss)]}
