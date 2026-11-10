"""Exact reruns of v29/v30 controls in separate writable output directories."""
from common31 import *
import argparse


def run29():
    import run29 as mod
    destination = OUT/'controls_v29'
    if (destination/'complete.json').exists():
        return
    for folder in ['', 'trades', 'signals', 'paired']:
        (destination/folder).mkdir(parents=True, exist_ok=True)
    mod.OUT = destination
    mod.evaluate(PHASES[1])
    mod.evaluate('final')
    mod.paired()
    dump(destination/'complete.json', dict(replays=270, new_fits=0, exact_v29_recipes=True))


def run30():
    import evaluate30 as mod
    destination = OUT/'controls_v30'
    if (destination/'complete.json').exists():
        return
    for folder in ['', 'trades', 'signals']:
        (destination/folder).mkdir(parents=True, exist_ok=True)
    link = destination/'predictions'
    if not link.exists():
        link.symlink_to(V30/'predictions', target_is_directory=True)
    mod.OUT = destination
    dump(destination/'frozen_selection.json', read(V30/'frozen_selection.json'))
    mod.evaluate(PHASES[:2])
    mod.evaluate(['final'], True)
    dump(destination/'complete.json', dict(new_fits=0, exact_v30_recipes=True,
        purpose='Recheck original v30 predictions under identical current costs; new models are in v31 proper.'))


def holding():
    import holding30 as mod
    destination = OUT/'holding'
    for folder in ['', 'trades', 'models', 'checkpoints', 'predictions']:
        (destination/folder).mkdir(parents=True, exist_ok=True)
    state_link = destination/'holding_states.parquet'
    if not state_link.exists():
        state_link.symlink_to(V30/'holding_states.parquet')
    for phase in PHASES:
        path = destination/'checkpoints'/f'features_{phase}.json'
        if not path.exists():
            dump(path, read(V30/'checkpoints'/f'features_{phase}.json'))
    # These data already have the exact requested cost. Train from scratch using
    # original states and per-fold feature rankings, then rerun the exit policy.
    mod.OUT = destination
    dump(destination/'frozen_selection.json', read(V30/'frozen_selection.json'))
    for phase in PHASES[:2]:
        mod.fit(phase)
    mod.evaluate(PHASES[1])
    mod.fit('final')
    mod.evaluate('final')
    dump(destination/'complete.json', dict(new_fits=3, state_source_hash=digest(V30/'holding_states.parquet'),
         data_rebuilt=False, data_reuse_reason='Exact same 20/0/.5 cost states, independent original entry groups.',
         note='Historical baseline and v30 A/C entries are used for clean holding-value replication.'))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['v29', 'v30', 'holding'])
    args = p.parse_args()
    freeze()
    {'v29': run29, 'v30': run30, 'holding': holding}[args.stage]()
