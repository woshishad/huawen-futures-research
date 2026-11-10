"""Finish all stages after early history models complete; fail on any error."""
from common31 import *
import subprocess


def run(script, *args):
    name = script.removesuffix('.py') + '_' + '_'.join(args)
    print('STAGE', name, flush=True)
    with (LOG/f'{name}.log').open('w') as log:
        result = subprocess.run([sys.executable, str(Path(__file__).parent/script), *args],
                                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'{name} failed; see {LOG/name}.log')


def main():
    from history31 import configurations
    freeze()
    while True:
        missing = [f"{c['id']}_{phase}" for c in configurations() for phase in PHASES[:2]
                   if not (OUT/'checkpoints'/f"{c['id']}_{phase}.json").exists()]
        if not missing:
            break
        print('WAITING_FOR_EARLY_HISTORY', len(missing), missing[:2], flush=True)
        time.sleep(20)
    from evaluate31 import recipes
    dump(OUT/'evaluation_plan.json', dict(recipes=recipes(),
         code={p.name: digest(p) for p in Path(__file__).parent.glob('*.py')},
         timestamp=time.time(), final_started=False))
    run('evaluate31.py', 'early')
    dump(OUT/'selection_hash.json', dict(sha256=digest(OUT/'frozen_selection.json'), timestamp=time.time()))
    jobs = []
    for script in ['train31.py', 'neural31.py']:
        logfile = (LOG/f'{script}_final.log').open('w')
        p = subprocess.Popen([sys.executable, str(Path(__file__).parent/script), 'final'],
                             cwd=ROOT, stdout=logfile, stderr=subprocess.STDOUT)
        jobs.append((p, logfile, script))
    for p, log, script in jobs:
        code = p.wait()
        log.close()
        if code:
            raise RuntimeError(f'{script} final failed')
    run('history31.py', 'final')
    run('evaluate31.py', 'final')
    run('rules31.py', 'final')
    run('controls31.py', 'v29')
    run('controls31.py', 'v30')
    dump(OUT/'pipeline_complete.json', dict(completed=True, timestamp=time.time(),
         selection_unchanged=digest(OUT/'frozen_selection.json') == read(OUT/'selection_hash.json')['sha256']))
    print('PIPELINE_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
