"""Run tuning, freeze early selections, then refit and replay final dates."""
from common34 import *
import subprocess


def run(script, *args):
    path = LOG / f"{script}_{'_'.join(args) or 'run'}.log"
    print('START', script, args, flush=True)
    with path.open('w') as stream:
        r = subprocess.run([sys.executable, '-u', str(SOURCE / script), *args], cwd=ROOT,
                           stdout=stream, stderr=subprocess.STDOUT)
    if r.returncode: raise RuntimeError(f'{script} failed: {path}')
    print('DONE', script, args, flush=True)


def fit_phase(phase):
    with (LOG / f'trees_{phase}.log').open('w') as stream:
        cpu = subprocess.Popen([sys.executable, '-u', str(SOURCE / 'trees34.py'), phase],
                               cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        try:
            run('neural34.py', phase)
            assert cpu.wait() == 0, f'tree stage failed: {phase}'
        finally:
            if cpu.poll() is None: cpu.terminate(); cpu.wait()


def main():
    folders(); run('test34.py'); freeze(); started = time.monotonic()
    fit_phase('early'); run('select34.py'); run('evaluate34.py', 'early')
    frozen = {n: digest(OUT / n) for n in ['model_selection.json', 'selection.json']}
    fit_phase('final'); run('evaluate34.py', 'final')
    for n, h in frozen.items(): assert digest(OUT / n) == h
    dump(OUT / 'pipeline_complete.json', dict(completed=True, selection_hashes=frozen,
         seconds=time.monotonic()-started, plan_hash=digest(OUT / 'plan.json'), independent_unseen=False))
    print('PIPELINE_COMPLETE', flush=True)


if __name__ == '__main__': main()
