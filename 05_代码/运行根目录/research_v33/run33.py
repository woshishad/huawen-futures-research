"""Complete training and frozen comparisons without changing older versions."""
from common33 import *
import subprocess


def run(script,*args):
    logfile=LOG/f"{script}_{'_'.join(args) or 'run'}.log"
    print('START',script,args,flush=True)
    with logfile.open('w') as stream:
        r=subprocess.run([sys.executable,'-u',str(SOURCE/script),*args],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
    if r.returncode:raise RuntimeError(f'{script} failed, see {logfile}')
    print('DONE',script,args,flush=True)


def fit_phase(phase):
    log=(LOG/f'trees_{phase}.log').open('w')
    cpu=subprocess.Popen([sys.executable,'-u',str(SOURCE/'trees33.py'),phase],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    try:
        run('neural33.py',phase)
        status=cpu.wait()
        if status:raise RuntimeError(f'trees {phase} failed')
    finally:
        if cpu.poll() is None:cpu.terminate();cpu.wait()
        log.close()


def main():
    folders();run('test33.py');run('prepare33.py')
    fit_phase('early');run('evaluate33.py','early')
    frozen=digest(OUT/'selection.json')
    fit_phase('final');run('evaluate33.py','final')
    assert digest(OUT/'selection.json')==frozen
    dump(OUT/'pipeline_complete.json',dict(completed=True,selection_hash=frozen,
        plan_hash=digest(OUT/'plan.json'),independent_unseen=False))
    print('PIPELINE_COMPLETE',flush=True)


if __name__=='__main__':main()
