"""Feature engineering -> labels -> forward models -> frozen backtests."""
from common32 import *
import subprocess


def run(script,*args):
    path=LOG/f"{script}_{'_'.join(args) or 'run'}.log"
    print('START',script,args,flush=True)
    with path.open('w') as log:
        result=subprocess.run([sys.executable,'-u',str(SOURCE/script),*args],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'{script} failed: {path}')
    print('DONE',script,args,flush=True)


def main():
    folders()
    run('test32.py')
    run('features32.py')
    run('labels32.py')
    run('train32.py','early')
    run('evaluate32.py','early')
    frozen=digest(OUT/'selection.json')
    run('train32.py','final')
    run('evaluate32.py','final')
    assert digest(OUT/'selection.json')==frozen
    dump(OUT/'pipeline_complete.json',dict(completed=True,selection_hash=frozen,
        plan_hash=digest(OUT/'plan.json'),independent_unseen=False))
    print('PIPELINE_COMPLETE',flush=True)


if __name__=='__main__':main()
