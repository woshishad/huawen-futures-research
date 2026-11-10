"""Resume-safe sequencer; every failed subprocess stops delivery."""
from common44 import *
import subprocess

def call(module,*args):
    name=module+'_'+'_'.join(args);print('START',name,flush=True)
    with open(LOG/(name+'.log'),'w') as f:
        subprocess.run([sys.executable,str(Path(__file__).parent/(module+'.py')),*args],stdout=f,stderr=subprocess.STDOUT,check=True,cwd=ROOT)
    print('DONE',name,flush=True)

if __name__=='__main__':
    freeze()
    call('test44')
    call('train44','early');call('train44','features');call('ensemble44','early')
    for stage in ['S1','L1','L2','F1','M1']:call('backtest44',stage,'early')
    # Final does not begin until ALL labels/models/policy choices are frozen.
    files=[*OUT.glob('*selection.json'),*OUT.glob('*ranking.csv'),OUT/'plan.json']
    if not (OUT/'before_final_freeze.json').exists():dump(OUT/'before_final_freeze.json',dict(time_ns=time.time_ns(),files={str(p.relative_to(OUT)):digest(p) for p in files}))
    call('train44','final');call('ensemble44','final')
    for stage in ['S1','L1','L2','F1','M1']:call('backtest44',stage,'final')
    dump(OUT/'training_backtest_complete.json',dict(time_ns=time.time_ns(),new_model_bundles=len(list((OUT/'models').glob('*.joblib'))),runs=len(list((OUT/'runs').glob('*.json')))))
