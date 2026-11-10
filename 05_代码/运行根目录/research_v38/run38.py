"""Run independent CPU/CUDA workers and collect reproducible resource telemetry."""
from common38 import *
import subprocess
import argparse
import psutil


def main(phase):
    folders();handles=[];processes=[];records=[]
    for name in ['trees38','neural38']:
        log=open(LOG/f'{name}_{phase}.log','a',buffering=1);handles.append(log)
        env=__import__('os').environ.copy()
        env.update(OMP_NUM_THREADS='6' if name=='trees38' else '2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
        p=subprocess.Popen([sys.executable,str(SOURCE/f'{name}.py'),phase],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=env)
        processes.append((name,p));print('START',name,phase,p.pid,flush=True)
    while any(p.poll() is None for _,p in processes):
        gpu=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True)
        records.append(dict(time=pd.Timestamp.now(tz='UTC').isoformat(),cpu_percent=psutil.cpu_percent(),
                            available_gb=psutil.virtual_memory().available/2**30,gpu=gpu.stdout.strip()))
        time.sleep(10)
    for h in handles:h.close()
    csv(LOG/f'resources_{phase}.csv',pd.DataFrame(records))
    result={name:p.returncode for name,p in processes};dump(LOG/f'completion_{phase}.json',result)
    print('FINISHED',result,flush=True)
    assert all(v==0 for v in result.values()),result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['early','final']);main(p.parse_args().phase)
