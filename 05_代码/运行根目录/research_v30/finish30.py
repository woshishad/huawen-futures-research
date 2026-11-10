"""Resume the authorized research pipeline after early fits finish."""
from common30 import *
import subprocess,time

def run(script,*args):
 print('STAGE',script,*args,flush=True)
 result=subprocess.run([sys.executable,str(Path(__file__).parent/script),*args],cwd=ROOT)
 if result.returncode:raise SystemExit(result.returncode)

def main():
 while not (OUT/'checkpoints/full_d7_n1000_2026-06-18.json').exists() or not (OUT/'prediction_scores.csv').exists():time.sleep(5)
 run('evaluate30.py','early')
 frozen=dict(code={n:digest(Path(__file__).parent/n) for n in ['common30.py','train30.py','evaluate30.py','holding30.py']},
  selection_hash=digest(OUT/'frozen_selection.json'),holding_selection_hash=digest(OUT/'holding_selection.json'),
  inputs={str(p.relative_to(WORKSPACE)):digest(p) for p in [ROOT/'output_v15/factors.npy',ROOT/'output_v15/metadata.parquet',ROOT/OLD['books_path']]},
  timing='Saved before final model fitting and strategy evaluation.')
 dump(OUT/'evaluation_freeze.json',frozen)
 run('train30.py','final');run('holding30.py','train_final')
 run('evaluate30.py','final');run('holding30.py','final');run('audit30.py');run('report30.py')
 print('PIPELINE_FINISHED',flush=True)

if __name__=='__main__':main()
