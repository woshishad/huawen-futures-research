"""Complete the explicitly requested converged sparse revision and audits."""
from run44 import call
from common44 import *

if __name__=='__main__':
    # Run after the converged early process completes; checkpoints verify reuse.
    call('test44');call('train44','features');call('backtest44','F1','early');call('matched44','early')
    files=[OUT/'F1_strategy_selection.json',OUT/'F1_ranking.csv',OUT/'sparse_solver_revision.json']
    if not (OUT/'sparse_before_final_freeze.json').exists():dump(OUT/'sparse_before_final_freeze.json',dict(time_ns=time.time_ns(),files={str(p.relative_to(OUT)):digest(p) for p in files}))
    call('train44','final');call('backtest44','F1','final');call('matched44','final')
    call('audit44');call('report44')
