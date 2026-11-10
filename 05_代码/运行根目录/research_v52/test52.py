"""Regression checks inherited from v51 plus horizon/capacity invariants."""
from common52 import *
from test51 import run_tests

def run():
    cases=run_tests()
    assert HORIZONS==[300,600,1200] and MAX_POSITIONS==10
    assert all(p['horizon'] in HORIZONS for p in policies())
    dump(OUT/'behavior_tests.json',dict(passed=True,v51_cases=len(cases),horizons=HORIZONS,max_positions=MAX_POSITIONS))
    print('V52_TESTS',len(cases),'horizon/capacity checks passed',flush=True)

if __name__=='__main__':run()
