"""Open-ended policy and ten-lot configuration checks."""
from common53 import *
from test51 import run_tests

def run():
    inherited=run_tests()
    ps=policies();assert len(ps)==15 and all(p['horizon'] is None for p in ps)
    assert all(p['take'] is None for p in ps);assert all(p['stop']==1000 for p in ps)
    assert MAX_POSITIONS==10
    dump(OUT/'behavior_tests.json',dict(passed=True,inherited_cases=len(inherited),policies=len(ps),
        no_artificial_horizon=True,no_take_profit_timer=True,max_positions=MAX_POSITIONS))
    print('V53_TESTS',len(inherited),'open-ended horizon and ten-lot checks passed',flush=True)

if __name__=='__main__':run()
