"""Frozen diagnostic controls isolate rolling exits when the economic veto is active."""
from common38 import *
from evaluate38 import run_group
import argparse


def freeze_controls():
    selection=read(OUT/'selection.json')
    anchor=next(r for r in selection['recipes'] if r['id']==selection['diagnostic'])
    items=[]
    for space in [0.,1.25]:
        for manage in ['price','reverse','value']:
            r=dict(anchor,stage='direction',space=space,manage=manage)
            r['id']=f"diagnostic_{anchor['model']}_space{space:g}_{manage}"
            items.append(r)
    plan=dict(anchor=anchor,recipes=items,selection_hash=digest(OUT/'selection.json'),
        code=digest(SOURCE/'ablation38.py'),
        reason='Early strict8s positive-EV gates produced zero trades. Isolate wave-space and rolling-exit effects with the frozen direction-entry candidate. These controls omit the positive8s-EV requirement and cannot become the official strategy.',
        timing='Defined from June17/18 outcomes before reading final metrics or strategy returns; no reselection.')
    path=OUT/'ablation_plan.json'
    if path.exists():assert read(path)==plan
    else:dump(path,plan)
    return items


def main(phase):
    items=freeze_controls()
    if phase=='freeze':return
    results=[]
    for ph in (PHASES[:2] if phase=='early' else ['final']):
        for stress in (['base'] if phase=='early' else ['base','cap1','fee40','slip1','latency500']):
            results+=run_group(items[0]['model'],ph,items,stress,phase=='final')
    csv(OUT/f'ablations_{phase}.csv',pd.DataFrame(results).sort_values('tag'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['freeze','early','final']);main(p.parse_args().phase)
