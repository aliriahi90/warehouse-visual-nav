"""Create immutable, reserved-seed physical risk-audit fixtures."""
import argparse
from pathlib import Path
from warehouse_nav.counterfactual.physical_audit import COHORTS,make_plan
from warehouse_nav.rl.ppo13_common import atomic_json

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cohort',choices=COHORTS,required=True)
    p.add_argument('--pilot',action='store_true');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    a.output.parent.mkdir(parents=True,exist_ok=True);d=make_plan(a.cohort,a.pilot);atomic_json(a.output,d)
    print('Saved',a.output,'fixtures',len(d['fixtures']),flush=True)
if __name__=='__main__':main()
