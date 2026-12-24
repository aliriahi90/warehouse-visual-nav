import argparse
from pathlib import Path
from warehouse_nav.counterfactual.dynamic_stress import COHORTS,make_plan
from warehouse_nav.rl.ppo13_common import atomic_json
def main():
    p=argparse.ArgumentParser();p.add_argument('--cohort',choices=COHORTS,required=True);p.add_argument('--pilot',action='store_true');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    a.output.parent.mkdir(parents=True,exist_ok=True);atomic_json(a.output,make_plan(a.cohort,a.pilot));print('Saved',a.output)
if __name__=='__main__':main()
