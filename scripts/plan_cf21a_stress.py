"""Generate predeclared held-out stress routes without launching Isaac."""
import argparse,json
from pathlib import Path
from warehouse_nav.counterfactual.stress_plan import make_plan,COHORTS
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cohort',choices=tuple(COHORTS),required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    plan=make_plan(a.cohort);a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x',encoding='utf8') as f:json.dump(plan,f,indent=2,allow_nan=False)
    for m in plan['missions']:print(m['seed'],'target',m['target_index'],'detour ratio',round(m['feasible_detour_length']/m['planned_length'],3))
if __name__=='__main__':main()
