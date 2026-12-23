"""Generate paired clean/unmapped-clutter development manifest without Isaac."""
import argparse,json
from pathlib import Path
from warehouse_nav.counterfactual.closed_loop_plan import make_plan,COHORTS

def main():
    p=argparse.ArgumentParser();p.add_argument('--cohort',choices=list(COHORTS),required=True)
    p.add_argument('--pairs',type=int,default=6);p.add_argument('--seed',type=int,required=True);p.add_argument('--output',required=True)
    a=p.parse_args();out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError(out)
    plan=make_plan(a.cohort,a.pairs,a.seed)
    with out.open('x',encoding='utf8') as f:json.dump(plan,f,indent=2,allow_nan=False)
    for m in plan['missions']:print(f"Seed {m['seed']}: nominal {m['planned_length']:.2f} m; grid detour {m['feasible_detour_length']:.2f} m")
    print(f'Saved {out}')
if __name__=='__main__':main()
