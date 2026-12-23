"""Generate deterministic analytic fixtures outside Isaac Sim."""
import argparse,json,hashlib
from pathlib import Path
from warehouse_nav.simulation.scene_spec import SceneSpec
from warehouse_nav.counterfactual.geometry import make_pair

RANGES={'train':(71000,73000),'val':(73000,74000),'test':(74000,75000)}
def main():
    p=argparse.ArgumentParser();p.add_argument('--role',choices=RANGES,required=True)
    p.add_argument('--pairs',type=int,required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--layout',default='default',choices=['default','wide','offset'])
    p.add_argument('--lighting',default='normal',choices=['normal','dim','bright']);p.add_argument('--output',required=True)
    a=p.parse_args();lo,hi=RANGES[a.role]
    if a.pairs<1 or a.seed<lo or a.seed+a.pairs>hi:p.error(f"Expected role-exclusive seeds in [{lo},{hi})")
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError(out)
    scene=SceneSpec(layout=a.layout,lighting=a.lighting)
    data=dict(schema='cf-plan-v1',role=a.role,scene=scene.metadata(),fixtures=[])
    for seed in range(a.seed,a.seed+a.pairs):
        row=make_pair(seed,scene.actual());data['fixtures'].append(row)
        if (seed-a.seed+1)%10==0 or seed==a.seed+a.pairs-1:print(f"Planned {seed-a.seed+1}/{a.pairs}",flush=True)
    data['plan_sha256']=hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    with out.open('x',encoding='utf-8') as f:json.dump(data,f,indent=2,allow_nan=False)
    print(f"Saved {out}",flush=True)
if __name__=='__main__':main()
