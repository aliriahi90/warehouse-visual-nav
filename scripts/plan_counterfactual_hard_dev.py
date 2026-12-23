"""Build development-only challenge plans compatible with the Phase 16 renderer."""
import argparse, hashlib, json
from pathlib import Path
from warehouse_nav.simulation.scene_spec import SceneSpec
from warehouse_nav.counterfactual.hard_fixtures import make_hard_pair

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--pairs',type=int,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--layout',choices=['default','wide','offset'],default='default')
    p.add_argument('--lighting',choices=['normal','dim','bright'],default='normal')
    p.add_argument('--output',required=True)
    a=p.parse_args()
    if a.pairs<1 or a.seed<73400 or a.seed+a.pairs>74000:
        p.error('Reserved hard development range [73400,74000); never use final test seeds')
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError(out)
    scene=SceneSpec(layout=a.layout,lighting=a.lighting)
    data=dict(schema='cf-plan-v1',role='val',scene=scene.metadata(),fixtures=[],protocol='mirrored_bidirectional_dev_v1')
    for i,seed in enumerate(range(a.seed,a.seed+a.pairs),1):
        data['fixtures'].append(make_hard_pair(seed,scene.actual()))
        if i%10==0 or i==a.pairs:print(f'Planned {i}/{a.pairs}',flush=True)
    data['plan_sha256']=hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    with out.open('x',encoding='utf8') as f:json.dump(data,f,indent=2,allow_nan=False)
    print(f'Saved {out}',flush=True)
if __name__=='__main__':main()
