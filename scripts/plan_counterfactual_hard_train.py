"""Hard matched training fixtures; disjoint from original train and all dev/test."""
import argparse,hashlib,json
from pathlib import Path
from warehouse_nav.simulation.scene_spec import SceneSpec
from warehouse_nav.counterfactual.hard_fixtures import make_hard_pair

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--pairs',type=int,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--output',required=True)
    a=p.parse_args()
    if a.pairs<1 or a.seed<71500 or a.seed+a.pairs>72300:
        p.error('Reserved hard training seeds [71500,72300)')
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError(out)
    scene=SceneSpec()
    data=dict(schema='cf-plan-v1',role='train',scene=scene.metadata(),
              fixtures=[],protocol='mirrored_bidirectional_train_v1')
    for i,seed in enumerate(range(a.seed,a.seed+a.pairs),1):
        data['fixtures'].append(make_hard_pair(seed,scene.actual()))
        if i%20==0 or i==a.pairs:print(f'Planned {i}/{a.pairs}',flush=True)
    data['plan_sha256']=hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    with out.open('x',encoding='utf8') as f:json.dump(data,f,indent=2,allow_nan=False)
    print(f'Saved {out}',flush=True)
if __name__=='__main__':main()
