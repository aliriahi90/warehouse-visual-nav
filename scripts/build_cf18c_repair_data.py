"""Create training-only paired action repair targets from actual frozen flow proposals."""
import argparse,json
from pathlib import Path
import numpy as np
from scripts.evaluate_cf18_flow_candidates import sha256
from warehouse_nav.counterfactual.repair_targets import construct_targets

def main():
    import torch,h5py
    from warehouse_nav.models.policy import Policy
    from warehouse_nav.counterfactual.flow_guidance import flow_trace
    p=argparse.ArgumentParser()
    p.add_argument('--flow-checkpoint',required=True);p.add_argument('--phase17c-plan',required=True)
    p.add_argument('--train-original',required=True);p.add_argument('--train-hard',required=True)
    p.add_argument('--output',required=True);p.add_argument('--device',default='cuda:0')
    a=p.parse_args();out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError(out)
    meta=json.loads(Path(a.phase17c_plan).read_text())
    ck=torch.load(a.flow_checkpoint,map_location='cpu',weights_only=True);cfg=ck['config']
    if cfg['backbone']!='dinov2' or cfg['head']!='flow' or cfg['horizon']!=10 or cfg.get('history',1)!=1:
        raise ValueError('Expected single-frame DINOv2 flow')
    model=Policy(**cfg);model.load_state_dict(ck['model']);model.to(a.device).eval().requires_grad_(False)
    del ck
    count=0;total_valid=0;total_risky=0;total_repaired=0
    with h5py.File(out,'x') as dst:
        dst.attrs.update(schema='cf-repair-v1',complete=False,flow_sha256=sha256(a.flow_checkpoint),
          phase17c_plan_sha256=sha256(a.phase17c_plan),flow_config=json.dumps(cfg),shared_candidates=8,
          noise_seed=18100,flow_steps=8,target_distance_weight=.25)
        seen=set()
        for name,path in [('train_original',a.train_original),('train_hard',a.train_hard)]:
            expected=meta['datasets'][name]
            if sha256(path)!=expected['sha256']:raise ValueError(f'{name} hash mismatch')
            with h5py.File(path,'r') as src,torch.no_grad():
                keys=sorted(k for k in src if k.startswith('pair_'))
                seeds=[int(src[k].attrs['seed']) for k in keys]
                if src.attrs['role']!='train' or not src.attrs['complete'] or set(seeds)!=set(expected['seeds']) or len(seeds)!=len(set(seeds)) or set(seeds)&seen:
                    raise ValueError('Train data split/integrity mismatch')
                seen.update(seeds);obs=json.loads(src.attrs['scene'])['actual_obstacles']
                for key in keys:
                    g=src[key];seed=int(g.attrs['seed'])
                    rgb,depth,state=[g[k][...] for k in ('rgb','depth','state')]
                    s=torch.from_numpy(np.repeat(state[None],3,axis=0)).to(a.device)
                    context=model.context(torch.from_numpy(rgb).to(a.device),torch.from_numpy(depth).to(a.device),s)
                    noise=torch.from_numpy(np.random.default_rng([18100,seed]).standard_normal((16,10,2)).astype(np.float32)).to(a.device)
                    _,trace=flow_trace(model,context,noise[None].expand(3,-1,-1,-1).clone(),8)
                    base=trace[-1].clamp(-1,1).cpu().numpy()
                    # Shared nominal proposals across all interventions; remaining half
                    # are view-specific actual flow proposals.
                    proposals=base.copy();proposals[:,:8]=base[0,:8]
                    boxes=json.loads(g.attrs['boxes']);targets=[]
                    for v in range(3):
                        obstacles=list(obs)+([] if boxes[v] is None else [boxes[v]])
                        targets.append(construct_targets(g['pose'][...],g['velocity'][...],g['goal'][...],
                            proposals[v],g['actions'][...],obstacles))
                    sub=dst.create_group(key);sub.attrs['seed']=seed
                    for field,arr in [('rgb',rgb),('depth',depth),('state',state),('source',proposals),
                                      *[(k,np.stack([x[k] for x in targets])) for k in targets[0]]]:
                        sub.create_dataset(field,data=arr,compression='lzf')
                    valid=np.stack([x['valid'] for x in targets]).astype(bool)
                    risk=np.stack([x['source_risk'] for x in targets]).astype(bool)
                    certain=np.stack([x['source_certain'] for x in targets]).astype(bool)
                    total_valid+=int(valid.sum());total_risky+=int((risk|~certain).sum())
                    total_repaired+=int((valid&(risk|~certain)).sum())
                    count+=1
                    if count%20==0:print(f'Fixtures {count}; valid {total_valid}; repair supervision {total_repaired}/{total_risky}',flush=True)
            dst.attrs[name+'_sha256']=expected['sha256']
        dst.attrs.update(complete=True,fixtures=count,valid_targets=total_valid,nonreliable_sources=total_risky,repaired=total_repaired)
    print(json.dumps(dict(fixtures=count,valid_targets=total_valid,nonreliable_sources=total_risky,repaired=total_repaired),indent=2))
    print(f'Saved {out}')
if __name__=='__main__':main()
