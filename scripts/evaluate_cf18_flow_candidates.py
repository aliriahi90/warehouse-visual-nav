"""Offline matched frozen-flow candidate scoring on CF development RGB-D data.

Scores use only current RGB-D, state, candidate trajectory and local progress.
Ground-truth geometry is loaded separately and used strictly after candidate
sampling and selection. Not a closed-loop experiment. No model parameters
updated or held-out test scenes accessed.
"""
import argparse,hashlib,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from warehouse_nav.counterfactual.flow_rerank import progress_for_actions,first_action_medoid,rank_index,oracle_index
from warehouse_nav.counterfactual.geometry import labels,HORIZON
from scripts.evaluate_cf17_diagnostics import binary_metrics

METHODS=('bce','nominal_cf','directional_cf','interaction_cf')
def sha256(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def selected_metrics(rows,name):
    valid=[r for r in rows if r['selection'][name] is not None]
    n=len(valid)
    if not n:return dict(n=0,coverage=0.)
    risk=np.array([r['risk'][r['selection'][name]] for r in valid],bool)
    certain=np.array([r['certain'][r['selection'][name]] for r in valid],bool)
    prog=np.array([r['progress'][r['selection'][name]] for r in valid])
    return dict(n=n,coverage=n/len(rows),analytic_risk=float(risk.mean()),
                uncertain=float((~certain).mean()),
                reliable_feasible=float((certain&(~risk)).mean()),
                reliable_hazard=float((certain&risk).mean()),progress=float(prog.mean()),
                nonpositive_progress=float((prog<=0).mean()))

def summarize_rows(rows,names):
    if not rows:raise ValueError('Empty cohort')
    r=np.asarray([x['risk'] for x in rows],bool);c=np.asarray([x['certain'] for x in rows],bool)
    p=np.asarray([x['progress'] for x in rows],float)
    feasible=c&(~r)
    result=dict(observations=len(rows),fixtures=len({x['seed'] for x in rows}),
                labels=int(r.size),certain=int(c.sum()),hazardous_certain=int((r&c).sum()),
                feasible_candidate_coverage=float(feasible.any(1).mean()),
                moving_feasible_candidate_coverage=float((feasible&(p>.05)).any(1).mean()),
                all_candidates_reverse_command_fraction=float(np.mean([x['reverse_fraction'] for x in rows])),
                methods={name:selected_metrics(rows,name) for name in names},critics={})
    for name in METHODS:
        scores=np.asarray([x['predicted_risk'][name] for x in rows])
        result['critics'][name]=binary_metrics(r[c],scores[c])
    return result

def main():
    import h5py,torch
    from warehouse_nav.models.policy import Policy
    from warehouse_nav.counterfactual.risk import RiskNet
    ap=argparse.ArgumentParser()
    ap.add_argument('--flow-checkpoint',required=True)
    ap.add_argument('--risk-dir',required=True)
    ap.add_argument('--data',required=True)
    ap.add_argument('--cohort',choices=['hard','shift'],required=True)
    ap.add_argument('--output',required=True)
    ap.add_argument('--device',default='cuda:0')
    ap.add_argument('--samples',type=int,default=16)
    ap.add_argument('--flow-steps',type=int,default=8)
    ap.add_argument('--noise-seed',type=int,default=18042)
    ap.add_argument('--risk-weight',type=float,default=2.)
    ap.add_argument('--limit',type=int,default=None,help='Smoke only; never substitutes for full cohort')
    a=ap.parse_args()
    if not (2<=a.samples<=64 and a.flow_steps>0 and a.risk_weight>=0 and np.isfinite(a.risk_weight)
            and a.noise_seed>=0 and (a.limit is None or a.limit>0)):ap.error('Invalid settings')
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError(out)
    ck=torch.load(a.flow_checkpoint,map_location='cpu',weights_only=True)
    cfg=ck['config']
    if cfg['backbone']!='dinov2' or cfg['head']!='flow' or cfg['horizon']!=HORIZON or cfg.get('history',1)!=1:
        raise ValueError('Use single-frame DINOv2 flow checkpoint, horizon 10 (Phase 11); no fabricated histories')
    policy=Policy(**cfg);policy.load_state_dict(ck['model']);policy.to(a.device).eval();del ck
    critics={};hashes={};meta=None
    for name in METHODS:
        path=Path(a.risk_dir)/f'{name}.pt'
        ck=torch.load(path,map_location='cpu',weights_only=True)
        if ck['method']!=name:raise ValueError(f'Wrong critic: {path}')
        if meta is None:meta=ck['metadata']
        elif ck['metadata']!=meta:raise ValueError('Expected same Phase 17C matched-run metadata')
        model=RiskNet();model.load_state_dict(ck['model']);critics[name]=model.to(a.device).eval()
        hashes[name]=sha256(path)
    rows=[]
    names=['flow_first','flow_medoid','flow_progress',*METHODS,'oracle_if_feasible']
    with h5py.File(a.data,'r') as f, torch.inference_mode():
        if f.attrs['schema']!='cf-render-v1' or f.attrs['role']!='val' or not f.attrs['complete']:
            raise ValueError('Expected completed development cohort; not a final test')
        keys=sorted(k for k in f if k.startswith('pair_'))
        all_seeds=[int(f[k].attrs['seed']) for k in keys]
        if len(keys)<.8*int(f.attrs['requested']) or len(all_seeds)!=len(set(all_seeds)):
            raise ValueError('Visibility/seed gate failed')
        expected=meta['datasets']['val_hard' if a.cohort=='hard' else 'eval_shift']
        data_sha=sha256(a.data)
        if data_sha!=expected['sha256'] or set(all_seeds)!=set(expected['seeds']) or str(f.attrs['plan_sha256'])!=expected['plan']:
            raise ValueError('Dataset != original matched Phase 17C development cohort')
        scene=json.loads(f.attrs['scene']);obstacles=scene['actual_obstacles']
        if a.limit is not None:keys=keys[:a.limit]
        for i,key in enumerate(keys,1):
            g=f[key];seed=int(g.attrs['seed'])
            rgb=torch.from_numpy(g['rgb'][...]).to(a.device)
            depth=torch.from_numpy(g['depth'][...]).to(a.device)
            state=g['state'][...]
            s=torch.from_numpy(np.repeat(state[None],3,axis=0)).to(a.device)
            # Common initial noise for the three counterfactual views and all methods.
            noise=np.random.default_rng([a.noise_seed,seed]).standard_normal((a.samples,HORIZON,2)).astype(np.float32)
            context=policy.context(rgb,depth,s)
            b,t,d=context.shape
            cc=context[:,None].expand(b,a.samples,t,d).reshape(b*a.samples,t,d)
            x=torch.from_numpy(noise).to(a.device).repeat(b,1,1)
            for j in range(a.flow_steps):
                x=x+policy.decode(cc,x,cc.new_full((b*a.samples,),j/a.flow_steps))/a.flow_steps
            if not torch.isfinite(x).all():raise RuntimeError(f'Nonfinite flow samples at fixture {seed}')
            actions=x.clamp(-1,1).reshape(b,a.samples,HORIZON,2)
            banks=actions.cpu().numpy()
            scores={name:model(rgb,depth,s,actions).sigmoid().cpu().numpy() for name,model in critics.items()}
            if any(not np.isfinite(p).all() or p.shape!=(3,a.samples) for p in scores.values()):
                raise RuntimeError('Bad critic scores')
            for v in range(3):
                bank=banks[v];p=progress_for_actions(state,bank)
                selection=dict(flow_first=0,flow_medoid=first_action_medoid(bank),flow_progress=int(np.argmax(p)))
                pred={name:scores[name][v].tolist() for name in METHODS}
                for name in METHODS:selection[name]=rank_index(p,scores[name][v],a.risk_weight)
                # Only now use privileged obstacle geometry to label proposals and oracle.
                boxes=json.loads(g.attrs['boxes']);obs=list(obstacles)+([] if boxes[v] is None else [boxes[v]])
                lab=labels(g['pose'][...],g['velocity'][...],g['goal'][...],bank,obs)
                if not np.allclose(p,lab['progress'],atol=1e-4,rtol=1e-4):
                    raise ValueError(f'Local state/progress convention mismatch at {seed}')
                selection['oracle_if_feasible']=oracle_index(p,lab['risk'],lab['certain'])
                rows.append(dict(seed=seed,view=v,progress=p.tolist(),risk=lab['risk'].tolist(),
                                 certain=lab['certain'].tolist(),clearance=lab['clearance'].tolist(),
                                 reverse_fraction=float((bank[:,:,0]<0).mean()),actions=bank.tolist(),
                                 predicted_risk=pred,selection=selection))
            if i%10==0 or i==len(keys):print(f'Fixture {i}/{len(keys)} seed={seed}',flush=True)
    report=dict(protocol='cf18a_frozen_flow_dev_v1',cohort=a.cohort,smoke=a.limit is not None,
                flow_config=cfg,flow_sha256=sha256(a.flow_checkpoint),data_sha256=data_sha,risk_sha256=hashes,
                risk_training_seed=meta['seed'],samples=a.samples,flow_steps=a.flow_steps,
                noise_seed=a.noise_seed,risk_weight=a.risk_weight,summary=summarize_rows(rows,names),
                by_view={str(i):summarize_rows([x for x in rows if x['view']==i],names) for i in range(3)},
                rows=rows)
    print(json.dumps(report['summary'],indent=2),flush=True)
    with out.open('x',encoding='utf8') as f:json.dump(report,f,indent=2,allow_nan=False)
    print(f'Saved {out}',flush=True)
if __name__=='__main__':main()
