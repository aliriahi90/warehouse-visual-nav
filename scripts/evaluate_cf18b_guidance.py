"""Matched offline guided-flow comparison on existing development cohorts only."""
import argparse,json,math
from pathlib import Path
import numpy as np
from scripts.evaluate_cf18_flow_candidates import sha256
from scripts.evaluate_cf17_diagnostics import binary_metrics
from warehouse_nav.counterfactual.geometry import labels
from warehouse_nav.counterfactual.flow_rerank import progress_for_actions,rank_index,oracle_index
from warehouse_nav.counterfactual.flow_guidance import brake_bank

CRITICS=('bce','directional_cf','interaction_cf')
BANKS=('unguided','brake_mix','posthoc_caei','guided_bce','guided_directional','guided_caei')
SELECTORS={
 'unguided_bce':('unguided','bce'),'unguided_directional':('unguided','directional_cf'),
 'unguided_caei':('unguided','interaction_cf'),'brake_mix_caei':('brake_mix','interaction_cf'),
 'posthoc_caei':('posthoc_caei','interaction_cf'),'guided_bce':('guided_bce','bce'),
 'guided_directional':('guided_directional','directional_cf'),'guided_caei':('guided_caei','interaction_cf'),
}

def summarize(rows):
    if not rows:raise ValueError('Empty cohort')
    result=dict(observations=len(rows),fixtures=len({r['seed'] for r in rows}),banks={},selectors={})
    for name in BANKS:
        br=[r['banks'][name] for r in rows];risk=np.array([b['risk'] for b in br],bool)
        certain=np.array([b['certain'] for b in br],bool);p=np.array([b['progress'] for b in br])
        a=np.array([b['actions'] for b in br]);ok=certain&(~risk)
        result['banks'][name]=dict(reliable_feasible_coverage=float(ok.any(1).mean()),
             moving_feasible_coverage_005=float((ok&(p>.05)).any(1).mean()),
             moving_feasible_coverage_025=float((ok&(p>.25)).any(1).mean()),
             all_hazard=float(risk.all(1).mean()),candidate_hazard=float(risk.mean()),
             candidate_uncertain=float((~certain).mean()),mean_progress=float(p.mean()),
             mean_bank_rms_deviation=float(np.mean([b['rms_from_base'] for b in br])),
             max_candidate_rms_deviation=float(max(b['max_candidate_rms_from_base'] for b in br)),
             reverse_fraction=float((a[...,0]<0).mean()),
             mean_abs_forward_command=float(np.abs(a[...,0]).mean()),
             critics={c:binary_metrics(risk[certain],np.array([b['scores'][c] for b in br])[certain]) for c in CRITICS})
    for name,(bank,critic) in SELECTORS.items():
        br=[r['banks'][bank] for r in rows];idx=[r['selection'][name] for r in rows]
        rr=np.array([b['risk'][i] for b,i in zip(br,idx)],bool)
        cc=np.array([b['certain'][i] for b,i in zip(br,idx)],bool)
        pp=np.array([b['progress'][i] for b,i in zip(br,idx)])
        aa=np.array([b['actions'][i] for b,i in zip(br,idx)])
        predicted=np.array([b['scores'][critic][i] for b,i in zip(br,idx)])
        result['selectors'][name]=dict(analytic_risk=float(rr.mean()),uncertain=float((~cc).mean()),
            reliable_feasible=float((cc&(~rr)).mean()),reliable_hazard=float((cc&rr).mean()),
            progress=float(pp.mean()),moving_reliable_feasible_025=float((cc&(~rr)&(pp>.25)).mean()),
            mean_predicted_risk=float(predicted.mean()),
            near_stop_command_fraction=float((np.abs(aa[...,0]).mean(1)<=.05).mean()))
    return result

def main():
    import h5py,torch
    from warehouse_nav.models.policy import Policy
    from warehouse_nav.counterfactual.risk import RiskNet
    from warehouse_nav.counterfactual.flow_guidance import CachedCritic,flow_trace,guided_flow,optimize_endpoint
    ap=argparse.ArgumentParser()
    ap.add_argument('--flow-checkpoint',required=True);ap.add_argument('--risk-dir',required=True)
    ap.add_argument('--data',required=True);ap.add_argument('--reference',required=True,help='Full Phase18A JSON')
    ap.add_argument('--output',required=True);ap.add_argument('--device',default='cuda:0')
    ap.add_argument('--strength',type=float,default=1.);ap.add_argument('--radius',type=float,default=.30)
    ap.add_argument('--limit',type=int)
    a=ap.parse_args()
    if not np.isfinite([a.strength,a.radius]).all() or a.strength<=0 or a.radius<=0 or (a.limit is not None and a.limit<1):
        ap.error('Positive finite strength/radius and limit required')
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    compact_path=out.with_name(out.stem+'_summary.json')
    if out.exists() or compact_path.exists():raise FileExistsError('Choose fresh output and summary paths')
    ref=json.loads(Path(a.reference).read_text())
    if ref['protocol']!='cf18a_frozen_flow_dev_v1' or ref['smoke'] or ref['cohort'] not in ('hard','shift'):
        raise ValueError('Expected complete Phase18A full development reference')
    if sha256(a.flow_checkpoint)!=ref['flow_sha256'] or sha256(a.data)!=ref['data_sha256']:
        raise ValueError('Flow or HDF5 hash differs from reference')
    k=int(ref['samples']);steps=int(ref['flow_steps']);noise_seed=int(ref['noise_seed']);weight=float(ref['risk_weight'])
    if k<4 or k%2 or steps<2:raise ValueError('Even candidate count >=4 and >=2 Euler steps required')
    ck=torch.load(a.flow_checkpoint,map_location='cpu',weights_only=True);cfg=ck['config']
    if cfg!=ref['flow_config'] or cfg['backbone']!='dinov2' or cfg['head']!='flow' or cfg['horizon']!=10 or cfg.get('history',1)!=1:
        raise ValueError('Wrong single-frame frozen flow policy')
    policy=Policy(**cfg);policy.load_state_dict(ck['model']);policy.to(a.device).eval().requires_grad_(False);del ck
    models={};meta=None
    for name in CRITICS:
        path=Path(a.risk_dir)/f'{name}.pt'
        if sha256(path)!=ref['risk_sha256'][name]:raise ValueError(f'Critic hash differs: {name}')
        ck=torch.load(path,map_location='cpu',weights_only=True)
        if ck['method']!=name:raise ValueError('Wrong critic')
        if meta is None:meta=ck['metadata']
        elif ck['metadata']!=meta:raise ValueError('Unmatched critic metadata')
        m=RiskNet();m.load_state_dict(ck['model']);models[name]=m.to(a.device).eval().requires_grad_(False)
    lookup={(r['seed'],r['view']):r for r in ref['rows']}
    if len(lookup)!=len(ref['rows']):raise ValueError('Duplicate reference rows')
    rows=[];max_ref_error=0.;max_cache_error=0.
    with h5py.File(a.data,'r') as f:
        if f.attrs['schema']!='cf-render-v1' or f.attrs['role']!='val' or not f.attrs['complete']:
            raise ValueError('Expected complete dev-only data')
        keys=sorted(key for key in f if key.startswith('pair_'))
        seeds=[int(f[key].attrs['seed']) for key in keys]
        if len(keys)<.8*int(f.attrs['requested']) or len(seeds)!=len(set(seeds)):
            raise ValueError('Visibility gate failed')
        if set(lookup)!=set((seed,v) for seed in seeds for v in range(3)):
            raise ValueError('Reference fixture identities differ')
        scene=json.loads(f.attrs['scene']);obstacles=scene['actual_obstacles']
        if a.limit is not None:keys=keys[:a.limit]
        for i,key in enumerate(keys,1):
            g=f[key];seed=int(g.attrs['seed'])
            rgb=torch.from_numpy(g['rgb'][...]).to(a.device)
            depth=torch.from_numpy(g['depth'][...]).to(a.device)
            state=g['state'][...];s=torch.from_numpy(np.repeat(state[None],3,axis=0)).to(a.device)
            noise=torch.from_numpy(np.random.default_rng([noise_seed,seed]).standard_normal((k,10,2)).astype(np.float32)).to(a.device)
            with torch.no_grad():context=policy.context(rgb,depth,s)
            cc,trace=flow_trace(policy,context,noise[None].expand(3,-1,-1,-1).clone(),steps)
            base=trace[-1].clamp(-1,1)
            bank_np=base.cpu().numpy()
            saved=np.array([lookup[(seed,v)]['actions'] for v in range(3)])
            err=float(np.max(np.abs(bank_np-saved)));max_ref_error=max(max_ref_error,err)
            if err>1e-3:raise ValueError(f'Unguided reference differs at seed {seed}: {err}')
            caches={name:CachedCritic(m,rgb,depth,s) for name,m in models.items()}
            with torch.no_grad():
                for name,m in models.items():
                    original=m(rgb,depth,s,base).sigmoid()
                    ce=float((original-caches[name].scores(base)).abs().max().item())
                    max_cache_error=max(max_cache_error,ce)
                    if ce>1e-4:raise ValueError(f'Cached critic mismatch: {name} {ce}')
            all_banks={'unguided':base,
                'brake_mix':torch.from_numpy(np.stack([brake_bank(b) for b in bank_np])).to(a.device),
                'posthoc_caei':optimize_endpoint(base,caches['interaction_cf'],steps-math.ceil(steps*.5),a.strength,a.radius,steps)}
            for name,model in [('guided_bce','bce'),('guided_directional','directional_cf'),('guided_caei','interaction_cf')]:
                all_banks[name]=guided_flow(policy,cc,trace,caches[model],a.strength,a.radius,.5)
            arrays={name:bank.detach().cpu().numpy() for name,bank in all_banks.items()}
            predicted={name:{c:cache.scores(bank).detach().cpu().numpy() for c,cache in caches.items()} for name,bank in all_banks.items()}
            for v in range(3):
                # Choose using only the learned scores and observation-state progress.
                p={name:progress_for_actions(state,bank[v]) for name,bank in arrays.items()}
                sel={name:rank_index(p[bank],predicted[bank][c][v],weight) for name,(bank,c) in SELECTORS.items()}
                # Oracle geometry used for evaluation only after all selections.
                boxes=json.loads(g.attrs['boxes']);obs=list(obstacles)+([] if boxes[v] is None else [boxes[v]])
                bank_results={}
                for name,bank in arrays.items():
                    label=labels(g['pose'][...],g['velocity'][...],g['goal'][...],bank[v],obs)
                    if not np.allclose(p[name],label['progress'],atol=1e-4,rtol=1e-4):raise ValueError('Progress convention mismatch')
                    bank_results[name]=dict(actions=bank[v].tolist(),risk=label['risk'].tolist(),
                      certain=label['certain'].tolist(),clearance=label['clearance'].tolist(),progress=p[name].tolist(),
                      rms_from_base=float(np.sqrt(np.mean((bank[v]-bank_np[v])**2))),
                      max_candidate_rms_from_base=float(np.sqrt(np.mean((bank[v]-bank_np[v])**2,axis=(1,2))).max()),
                      scores={c:predicted[name][c][v].tolist() for c in CRITICS})
                rows.append(dict(seed=seed,view=v,banks=bank_results,selection=sel))
            if i%5==0 or i==len(keys):print(f'Fixture {i}/{len(keys)} seed={seed}',flush=True)
    report=dict(protocol='cf18b_guidance_dev_v1',cohort=ref['cohort'],smoke=a.limit is not None,
                flow_sha256=ref['flow_sha256'],data_sha256=ref['data_sha256'],risk_sha256={c:ref['risk_sha256'][c] for c in CRITICS},
                samples=k,flow_steps=steps,noise_seed=noise_seed,risk_weight=weight,
                strength=a.strength,radius=a.radius,guidance_start=.5,max_unguided_reference_error=max_ref_error,
                max_cached_critic_error=max_cache_error,summary=summarize(rows),
                by_view={str(i):summarize([r for r in rows if r['view']==i]) for i in range(3)},rows=rows)
    print(json.dumps(report['summary'],indent=2),flush=True)
    with out.open('x',encoding='utf8') as f:json.dump(report,f,indent=2,allow_nan=False)
    compact={k:v for k,v in report.items() if k!='rows'}
    compact['paired_observations']=[]
    for row in rows:
        cov={}
        for name,b in row['banks'].items():
            ok=np.asarray(b['certain'],bool)&(~np.asarray(b['risk'],bool))
            cov[name]=dict(reliable_feasible=bool(ok.any()),
                moving_feasible_025=bool((ok&(np.asarray(b['progress'])>.25)).any()))
        selections={}
        for name,(bank,critic) in SELECTORS.items():
            b=row['banks'][bank];idx=row['selection'][name]
            selections[name]=dict(risk=int(b['risk'][idx]),certain=int(b['certain'][idx]),
                progress=b['progress'][idx],predicted_risk=b['scores'][critic][idx])
        compact['paired_observations'].append(dict(seed=row['seed'],view=row['view'],banks=cov,selection=selections))
    with compact_path.open('x',encoding='utf8') as f:json.dump(compact,f,indent=2,allow_nan=False)
    print(f'Saved {out} and {compact_path}',flush=True)
if __name__=='__main__':main()
