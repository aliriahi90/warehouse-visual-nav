"""Fixed-budget offline repair evaluation using exact Phase18B banks."""
import argparse,json
from pathlib import Path
import numpy as np
from scripts.evaluate_cf18_flow_candidates import sha256
from warehouse_nav.counterfactual.geometry import labels
from warehouse_nav.counterfactual.flow_rerank import progress_for_actions,rank_index

OLD={'unguided_caei':'unguided','brake_mix_caei':'brake_mix','posthoc_caei':'posthoc_caei','guided_caei':'guided_caei'}

def observation(bank,idx):
    c=np.asarray(bank['certain'],bool);r=np.asarray(bank['risk'],bool)
    p=np.asarray(bank['progress']);a=np.asarray(bank['actions']);ok=c&~r
    return dict(reliable_feasible_coverage=bool(ok.any()),
        moving_feasible_coverage_025=bool((ok&(p>.25)).any()),
        analytic_risk=bool(r[idx]),uncertain=bool(not c[idx]),reliable_feasible=bool(ok[idx]),
        moving_reliable_feasible_025=bool(ok[idx] and p[idx]>.25),
        progress=float(p[idx]),near_stop_command_fraction=bool(np.abs(a[idx,:,0]).mean()<=.05),
        reverse_fraction=float((a[idx,:,0]<0).mean()),
        mean_predicted_risk=float(bank['scores']['interaction_cf'][idx]))

def summarize(rows):
    if not rows:raise ValueError('Empty report')
    return dict(observations=len(rows),fixtures=len({r['seed'] for r in rows}),
        methods={m:{k:float(np.mean([r['methods'][m][k] for r in rows])) for k in y}
                 for m,y in rows[0]['methods'].items()})

def main():
    import h5py,torch
    from warehouse_nav.counterfactual.risk import RiskNet
    from warehouse_nav.counterfactual.repair_model import RepairNet,METHODS
    p=argparse.ArgumentParser()
    p.add_argument('--data',required=True);p.add_argument('--reference',required=True)
    p.add_argument('--risk-dir',required=True);p.add_argument('--repair-dir',required=True)
    p.add_argument('--output',required=True);p.add_argument('--device',default='cuda:0');p.add_argument('--limit',type=int)
    a=p.parse_args()
    if a.limit is not None and a.limit<1:p.error('Positive limit required')
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError(out)
    ref=json.loads(Path(a.reference).read_text())
    if ref['protocol']!='cf18b_guidance_dev_v1' or ref['smoke'] or ref['cohort'] not in ('hard','shift') or ref['samples']!=16 or ref['flow_steps']!=8:
        raise ValueError('Require full Phase18B development reference, 16 samples, 8 steps')
    if sha256(a.data)!=ref['data_sha256']:raise ValueError('HDF5 hash mismatch')
    risk_path=Path(a.risk_dir)/'interaction_cf.pt'
    if sha256(risk_path)!=ref['risk_sha256']['interaction_cf']:raise ValueError('Risk checkpoint hash mismatch')
    ck=torch.load(risk_path,map_location='cpu',weights_only=True)
    if ck['method']!='interaction_cf':raise ValueError('Wrong critic')
    risk=RiskNet();risk.load_state_dict(ck['model']);risk.to(a.device).eval().requires_grad_(False)
    risk_meta=ck['metadata'];del ck
    models={};hashes={};meta=None
    for method in METHODS:
        path=Path(a.repair_dir)/f'{method}.pt';hashes[method]=sha256(path)
        ck=torch.load(path,map_location='cpu',weights_only=True)
        if ck['method']!=method or ck['epoch']!=ck['metadata']['epochs']:raise ValueError('Wrong final checkpoint')
        if meta is None:meta=ck['metadata']
        elif meta!=ck['metadata']:raise ValueError('Repair training protocol mismatch')
        model=RepairNet();model.load_state_dict(ck['model']);models[method]=model.to(a.device).eval().requires_grad_(False)
    if meta['flow_sha256']!=ref['flow_sha256'] or meta['phase17c_plan_sha256']!=sha256(Path(a.risk_dir)/'plan.json'):
        raise ValueError('Repair data provenance mismatch')
    lookup={(r['seed'],r['view']):r for r in ref['rows']}
    if len(lookup)!=len(ref['rows']):raise ValueError('Duplicate reference rows')
    rows=[];weight=float(ref['risk_weight'])
    with h5py.File(a.data,'r') as f,torch.no_grad():
        if f.attrs['schema']!='cf-render-v1' or f.attrs['role']!='val' or not f.attrs['complete']:
            raise ValueError('Require complete development split')
        keys=sorted(k for k in f if k.startswith('pair_'));seeds=[int(f[k].attrs['seed']) for k in keys]
        train_seeds=set(risk_meta['datasets']['train_original']['seeds'])|set(risk_meta['datasets']['train_hard']['seeds'])
        if set(seeds)&train_seeds or len(seeds)!=len(set(seeds)) or len(keys)<.8*int(f.attrs['requested']):
            raise ValueError('Split or visibility gate failed')
        if set(lookup)!=set((seed,v) for seed in seeds for v in range(3)):raise ValueError('Reference identities mismatch')
        if a.limit is not None:keys=keys[:a.limit]
        background=json.loads(f.attrs['scene'])['actual_obstacles']
        for i,key in enumerate(keys,1):
            g=f[key];seed=int(g.attrs['seed'])
            rgb=torch.from_numpy(g['rgb'][...]).to(a.device);depth=torch.from_numpy(g['depth'][...]).to(a.device)
            state=g['state'][...];s=torch.from_numpy(np.repeat(state[None],3,axis=0)).to(a.device)
            base=np.asarray([lookup[(seed,v)]['banks']['unguided']['actions'] for v in range(3)],np.float32)
            if base.shape!=(3,16,10,2):raise ValueError('Wrong reference bank shape')
            source=torch.from_numpy(base[:,:8].copy()).to(a.device)
            banks={m:torch.cat([source,model.repair(rgb,depth,s,source,m)],1) for m,model in models.items()}
            scores={m:risk(rgb,depth,s,b).sigmoid().cpu().numpy() for m,b in banks.items()}
            arrays={m:b.cpu().numpy() for m,b in banks.items()}
            # Select without oracle geometry.
            for v in range(3):
                prior=lookup[(seed,v)]
                result={m:observation(prior['banks'][b],prior['selection'][m]) for m,b in OLD.items()}
                p={m:progress_for_actions(state,b[v]) for m,b in arrays.items()}
                selection={m:rank_index(p[m],scores[m][v],weight) for m in METHODS}
                boxes=json.loads(g.attrs['boxes']);obs=list(background)+([] if boxes[v] is None else [boxes[v]])
                for m,b in arrays.items():
                    label=labels(g['pose'][...],g['velocity'][...],g['goal'][...],b[v],obs)
                    if not np.allclose(p[m],label['progress'],rtol=1e-4,atol=1e-4):raise ValueError('Progress mismatch')
                    bank=dict(actions=b[v],risk=label['risk'],certain=label['certain'],progress=p[m],
                              scores={'interaction_cf':scores[m][v]})
                    result[m]=observation(bank,selection[m])
                rows.append(dict(seed=seed,view=v,methods=result))
            if i%5==0 or i==len(keys):print(f'Fixture {i}/{len(keys)} seed={seed}',flush=True)
    report=dict(protocol='cf18c_repair_dev_v1',cohort=ref['cohort'],smoke=a.limit is not None,
        reference_sha256=sha256(a.reference),flow_sha256=ref['flow_sha256'],data_sha256=ref['data_sha256'],
        risk_sha256=ref['risk_sha256']['interaction_cf'],repair_sha256=hashes,repair_metadata=meta,
        samples=16,repair_steps=4,risk_weight=weight,summary=summarize(rows),
        by_view={str(v):summarize([r for r in rows if r['view']==v]) for v in range(3)},
        paired_observations=rows)
    print(json.dumps(report['summary'],indent=2),flush=True)
    with out.open('x',encoding='utf8') as f:json.dump(report,f,indent=2,allow_nan=False)
    print(f'Saved {out}')
if __name__=='__main__':main()
