"""Compare Phase19F committed recovery with Phase19D or Phase19E development runs."""
import argparse,json
from pathlib import Path
import numpy as np
from scripts.evaluate_cf18_flow_candidates import sha256

def compare(base,rec):
    if base['protocol'] not in ('cf19d_calibrated_recovery_dev_v1','cf19e_execution_guard_dev_v1') or rec['protocol']!='cf19f_committed_recovery_dev_v1':
        raise ValueError('Unexpected protocols')
    if not all(x['complete'] and not x['smoke'] for x in (base,rec)):raise ValueError('Require complete full development reports')
    a,b=base['settings'],rec['settings']
    for k in ('plan_sha256','cohort','condition','mission_seeds','max_steps','flow_sha256','risk_sha256','repair_sha256','samples','flow_steps','repair_steps','risk_weight','noise_seed','control_hz','execute_steps'):
        if a[k]!=b[k]:raise ValueError(f'Unmatched {k}')
    data=[]
    for report in (base,rec):
        s=report['settings'];lookup={(r['seed'],r['method']):r for r in report['episodes']}
        expected={(seed,m) for seed in s['mission_seeds'] for m in s['methods']}
        if len(lookup)!=len(report['episodes']) or set(lookup)!=expected:raise ValueError('Incomplete or duplicate episodes')
        data.append(lookup)
    for k in ('recovery_parameters','methods','camera_audit_sha256','camera_extrinsics'):
        if a[k]!=b[k]:raise ValueError(f'Unmatched execution control {k}')
    if base['protocol']=='cf19e_execution_guard_dev_v1':
        for k in ('motion_audit_sha256','guard_parameters'):
            if a[k]!=b[k]:raise ValueError(f'Unmatched guard control {k}')
    common=sorted(set(a['methods'])&set(b['methods']));delta={};rows=[]
    for m in common:
        x=[data[0][(s,m)] for s in a['mission_seeds']]
        y=[data[1][(s,m)] for s in a['mission_seeds']]
        for old,new in zip(x,y):
            if old['requested_start']!=new['requested_start'] or old['goal']!=new['goal']:raise ValueError('Different start/goal')
            rows.append(dict(seed=old['seed'],method=m,before=old['outcome'],after=new['outcome'],
                             final_distance_before=old['final_distance_m'],final_distance_after=new['final_distance_m'],
                             replans=new['recovery_replans'],no_route_steps=new['no_route_steps'],guard_intervention_fraction=new['guard_intervention_fraction'],guard_brake_steps=new['guard_brake_steps'],guard_predicted_occupied_steps=new['guard_predicted_occupied_steps'],takeover_fraction=new['takeover_fraction'],takeover_activations=new['takeover_activations']))
        delta[m]=dict(success_gained=sum(o['outcome']!='success' and n['outcome']=='success' for o,n in zip(x,y)),
            success_lost=sum(o['outcome']=='success' and n['outcome']!='success' for o,n in zip(x,y)),
            collision_avoided=sum(o['outcome']=='collision' and n['outcome']!='collision' for o,n in zip(x,y)),
            collision_introduced=sum(o['outcome']!='collision' and n['outcome']=='collision' for o,n in zip(x,y)),
            mean_final_distance_change_m=float(np.mean([n['final_distance_m']-o['final_distance_m'] for o,n in zip(x,y)])))
    return dict(cohort=a['cohort'],condition=a['condition'],mission_count=len(a['mission_seeds']),
        baseline_protocol=base['protocol'],baseline=base['summary'],committed=rec['summary'],matched_improvement=delta,paired_outcomes=rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--baseline',required=True);p.add_argument('--recovery',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError(out)
    result=compare(json.loads(Path(a.baseline).read_text()),json.loads(Path(a.recovery).read_text()))
    result.update(baseline_sha256=sha256(a.baseline),recovery_sha256=sha256(a.recovery))
    with out.open('x',encoding='utf8') as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':main()
