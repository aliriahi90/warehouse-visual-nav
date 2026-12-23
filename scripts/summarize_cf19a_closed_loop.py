"""Strict paired comparison of complete clean/clutter reports."""
import argparse,json
from pathlib import Path
import numpy as np
from warehouse_nav.counterfactual.closed_loop_plan import PROTOCOL
from scripts.evaluate_cf19a_closed_loop import summarize
from scripts.evaluate_cf18_flow_candidates import sha256

def compare(clean,clutter):
    for report,condition in [(clean,'clean'),(clutter,'clutter')]:
        if report['protocol']!=PROTOCOL or not report['complete'] or report['settings']['condition']!=condition:
            raise ValueError('Expected completed matching condition report')
    a=clean['settings'];b=clutter['settings']
    for k in a:
        if k not in ('condition','scene') and a[k]!=b[k]:raise ValueError(f'Mismatched {k}')
    if clean['smoke']!=clutter['smoke']:raise ValueError('Mismatched smoke status')
    expected={(s,m) for s in a['mission_seeds'] for m in a['methods']}
    maps=[{(r['seed'],r['method']):r for r in x['episodes']} for x in (clean,clutter)]
    for report,x in zip((clean,clutter),maps):
        if set(x)!=expected or len(report['episodes'])!=len(expected):raise ValueError('Unmatched episodes')
    for key in expected:
        x,y=maps[0][key],maps[1][key]
        if x['requested_start']!=y['requested_start'] or x['goal']!=y['goal']:raise ValueError('Requested mission mismatch')
        if np.linalg.norm(np.asarray(x['actual_start'][:2])-y['actual_start'][:2])>.15:raise ValueError('Reset mismatch')
    metrics={'clean':summarize(clean['episodes']),'clutter':summarize(clutter['episodes'])}
    delta={}
    for m in a['methods']:
        x,y=metrics['clean'][m],metrics['clutter'][m]
        delta[m]={k:y[k]-x[k] for k in ('success_rate','collision_rate','timeout_rate','mean_final_distance_m','mean_goal_progress_m','mean_sim_seconds')}
    vs={}
    if 'paired_bridge' in a['methods']:
        for m in a['methods']:
            if m=='paired_bridge':continue
            aa=[maps[1][(s,'paired_bridge')] for s in a['mission_seeds']];bb=[maps[1][(s,m)] for s in a['mission_seeds']]
            vs[m]=dict(success_gain=sum(x['outcome']=='success' and y['outcome']!='success' for x,y in zip(aa,bb)),
                success_loss=sum(x['outcome']!='success' and y['outcome']=='success' for x,y in zip(aa,bb)),
                collision_avoided=sum(x['outcome']!='collision' and y['outcome']=='collision' for x,y in zip(aa,bb)),
                collision_introduced=sum(x['outcome']=='collision' and y['outcome']!='collision' for x,y in zip(aa,bb)),
                mean_final_distance_difference_m=float(np.mean([x['final_distance_m']-y['final_distance_m'] for x,y in zip(aa,bb)])))
    return dict(cohort=a['cohort'],smoke=clean['smoke'],mission_count=len(a['mission_seeds']),
                summary=metrics,clutter_minus_clean=delta,paired_bridge_vs_controls_clutter=vs,
                outcomes=[dict(seed=s,method=m,clean=maps[0][(s,m)]['outcome'],clutter=maps[1][(s,m)]['outcome']) for s,m in sorted(expected)])
def main():
    p=argparse.ArgumentParser();p.add_argument('--clean',required=True);p.add_argument('--clutter',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError(out)
    r=compare(json.loads(Path(a.clean).read_text()),json.loads(Path(a.clutter).read_text()))
    r.update(clean_sha256=sha256(a.clean),clutter_sha256=sha256(a.clutter))
    with out.open('x',encoding='utf8') as f:json.dump(r,f,indent=2,allow_nan=False)
    print(json.dumps(r,indent=2,allow_nan=False))
if __name__=='__main__':main()
