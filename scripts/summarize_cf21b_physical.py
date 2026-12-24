"""Audit raw trial provenance, recompute metrics, and compare the four risk objectives."""
import argparse
from pathlib import Path
import numpy as np
from warehouse_nav.counterfactual.physical_audit import (COHORTS,VIEWS,METHODS,FROZEN_HASHES,N,HORIZON,REPORT_PROTOCOL,validate_plan,
    summarize,reset_ok,physical_metrics,CONTACT_THRESHOLD)
from warehouse_nav.counterfactual.geometry import labels
from warehouse_nav.rl.ppo13_common import read_json,sha256,atomic_json

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,required=True);p.add_argument('--development-summary',required=True)
    p.add_argument('--pilot',action='store_true');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    dev=read_json(a.development_summary);devhash=sha256(a.development_summary)
    if not dev['complete'] or not dev['training_verified'] or dev['protocol']!='cf20d_multiseed_summary_v1':raise ValueError('Invalid Phase20D summary')
    prefix='cf21b_pilot' if a.pilot else 'cf21b_physical'
    cohorts=('default_bright',) if a.pilot else COHORTS
    rows=[];summary={};hashes={};risk_hashes=None
    for c in cohorts:
        path=a.runs/f'{prefix}_{c}_plan.json';plan=read_json(path);spec=validate_plan(plan)
        if plan['pilot']!=a.pilot or plan['cohort']!=c:raise ValueError('Plan mode mismatch')
        fixtures={f['seed']:f for f in plan['fixtures']};local=[]
        for v in VIEWS:
            path2=a.runs/f'{prefix}_{c}_{v}.json';d=read_json(path2);hashes[path2.name]=sha256(path2)
            if (d['protocol']!=REPORT_PROTOCOL or not d['complete'] or d['cohort']!=c or d['view']!=v or
                d['pilot']!=a.pilot or d['plan_sha256']!=sha256(path) or d['scene']!=plan['views'][v] or
                d['development_summary_sha256']!=devhash or d['risk_training_seed']!=42 or
                d['risk_plan_sha256']!=dev['settings']['repair_metadata']['phase17c_plan_sha256'] or
                d['risk_checkpoint_sha256']['interaction_cf']!=dev['settings']['risk_sha256'] or
                d['risk_checkpoint_sha256']!=FROZEN_HASHES or d['horizon']!=HORIZON or d['contact_threshold_n']!=CONTACT_THRESHOLD):
                raise ValueError('Invalid report provenance')
            if risk_hashes is None:risk_hashes=d['risk_checkpoint_sha256']
            if risk_hashes!=d['risk_checkpoint_sha256']:raise ValueError('Risk weights differ across views')
            rr=d['rows'];expected={(s,i) for s in fixtures for i in range(N)}
            if len(rr)!=len(expected) or {(r['seed'],r['candidate']) for r in rr}!=expected:raise ValueError('Missing or duplicate trials')
            for r in rr:
                f=fixtures[r['seed']]
                if r['view']!=v or r['cohort']!=c or r['command']!=f['actions'][r['candidate']] or r['requested_pose']!=f['pose'] or r['goal']!=f['goal'] or set(r['predictions'])!=set(METHODS):
                    raise ValueError('Trial identity mismatch')
                pm=physical_metrics(r['poses'],r['forces'],spec[v].actual())
                if any(not np.isclose(r[k],value,rtol=0,atol=1e-8) for k,value in pm.items()):raise ValueError('Physical metric mismatch')
                if r['poses'][0]!=r['start_pose'] or len(r['measured_velocity'])!=r['steps'] or (not r['unexpected_terminal'] and not r['contact_event'] and r['steps']!=HORIZON):
                    raise ValueError('Incomplete action trace')
                lab=labels(r['start_pose'],r['initial_state'][2:],np.asarray(r['goal']),np.asarray([r['command']]),spec[v].actual())
                if not np.isclose(lab['clearance'][0],r['analytic_clearance_m'],atol=1e-7,rtol=0) or bool(lab['risk'][0])!=r['analytic_hazard'] or bool(lab['certain'][0])!=r['analytic_certain']:raise ValueError('Analytic metric mismatch')
                expected_reset=reset_ok(f['pose'],r['start_pose'],r['initial_state']) and r['initial_contact_force_n']<=CONTACT_THRESHOLD and not r['unexpected_terminal']
                if r['reset_pass']!=expected_reset:raise ValueError('Reset gate mismatch')
                checks=r['camera_checks']
                expected_cam=(all(z['expected_pixels']>=30 and z['match_fraction']<.20 for z in checks.values()) if v=='nominal' else checks[v]['passed'])
                if r['camera_pass']!=expected_cam:raise ValueError('Camera gate mismatch')
                for z in r['predictions'].values():
                    if not np.isfinite(z['logit']) or not np.isclose(z['probability'],1/(1+np.exp(-np.clip(z['logit'],-60,60))),atol=1e-9,rtol=0):raise ValueError('Prediction mismatch')
            local+=rr
        summary[c]=summarize(local);rows+=local
    pooled=summarize(rows)
    gate=all(s['eligible_triplets']>=.8*s['triplets'] for s in summary.values())
    result=dict(protocol='cf21b_physical_summary_v1',complete=True,pilot=a.pilot,gate_pass=bool(gate),
        development_summary_sha256=devhash,risk_checkpoint_sha256=risk_hashes,report_sha256=hashes,
        cohorts=summary,pooled=pooled,
        note='Contact is measured base-link force >100 N during open-loop replay. No event is not a safety certificate. Fixture/scene clusters and one trained risk seed; descriptive metrics, no independent trial assumption.')
    a.output.parent.mkdir(parents=True,exist_ok=True);atomic_json(a.output,result)
    print('Matched gate:',gate,'eligible',pooled['eligible_triplets'],'of',pooled['triplets'],'physical events',pooled['all_contact_events'],flush=True)
    if not gate:raise RuntimeError('Matched pose/depth gate failed. Retain reports; do not interpret matched risk metrics.')
if __name__=='__main__':main()
