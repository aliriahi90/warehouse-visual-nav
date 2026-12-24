"""Offline verification and three-seed summary of held-out static stress reports."""
import argparse
from pathlib import Path
from collections import Counter
from warehouse_nav.counterfactual.stress_plan import COHORTS,PAIRS
from warehouse_nav.rl.cf21a import geometry_summary,episode_geometry
from warehouse_nav.rl.cf21a_breakaway import PROTOCOL,BREAKAWAY_PARAMETERS
import numpy as np
from warehouse_nav.rl.cf20c import MODES,FROZEN_KEYS
from warehouse_nav.rl.ppo13_common import read_json,sha256,atomic_json
from scripts.evaluate_cf21a_breakaway import summarize_stress
from scripts.audit_cf20c_fixed_state import summarize_fixed
from scripts.summarize_cf20d_multiseed import equal,require,stats,paired_episode,PAIRS as COMPARISONS

ARMS=('base',*MODES)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--runs',type=Path,required=True)
    p.add_argument('--development-summary',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    dev=read_json(a.development_summary);dh=sha256(a.development_summary)
    require(dev['complete'] and dev['training_verified'] and dev['seeds']==[42,43,44],'Invalid development verification')
    blocks={};hashes={}
    for c,(_,_,_,start) in COHORTS.items():
        per={};signature=None;expected=list(range(start,start+PAIRS))
        for seed in dev['seeds']:
            path=a.runs/f'cf21a_breakaway_{c}_s{seed}.json';d=read_json(path);hashes[path.name]=sha256(path);m=d['settings']
            require(d['complete'] and d['protocol']==PROTOCOL and m['cohort']==c and m['training_seed']==seed,'Wrong report')
            require(m['mission_seeds']==expected and m['development_summary_sha256']==dh and m['condition']=='clutter','Wrong plan or development summary')
            require(all(equal(m[k],dev['settings'][k]) for k in FROZEN_KEYS),'Frozen config mismatch')
            sig={k:m[k] for k in ('plan_sha256','camera_audit_sha256','motion_audit_sha256','scene','breakaway_parameters')}
            require(m['breakaway_parameters']==BREAKAWAY_PARAMETERS,'Recovery configuration mismatch')
            if signature is None:signature=sig
            require(equal(sig,signature),'Stress settings differ across seeds')
            for mode,x in m['model_checkpoints'].items():
                t=dev['per_seed'][str(seed)]['training'][mode]
                require(all(x[k]==t[k] for k in ('checkpoint_sha256','initial_policy_sha256','final_policy_sha256','actual_steps')),'Checkpoint mismatch')
            rows=d['episodes'];require(len(rows)==PAIRS*5 and {(e['seed'],e['method']) for e in rows}=={(s,m) for s in expected for m in ARMS},'Missing/duplicate episodes')
            for e in rows:
                require(e['steps']==len(e['decisions'])==len(e['trajectory'])-1,'Invalid episode length')
                r=e['decisions']
                require(equal(e['breakaway_fraction'],float(np.mean([x['breakaway_active'] for x in r]))) and e['breakaway_triggers']==sum(x['breakaway_trigger'] for x in r) and e['breakaway_blocked']==sum(x['breakaway_blocked'] for x in r),'Recovery counts mismatch')
                require(equal(e['total_intervention_fraction'],float(np.mean([x['guard_intervened'] or x['takeover'] or x['no_route'] or x['breakaway_active'] for x in r]))),'Intervention fraction mismatch')
                require(all(not x['policy_active'] for x in r if x['breakaway_active']),'Policy active during recovery')
                require(equal(episode_geometry(e['trajectory'],m['scene']['actual_obstacles']),{k:e[k] for k in ('near_proxy','proxy_penetration','fraction_below_10cm','min_proxy_clearance_m')}),'Invalid geometry summary')
            require(equal(d['summary'],summarize_stress(rows)),'Invalid summary')
            require(equal(d['matched_summary'],summarize_fixed(d['matched_states'])) and equal(d['geometry_summary'],geometry_summary(d['matched_states'])),'Invalid paired audit summary')
            per[str(seed)]=dict(summary=d['summary'],matched_summary=d['matched_summary'],geometry_summary=d['geometry_summary'],
                    paired={f'{x}-minus-{y}':paired_episode(rows,x,y) for x,y in COMPARISONS})
        metrics=('success_rate','collision_rate','mean_success_sim_seconds','mean_success_path_efficiency',
                 'mean_min_proxy_clearance_m','near_proxy_rate','proxy_penetration_rate','mean_peak_contact_force_n',
                 'episode_mean_guard_fraction','episode_mean_takeover_fraction','episode_mean_mean_excess_logit',
                 'episode_mean_breakaway_fraction','mean_breakaway_triggers','mean_breakaway_completed','mean_breakaway_blocked',
                 'episode_mean_total_intervention_fraction')
        summary={m:{k:stats([v['summary'][m][k] for v in per.values()]) for k in metrics} for m in ARMS}
        for m in ARMS:summary[m]['outcomes']=dict(sum((Counter(v['summary'][m]['counts']) for v in per.values()),Counter()))
        blocks[c]=dict(per_seed=per,summary=summary)
    a.output.parent.mkdir(parents=True,exist_ok=True);atomic_json(a.output,dict(protocol='cf21a_breakaway_stress_summary_v2',complete=True,report_sha256=hashes,cohorts=blocks,
        note='Seed-macro means/SD; geometric proxies are not contact outcomes; matched hypothetical action chunks are never executed.'))
    print('Saved',a.output)
if __name__=='__main__':main()
