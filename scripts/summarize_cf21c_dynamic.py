"""Verify full dynamic report coverage, actor traces and matched episode metrics."""
import argparse
from pathlib import Path
from collections import Counter
import numpy as np
from warehouse_nav.rl.cf20 import aggregate,PARAMETERS
from warehouse_nav.rl.cf20c import FROZEN_KEYS,MODES
from warehouse_nav.rl.cf21a_breakaway import BREAKAWAY_PARAMETERS
from warehouse_nav.counterfactual.dynamic_stress import (PROTOCOL,COHORTS,TYPES,DEPTH_PARAMETERS,TRACK_ERROR_MAX,GATE_PROTOCOL,
    validate_plan,track_for,trajectory_metrics,gate_metrics)
from warehouse_nav.rl.ppo13_common import read_json,sha256,atomic_json
from scripts.summarize_cf20d_multiseed import equal,require,stats,paired_episode,PAIRS
from scripts.evaluate_cf21c_dynamic import summarize_dynamic
ARMS=('base',*MODES)

def main():
    p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,required=True);p.add_argument('--development-summary',required=True)
    p.add_argument('--pilot',action='store_true');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    d=read_json(a.development_summary);dh=sha256(a.development_summary)
    require(d['complete'] and d['training_verified'] and d['seeds']==[42,43,44],'Invalid Phase20D summary')
    prefix='cf21c_pilot' if a.pilot else 'cf21c_dynamic';seeds=[42] if a.pilot else [42,43,44];cohorts=['default_bright'] if a.pilot else COHORTS
    report_hashes={};blocks={}
    for c in cohorts:
        path=a.runs/f'{prefix}_{c}_plan.json';plan=read_json(path);spec=validate_plan(plan)
        require(plan['pilot']==a.pilot and plan['cohort']==c,'Plan mode mismatch')
        gp=a.runs/f'{prefix}_{c}_gate.json';g=read_json(gp)
        require(g['protocol']==GATE_PROTOCOL and g['complete'] and g['gate_pass'] and g['plan_sha256']==sha256(path) and g['cohort']==c and g['max_nonterminal_actor_tracking_error_m']<=TRACK_ERROR_MAX,'Gate mismatch')
        gm=gate_metrics(g['actor_trace'],g['force_trace'],g['camera_checks'],g['robot_drive_m'])
        require(gm['gate_pass'] and max(g['drive_forces'])<=100 and all(equal(g[k],v) for k,v in gm.items()),'Invalid gate metrics')
        missions={m['seed']:m for m in plan['missions']};per={}
        for seed in seeds:
            pth=a.runs/f'{prefix}_{c}_s{seed}.json';v=read_json(pth);m=v['settings'];rows=v['episodes']
            report_hashes[pth.name]=sha256(pth)
            require(v['protocol']==PROTOCOL and v['complete'] and m['cohort']==c and m['training_seed']==seed and m['pilot']==a.pilot and m['condition']=='dynamic_traffic','Wrong report')
            require(m['scene']==plan['scene'] and m['plan_sha256']==sha256(path) and m['gate_sha256']==sha256(gp) and m['development_summary_sha256']==dh and m['mission_seeds']==list(missions),'Wrong plan or audit')
            require(all(equal(m[k],d['settings'][k]) for k in FROZEN_KEYS) and m['depth_parameters']==DEPTH_PARAMETERS and m['breakaway_parameters']==BREAKAWAY_PARAMETERS,'Frozen config mismatch')
            require(m['actor_model']==g['actor_model'] and set(m['model_checkpoints'])==set(MODES),'Actor or model mismatch')
            for mode,x in m['model_checkpoints'].items():
                t=d['per_seed'][str(seed)]['training'][mode]
                require(all(x[k]==t[k] for k in ('checkpoint_sha256','initial_policy_sha256','final_policy_sha256','actual_steps')),'Checkpoint mismatch')
            require(len(rows)==len(missions)*5 and {(e['seed'],e['method']) for e in rows}=={(s,b) for s in missions for b in ARMS},'Missing/duplicate trials')
            for e in rows:
                q=missions[e['seed']];r=e['decisions'];n=e['steps']
                require(0<n<=PARAMETERS['max_steps'] and n==len(r)==len(e['force_trace'])==len(e['trajectory'])-1==len(e['actor_trace'])-1,'Incomplete physical trace')
                require(e['requested_start']==q['start'] and e['goal']==q['goal'] and e['traffic_type']==q['traffic_type'],'Mission mismatch')
                require(e['outcome'] in ('success','collision','timeout') and r[-1]['outcome']==e['outcome'] and (max(e['force_trace'])>100)==(e['outcome']=='collision'),'Contact/outcome mismatch')
                require(equal(max(e['force_trace']),e['peak_base_contact_force_n']) and e['max_nonterminal_actor_tracking_error_m']<=TRACK_ERROR_MAX,'Actor tracking or force mismatch')
                require(equal(aggregate(r),{k:e[k] for k in aggregate(r)}) and equal(e['total_intervention_fraction'],float(np.mean([x['guard_intervened'] or x['takeover'] or x['no_route'] or x['breakaway_active'] for x in r]))),'Episode aggregate mismatch')
                tm=trajectory_metrics(e['trajectory'],e['actor_trace'],spec.actual(),track_for(q))
                require(all(equal(e[k],v) for k,v in tm.items()),'Actor/robot geometry mismatch')
                require(tm['max_nonterminal_actor_xy_tracking_error_m']<=TRACK_ERROR_MAX+1e-6,'Measured XY track mismatch')
            require(equal(v['summary'],summarize_dynamic(rows)),'Summary mismatch')
            per[str(seed)]=dict(summary=v['summary'],by_traffic_type={t:summarize_dynamic([e for e in rows if e['traffic_type']==t]) for t in TYPES},paired={f'{x}-minus-{y}':paired_episode(rows,x,y) for x,y in PAIRS})
        metrics=('success_rate','collision_rate','mean_success_sim_seconds','mean_success_path_efficiency','mean_min_dynamic_proxy_clearance_m',
                 'mean_dynamic_near_proxy','mean_dynamic_proxy_penetration','mean_total_intervention_fraction','mean_breakaway_fraction')
        pooled={m:{k:stats([x['summary'][m][k] for x in per.values()]) for k in metrics} for m in ARMS}
        for m in ARMS:pooled[m]['outcomes']=dict(sum((Counter(x['summary'][m]['counts']) for x in per.values()),Counter()))
        blocks[c]=dict(per_seed=per,summary=pooled)
    a.output.parent.mkdir(parents=True,exist_ok=True);atomic_json(a.output,dict(protocol='cf21c_dynamic_summary_v1',complete=True,pilot=a.pilot,report_sha256=report_hashes,cohorts=blocks,
        note='Three policy seeds when full; same frozen single-frame risk head; one moving scripted rigid cube; finite depth memory; actor truth used solely for audit. Dynamic clearance is sampled disc-to-AABB proxy, not measured contact.'))
    print('Saved',a.output)
if __name__=='__main__':main()
