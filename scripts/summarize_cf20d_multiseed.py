"""Offline Phase20D report and training provenance audit; no simulator/GPU."""
import argparse
import math
from collections import Counter
from pathlib import Path
import numpy as np
from warehouse_nav.rl.cf20 import aggregate
from warehouse_nav.rl.cf20c import (MODES, OBJECTIVES, TRAIN_SEEDS, FROZEN_KEYS,
    PROTOCOL, matched_checkpoints, apply_objective)
from warehouse_nav.rl.ppo13_common import atomic_json,read_json,sha256
from scripts.evaluate_cf20c_ppo import summarize
from scripts.audit_cf20c_fixed_state import summarize_fixed,AUDIT_PROTOCOL

ARMS=('base',*MODES)
HARD=list(range(81000,81006))
DIAG=list(range(83100,83106))
CONDITIONS=('clean','clutter')
PAIRS=(('counterfactual','absolute'),('counterfactual','standard'),
       ('counterfactual_strong','counterfactual'),('counterfactual_strong','absolute'),
       ('counterfactual_strong','standard'))
METRICS=('success_rate','collision_rate','mean_success_sim_seconds',
    'mean_success_path_efficiency','mean_min_proxy_clearance_m',
    'episode_mean_guard_fraction','episode_mean_takeover_fraction',
    'episode_mean_mean_excess_logit','episode_mean_mean_modified_risk')

def equal(a,b):
    if isinstance(a,dict) and isinstance(b,dict):
        return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,list) and isinstance(b,list):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    if isinstance(a,float) or isinstance(b,float):
        return isinstance(a,(int,float)) and isinstance(b,(int,float)) and math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-11)
    return a==b

def require(ok,msg):
    if not ok:raise ValueError(msg)

def stats(values):
    v=[float(x) for x in values if x is not None]
    require(np.isfinite(v).all(),'Nonfinite statistic')
    return dict(n=len(v),mean=float(np.mean(v)) if v else None,
                sample_sd=float(np.std(v,ddof=1)) if len(v)>1 else None)

def paired_episode(rows,first,second):
    rr={(e['seed'],e['method']):e for e in rows}
    obs=[]
    for mission in sorted({e['seed'] for e in rows}):
        a,b=rr[(mission,first)],rr[(mission,second)]
        d=dict(seed=mission,
               success_delta=int(a['outcome']=='success')-int(b['outcome']=='success'),
               collision_delta=int(a['outcome']=='collision')-int(b['outcome']=='collision'),
               time_delta_s=a['sim_seconds']-b['sim_seconds'] if a['outcome']==b['outcome']=='success' else None)
        for k in ('takeover_fraction','guard_fraction','min_proxy_clearance_m','mean_excess_logit','mean_modified_risk'):
            d[k+'_delta']=a[k]-b[k] if a[k] is not None and b[k] is not None else None
        obs.append(d)
    return dict(pairs=len(obs),per_mission=obs,
                mean={k:stats([r[k] for r in obs])['mean'] for k in obs[0] if k!='seed'})

def validate_eval(d,seed,condition):
    m=d['settings']; rows=d['episodes']
    require(d['protocol']==PROTOCOL and d['complete'] and not d['smoke'],'Incomplete or wrong eval')
    require(m['training_seed']==seed and m['cohort']=='hard' and m['condition']==condition,'Wrong eval setting')
    require(m['mission_seeds']==HARD and m['evaluated_seeds']==HARD and m['training_mission_seeds']==TRAIN_SEEDS,'Wrong mission seeds')
    require(m['objective_grid']==OBJECTIVES and set(m['model_checkpoints'])==set(MODES),'Wrong objective or checkpoint set')
    require(len(rows)==30 and {(r['seed'],r['method']) for r in rows}=={(s,a) for s in HARD for a in ARMS},'Missing/duplicate episodes')
    require(all(r['outcome'] in ('success','collision','timeout') for r in rows),'Unexpected outcome')
    require(all(r['steps']==len(r['decisions'])==r['transitions'] and 0<r['steps']<=350 for r in rows),'Invalid physical tick count')
    for r in rows:require(equal(aggregate(r['decisions']),{k:r[k] for k in aggregate(r['decisions'])}),'Episode decision summary mismatch')
    require(equal(d['summary'],summarize(rows)),'Invalid evaluation summary')
    models=m['model_checkpoints']
    require(all(x['actual_steps']==8192 and x['final_policy_sha256']!=x['initial_policy_sha256'] for x in models.values()),'Untrained or wrong-budget policy')
    require(len({x['initial_policy_sha256'] for x in models.values()})==1,'Initial policy mismatch')
    return m

def validate_fixed(d,meta):
    m=d['settings']
    require(d['complete'] and d['protocol']==AUDIT_PROTOCOL,'Incomplete fixed audit')
    require(m['mission_seeds']==DIAG and m['cohort']=='hard' and m['condition']=='clutter' and m['stride']==5,'Wrong diagnostic plan')
    for k in (*FROZEN_KEYS,'train_plan_sha256','training_mission_seeds','audit_plan_sha256','camera_audit_sha256','motion_audit_sha256'):
        require(equal(m[k],meta[k]),'Audit metadata mismatch: '+k)
    require(set(m['models'])==set(MODES),'Wrong audit checkpoints')
    for arm,x in m['models'].items():
        for k in ('checkpoint_sha256','final_policy_sha256','actual_steps'):
            require(x[k]==meta['model_checkpoints'][arm][k],'Audit model mismatch')
    e=d['base_episodes'];rows=d['matched_states'];counts=Counter(r['seed'] for r in rows)
    require(len(e)==len(DIAG) and {r['seed'] for r in e}==set(DIAG),'Missing base audit missions')
    require(set(counts)<=set(DIAG) and all(counts[r['seed']]==r['sampled_states'] for r in e),'Audit count mismatch')
    require(all(r['step']%5==0 for r in rows),'Audit stride mismatch')
    s=summarize_fixed(rows)
    require(s['missions_with_states']==6 and equal(s,d['summary']),'Missing audit states or invalid summary')
    pairs={}
    for first,second in PAIRS:
        per={seed:{k:v['arms'][first][k]-v['arms'][second][k] for k in ('excess_logit','logit_delta','risk','progress_delta')}
             for seed,v in s['per_mission'].items()}
        pairs[first+'-minus-'+second]=dict(per_mission=per,mean={k:stats([r[k] for r in per.values()])['mean'] for k in next(iter(per.values()))})
    return dict(states=s['states'],base_outcomes=d['base_outcomes'],arms=s['mission_macro']['arms'],paired=pairs)

def audit_training(root,meta):
    entries=matched_checkpoints(root,meta);out={}
    for mode,(path,r) in entries.items():
        t=r['metadata'];x=meta['model_checkpoints'][mode]
        require(t['seed']==meta['training_seed'] and t['plan_sha256']==meta['train_plan_sha256'],'Training plan/seed mismatch')
        require(t['steps']==8192 and t['n_steps']==128 and t['batch']==64,'Training budget/hyperparameter mismatch')
        for k in ('checkpoint_sha256','final_policy_sha256','actual_steps'):
            require(x[k]==r[k],'Training/eval checkpoint mismatch')
        require(x['initial_policy_sha256']==t['initial_policy_sha256'],'Training/eval initialization mismatch')
        with (path.parent/'transitions.jsonl').open(encoding='utf8') as f:rows=[__import__('json').loads(line) for line in f]
        require(len(rows)==8192,'Wrong transition count')
        for row in rows:
            require(equal(apply_objective(row,mode),{k:row[k] for k in ('reward','absolute_penalty','relative_penalty')}),'Invalid training reward')
        require(equal(aggregate(rows),r['summary']),'Training aggregate mismatch')
        out[mode]=dict(actual_steps=r['actual_steps'],wall_seconds=r['wall_seconds'],summary=r['summary'],
                       complete_json_sha256=sha256(path.parent/'complete.json'),
                       checkpoint_sha256=r['checkpoint_sha256'],initial_policy_sha256=t['initial_policy_sha256'],
                       final_policy_sha256=r['final_policy_sha256'],episode_counts=dict(Counter(e['outcome'] for e in r['episodes'])))
    common=entries[MODES[0]][1]['metadata']
    exclude=('seed','initial_policy_sha256','mode','objective_weights')
    return out,{k:v for k,v in common.items() if k not in exclude}

def run(runs,seeds,reports_only=False):
    blocks={};cross=None;train_common=None;report_hashes={}
    for seed in seeds:
        entry={};metadata=None
        for c in CONDITIONS:
            p=runs/f'cf20c_hard_{c}_s{seed}.json';d=read_json(p);report_hashes[p.name]=sha256(p)
            m=validate_eval(d,seed,c)
            keys=(*FROZEN_KEYS,'plan_sha256','audit_plan_sha256','camera_audit_sha256','motion_audit_sha256','train_plan_sha256')
            signature={k:m[k] for k in keys}
            if cross is None:cross=signature
            require(equal(signature,cross),'Cross-run frozen settings/plan mismatch')
            if metadata is not None:
                require(equal(m['model_checkpoints'],metadata['model_checkpoints']),'Clean/clutter checkpoint mismatch')
            metadata=m
            entry[c]=dict(summary=d['summary'],paired={a+'-minus-'+b:paired_episode(d['episodes'],a,b) for a,b in PAIRS})
        p=runs/f'cf20c_fixed_state_s{seed}.json';d=read_json(p);report_hashes[p.name]=sha256(p)
        entry['fixed']=validate_fixed(d,metadata)
        if not reports_only:
            entry['training'],cfg=audit_training(runs/f'cf20c_dev_s{seed}',metadata)
            if train_common is None:train_common=cfg
            require(equal(cfg,train_common),'Cross-seed training differences beyond initialization/seed')
        blocks[str(seed)]=entry
    def seed_stats(fun):return stats([fun(v) for v in blocks.values()])
    summary={}
    for c in CONDITIONS:
        arms={a:{k:seed_stats(lambda v:v[c]['summary'][a][k]) for k in METRICS} for a in ARMS}
        for a in ARMS:
            arms[a]['outcomes']=dict(sum((Counter(v[c]['summary'][a]['counts']) for v in blocks.values()),Counter()))
        paired={name:{k:seed_stats(lambda v:v[c]['paired'][name]['mean'][k]) for k in blocks[str(seeds[0])][c]['paired'][name]['mean']}
                for name in blocks[str(seeds[0])][c]['paired']}
        summary[c]=dict(arms=arms,paired=paired)
    arms={a:{k:seed_stats(lambda v:v['fixed']['arms'][a][k]) for k in ('excess_logit','logit_delta','risk','progress_delta','positive_delta')}
          for a in ARMS}
    paired={name:{k:seed_stats(lambda v:v['fixed']['paired'][name]['mean'][k]) for k in ('excess_logit','logit_delta','risk','progress_delta')}
            for name in blocks[str(seeds[0])]['fixed']['paired']}
    summary['fixed']=dict(arms=arms,paired=paired)
    return dict(protocol='cf20d_multiseed_summary_v1',complete=True,training_verified=not reports_only,
                seeds=seeds,report_sha256=report_hashes,settings=cross,summary=summary,per_seed=blocks,
                note='Means and sample SD across training seeds of mission-macro means; no tick-level significance. Repeated base runs are descriptive. Time deltas use jointly successful pairs only.')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,required=True)
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    p.add_argument('--reports-only',action='store_true',help='Skip verification of training artifacts; explicitly marked unverified')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();require(len(set(a.seeds))==len(a.seeds),'Duplicate training seeds')
    if a.output.exists():raise FileExistsError(a.output)
    r=run(a.runs,a.seeds,a.reports_only)
    a.output.parent.mkdir(parents=True,exist_ok=True);atomic_json(a.output,r)
    print('Complete:',a.output,'training_verified=',r['training_verified'],'seeds=',r['seeds'])

if __name__=='__main__':main()
