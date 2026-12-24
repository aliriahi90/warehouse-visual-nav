"""Frozen-checkpoint held-out stress evaluation. Geometry is evaluation only."""
from pathlib import Path
import numpy as np
from warehouse_nav.counterfactual.stress_plan import validate_plan
from warehouse_nav.counterfactual.geometry import signed_clearance,integrate,MARGIN
from warehouse_nav.rl.cf20c import (FROZEN_KEYS,MODES,matched_checkpoints,OBJECTIVES,TRAIN_SEEDS)
from warehouse_nav.rl.cf20 import compose_chunk
from warehouse_nav.rl.ppo13_common import read_json,sha256

PROTOCOL='cf21a_frozen_stress_eval_v1'
NEAR_MARGIN=.10

def validate_inputs(a):
    from scripts.audit_cf21a_camera import AUDIT_PROTOCOL
    from scripts.audit_cf21a_motion import PROTOCOL as MOTION_PROTOCOL,ACTIONS,STEPS,REPEATS
    plan=read_json(a.plan);specs=validate_plan(plan)
    seeds=[m['seed'] for m in plan['missions']]
    d=read_json(a.development_summary)
    if not d['complete'] or not d['training_verified'] or d['seeds']!=[42,43,44] or d['protocol']!='cf20d_multiseed_summary_v1':
        raise ValueError('Require verified Phase20D summary')
    meta={k:d['settings'][k] for k in FROZEN_KEYS}
    if meta['objective_grid']!=OBJECTIVES:raise ValueError('Objective grid mismatch')
    ph=sha256(a.plan);cam=read_json(a.camera_audit);motion=read_json(a.motion_audit)
    if (cam['protocol']!=AUDIT_PROTOCOL or not cam['complete'] or not cam['gate_pass'] or cam['plan_sha256']!=ph
        or cam['mission_seeds']!=seeds or cam['cohort']!=plan['cohort']):raise ValueError('Camera gate mismatch')
    if (motion['protocol']!=MOTION_PROTOCOL or not motion['complete'] or not motion['gate_pass'] or motion['plan_sha256']!=ph
        or motion['cohort']!=plan['cohort'] or motion['actions']!=ACTIONS or motion['steps']!=STEPS or motion['repeats']!=REPEATS):raise ValueError('Motion gate mismatch')
    # The development report is checkpoint provenance, not a stress-scene claim.
    if (sha256(a.flow_checkpoint)!=meta['flow_sha256']
        or sha256(Path(a.risk_dir)/'interaction_cf.pt')!=meta['risk_sha256']
        or any(sha256(Path(a.repair_dir)/f'{k}.pt')!=v for k,v in meta['repair_sha256'].items())
        or sha256(Path(a.risk_dir)/'plan.json')!=meta['repair_metadata']['phase17c_plan_sha256']):
        raise ValueError('Frozen base files differ')
    meta.update(cohort=plan['cohort'],mission_seeds=seeds,plan_sha256=ph,
                development_summary_sha256=sha256(a.development_summary),
                camera_audit_sha256=sha256(a.camera_audit),motion_audit_sha256=sha256(a.motion_audit),
                training_seed=a.training_seed,training_mission_seeds=TRAIN_SEEDS)
    entries=matched_checkpoints(a.model_root,meta)
    checks=d['per_seed'][str(a.training_seed)]['training']
    for mode,(path,r) in entries.items():
        t=r['metadata'];c=checks[mode]
        if t['seed']!=a.training_seed or r['actual_steps']!=8192 or any(r[k]!=c[k] for k in ('checkpoint_sha256','final_policy_sha256','actual_steps')) or t['initial_policy_sha256']!=c['initial_policy_sha256'] or sha256(path.parent/'complete.json')!=c['complete_json_sha256']:
            raise ValueError('Training provenance mismatch: '+mode)
    return plan,specs,meta,entries

def episode_geometry(trajectory,obstacles):
    p=np.asarray(trajectory,float);clear=signed_clearance(p[:,:2],obstacles)
    if not np.isfinite(clear).all():raise ValueError('Invalid trajectory')
    # Sampled at control ticks; not measured physical clearance.
    return dict(near_proxy=bool(clear.min()<NEAR_MARGIN),proxy_penetration=bool(clear.min()<0),
                fraction_below_10cm=float(np.mean(clear[1:]<NEAR_MARGIN)),min_proxy_clearance_m=float(clear.min()))

def add_geometric_labels(row,obstacles):
    """Hypothetical acceleration-limited proposals, not executed physical actions."""
    for v in row['arms'].values():
        chunk=compose_chunk(row['base_chunk'],v['residual'])
        path=integrate(row['pose'],row['state'][2:],chunk)
        c=float(signed_clearance(path[:,:2],obstacles).min())
        v.update(analytic_clearance_m=c,analytic_hazard=bool(c<MARGIN))
    return row

def geometry_summary(rows):
    out={}
    for m in ('base',*MODES):
        a=[r['arms'][m] for r in rows];haz=[v for v in a if v['analytic_hazard']]
        out[m]=dict(proposals=len(a),hazardous=len(haz),hazard_fraction=len(haz)/len(a) if a else None,
                    mean_analytic_clearance_m=float(np.mean([v['analytic_clearance_m'] for v in a])) if a else None,
                    mean_risk_hazard=float(np.mean([v['risk'] for v in haz])) if haz else None,
                    mean_risk_nonhazard=float(np.mean([v['risk'] for v in a if not v['analytic_hazard']])) if len(haz)<len(a) else None)
    return out
