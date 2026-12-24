"""Common dynamic observation layer, same frozen learned policies."""
import time
from pathlib import Path
import numpy as np
from warehouse_nav.rl.cf21a_breakaway import BreakawayCore,BREAKAWAY_PARAMETERS
from warehouse_nav.rl.cf20 import features,obstacle_points,camera_from_robot,relative_state,alignment_command
from warehouse_nav.counterfactual.committed_recovery import PARAMETERS as COMMIT_PARAMETERS
from warehouse_nav.counterfactual.dynamic_stress import (validate_plan,track_for,trajectory_metrics,ExpiringDepthRecovery,
    DEPTH_PARAMETERS,PROTOCOL,GATE_PROTOCOL,TRACK_ERROR_MAX)
from warehouse_nav.rl.cf20c import FROZEN_KEYS,matched_checkpoints,OBJECTIVES,TRAIN_SEEDS
from warehouse_nav.rl.ppo13_common import read_json,sha256

class DynamicCore(BreakawayCore):
    def reset(self,mission):
        self.sim.pending_track=track_for(mission)
        return super().reset(mission)
    def prepare(self):
        t=time.perf_counter()
        if not isinstance(self.tracker,ExpiringDepthRecovery):
            self.tracker=ExpiringDepthRecovery(self.spec.planning(),self.mission['path'],self.goal)
        camera=self.sim.camera.data;K=camera.intrinsic_matrices[0].detach().cpu().numpy()
        pos,quat=camera_from_robot(self.sim.robot)
        points=obstacle_points(self.obs['depth'],K,pos,quat,self.pose)
        self.wp,self.rec=self.tracker.update(self.pose,self.step_index,points)
        self.state=relative_state(self.pose,self.wp,self.obs['state'][2:])
        self.valid=self.rec['mode']!='no_route'
        self.takeover=self.supervisor.maybe_release(self.pose,self.wp,self.step_index,self.valid)
        self.override=alignment_command(self.state,self.rec['active']) if self.valid else None
        self.active=bool(self.valid and not self.breakaway.pending and not self.takeover and self.override is None)
        self.selected=self.base.select(self.obs,self.state,self.seed,self.step_index) if self.active else None
        c=self.selected['context'] if self.active else np.zeros(self.base.dim)
        chunk=self.selected['chunk'] if self.active else np.zeros((10,2));risk=self.selected['risk'] if self.active else 0.
        flags=[float(self.active),float(self.rec['active']),float(self.takeover),float(not self.valid),
               float(self.override is not None or self.breakaway.pending),sum(self.supervisor.history)/COMMIT_PARAMETERS['intervention_window']]
        f=features(c,self.state,chunk,risk,flags,self.previous,self.base.dim)
        self.prepare_ms=(time.perf_counter()-t)*1000
        return f
    def episode(self):
        e=super().episode()
        # Dynamic truth enters ONLY after the physical episode has completed.
        e.update(traffic_type=self.mission['traffic_type'],actor_trace=self.sim.actor_trace,force_trace=self.sim.force_trace,
                 actor_model=self.sim.ACTOR_MODEL,max_actor_tracking_error_m=self.sim.max_tracking_error,
                 max_nonterminal_actor_tracking_error_m=self.sim.max_nonterminal_tracking_error,
                 **trajectory_metrics(e['trajectory'],self.sim.actor_trace,self.spec.actual(),track_for(self.mission)))
        return e

def validate_inputs(a):
    plan=read_json(a.plan);spec=validate_plan(plan);seeds=[m['seed'] for m in plan['missions']]
    d=read_json(a.development_summary)
    if not d['complete'] or not d['training_verified'] or d['seeds']!=[42,43,44] or d['protocol']!='cf20d_multiseed_summary_v1':raise ValueError('Require verified Phase20D summary')
    meta={k:d['settings'][k] for k in FROZEN_KEYS}
    if meta['objective_grid']!=OBJECTIVES:raise ValueError('Objective grid mismatch')
    ph=sha256(a.plan);gate=read_json(a.gate)
    if gate['protocol']!=GATE_PROTOCOL or not gate['complete'] or not gate['gate_pass'] or gate['plan_sha256']!=ph or gate['cohort']!=plan['cohort'] or gate['max_nonterminal_actor_tracking_error_m']>TRACK_ERROR_MAX:
        raise ValueError('Require matching valid actor/camera gate')
    if (sha256(a.flow_checkpoint)!=meta['flow_sha256'] or sha256(Path(a.risk_dir)/'interaction_cf.pt')!=meta['risk_sha256']
        or any(sha256(Path(a.repair_dir)/f'{k}.pt')!=v for k,v in meta['repair_sha256'].items())
        or sha256(Path(a.risk_dir)/'plan.json')!=meta['repair_metadata']['phase17c_plan_sha256']):raise ValueError('Frozen base changed')
    meta.update(cohort=plan['cohort'],pilot=plan['pilot'],mission_seeds=seeds,plan_sha256=ph,gate_sha256=sha256(a.gate),
                development_summary_sha256=sha256(a.development_summary),training_seed=a.training_seed,
                training_mission_seeds=TRAIN_SEEDS,breakaway_parameters=BREAKAWAY_PARAMETERS,depth_parameters=DEPTH_PARAMETERS)
    entries=matched_checkpoints(a.model_root,meta);checks=d['per_seed'][str(a.training_seed)]['training']
    for mode,(path,r) in entries.items():
        c=checks[mode];t=r['metadata']
        if t['seed']!=a.training_seed or r['actual_steps']!=8192 or any(r[k]!=c[k] for k in ('checkpoint_sha256','final_policy_sha256','actual_steps')) or t['initial_policy_sha256']!=c['initial_policy_sha256'] or sha256(path.parent/'complete.json')!=c['complete_json_sha256']:raise ValueError('Training provenance mismatch')
    return plan,spec,meta,entries
