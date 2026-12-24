"""Phase21A v2 benchmark only: common breakaway recovery, frozen policies."""
import time
from pathlib import Path
import numpy as np
from warehouse_nav.counterfactual.breakaway import Breakaway,PARAMETERS as BREAKAWAY_PARAMETERS
from warehouse_nav.counterfactual.committed_recovery import PARAMETERS as COMMIT_PARAMETERS
from warehouse_nav.counterfactual.execution_guard import guard_action
from warehouse_nav.counterfactual.geometry import signed_clearance
from warehouse_nav.rl.cf20 import NavCore,features,compose_chunk,reward_parts,obstacle_points,camera_from_robot,relative_state,alignment_command
from warehouse_nav.counterfactual.stress_plan import validate_plan
from warehouse_nav.rl.cf20c import FROZEN_KEYS,matched_checkpoints,OBJECTIVES,TRAIN_SEEDS
from warehouse_nav.rl.ppo13_common import read_json,sha256


class BreakawayCore(NavCore):
    def reset(self,mission):
        self.breakaway=Breakaway()
        return super().reset(mission)
    def prepare(self):
        t=time.perf_counter()
        points=None
        if self.step_index%5==0:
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
        flags=[float(self.active),float(self.rec['active']),float(self.takeover),float(not self.valid),float(self.override is not None or self.breakaway.pending),sum(self.supervisor.history)/COMMIT_PARAMETERS['intervention_window']]
        f=features(c,self.state,chunk,risk,flags,self.previous,self.base.dim)
        self.prepare_ms=(time.perf_counter()-t)*1000
        return f

    def step(self,residual):
        t=time.perf_counter();z=np.asarray(residual,np.float32)
        if z.shape!=(2,) or not np.isfinite(z).all():raise ValueError('Invalid PPO residual')
        z=np.clip(z,-1,1);bl=ml=None;proposal=None;base_action=None
        prime=self.breakaway.pending
        actual_takeover=bool(self.takeover and not prime)
        if prime:
            if self.active:raise RuntimeError('PPO active during breakaway')
            cmd,reason,safe=self.breakaway.command(self.tracker.grid,self.pose,self.state[2:],self.valid)
            guard=dict(reason=reason,predicted_grid_clear=safe,intervened=True)
            source='shared_breakaway'
        elif self.takeover:
            cmd,guard=self.supervisor.command(self.tracker,self.pose,self.state[2:],self.wp,self.valid)
            guard.update(proposed_action=None,intervened=True);source='shared_committed_recovery' if self.valid else 'no_route_stop'
        else:
            if not self.valid:proposal=np.zeros(2,np.float32);source='no_route_stop'
            elif self.override is not None:proposal=self.override;source='shared_heading_alignment'
            else:
                chunk=compose_chunk(self.selected['chunk'],z)
                base_action=self.selected['chunk'][0].tolist();proposal=chunk[0].copy()
                bl,ml=self.base.paired_logits(self.selected,chunk);source='learned'
            cmd,guard=guard_action(self.tracker.grid,self.pose,self.state,proposal,self.valid)
            self.supervisor.observe(guard['reason'],self.pose,self.step_index)
        intervened=bool(guard['intervened'] or actual_takeover or not self.valid or prime)
        latency=self.prepare_ms+(time.perf_counter()-t)*1000
        obs,raw,done,trunc,info=self.sim.step(cmd)
        parts=reward_parts(raw,self.mode,self.active,ml,bl,z,intervened)
        new=np.asarray(info['pose']).copy()
        trig=False if prime else self.breakaway.observe(cmd,self.pose,new,self.valid)
        self.length+=float(np.linalg.norm(new[:2]-self.pose[:2]));self.pose=new
        self.trajectory.append(new.tolist());self.peak=max(self.peak,float(info['contact_force']))
        self.min_clearance=min(self.min_clearance,float(signed_clearance(new[None,:2],self.sim.obstacles)[0]))
        out=('collision' if info['collision'] else 'success') if done else ('timeout' if trunc else 'running')
        row=dict(seed=self.seed,step=self.step_index,outcome=out,policy_active=self.active,source=source,
            guard_intervened=bool(guard['intervened'] and not actual_takeover and not prime),takeover=actual_takeover,no_route=not self.valid,
            predicted_grid_clear=guard['predicted_grid_clear'],guard_reason=guard['reason'],base_action=base_action,
            residual=z.tolist() if self.active else None,proposal=None if proposal is None else np.asarray(proposal).tolist(),command=np.asarray(cmd).tolist(),
            selected_index=self.selected['index'] if self.active else None,controller_ms=float(latency),
            breakaway_active=prime,breakaway_trigger=trig,breakaway_blocked=bool(prime and guard['reason']=='breakaway_blocked'),**parts)
        self.rows.append(row);self.previous=np.asarray(cmd,np.float32);self.obs=obs;self.step_index+=1
        f=np.zeros(self.dim,np.float32) if done else self.prepare()
        return f,parts['reward'],bool(done),bool(trunc),row
    def episode(self):
        e=super().episode()
        e.update(breakaway_fraction=float(np.mean([r['breakaway_active'] for r in self.rows])),
                 breakaway_triggers=self.breakaway.triggers,breakaway_completed=self.breakaway.completed,
                 breakaway_blocked=self.breakaway.blocked,
                 total_intervention_fraction=float(np.mean([r['guard_intervened'] or r['takeover'] or r['no_route'] or r['breakaway_active'] for r in self.rows])))
        return e


PROTOCOL='cf21a_breakaway_stress_eval_v2'

def validate_inputs(a):
    from scripts.audit_cf21a_camera import AUDIT_PROTOCOL
    from scripts.audit_cf21a_breakaway_motion import PROTOCOL as MOTION_PROTOCOL,ACTIONS,STEPS,REPEATS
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
        or motion['breakaway_parameters']!=BREAKAWAY_PARAMETERS or motion['cohort']!=plan['cohort'] or motion['actions']!=ACTIONS or motion['steps']!=STEPS or motion['repeats']!=REPEATS):raise ValueError('Motion gate mismatch')
    expected_trials={(seed,rep,name) for seed in (seeds[0],seeds[-1]) for rep in range(REPEATS) for name in ACTIONS}
    rows=motion['rows']
    if len(rows)!=len(expected_trials) or {(r['seed'],r['repeat'],r['command']) for r in rows}!=expected_trials or not all(r['passed'] for r in rows):
        raise ValueError('Incomplete reactive motion gate')
    if motion['counts']!={k:dict(passed=4,trials=4) for k in ACTIONS}:raise ValueError('Unexpected motion audit counts')
    # The development report is checkpoint provenance, not a stress-scene claim.
    if (sha256(a.flow_checkpoint)!=meta['flow_sha256']
        or sha256(Path(a.risk_dir)/'interaction_cf.pt')!=meta['risk_sha256']
        or any(sha256(Path(a.repair_dir)/f'{k}.pt')!=v for k,v in meta['repair_sha256'].items())
        or sha256(Path(a.risk_dir)/'plan.json')!=meta['repair_metadata']['phase17c_plan_sha256']):
        raise ValueError('Frozen base files differ')
    meta.update(cohort=plan['cohort'],mission_seeds=seeds,plan_sha256=ph,
                development_summary_sha256=sha256(a.development_summary),
                camera_audit_sha256=sha256(a.camera_audit),motion_audit_sha256=sha256(a.motion_audit),
                breakaway_parameters=BREAKAWAY_PARAMETERS,training_seed=a.training_seed,training_mission_seeds=TRAIN_SEEDS)
    entries=matched_checkpoints(a.model_root,meta)
    checks=d['per_seed'][str(a.training_seed)]['training']
    for mode,(path,r) in entries.items():
        t=r['metadata'];c=checks[mode]
        if t['seed']!=a.training_seed or r['actual_steps']!=8192 or any(r[k]!=c[k] for k in ('checkpoint_sha256','final_policy_sha256','actual_steps')) or t['initial_policy_sha256']!=c['initial_policy_sha256'] or sha256(path.parent/'complete.json')!=c['complete_json_sha256']:
            raise ValueError('Training provenance mismatch: '+mode)
    return plan,specs,meta,entries

