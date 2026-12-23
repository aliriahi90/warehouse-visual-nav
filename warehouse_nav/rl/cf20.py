"""Phase20 residual PPO protocol. Frozen Phase19F geometry, policy and guard.

Three arms differ only in reward: task, absolute risk, absolute + relative
risk on matched base and residual action chunks at the SAME observation.
The critic is frozen; this is reward shaping, not differentiating PPO
through the critic or a causal estimate of contact risk.
"""
import hashlib,time,json
from pathlib import Path
import numpy as np
from warehouse_nav.rl.ppo13_common import sha256,read_json
from warehouse_nav.counterfactual.closed_loop_plan import scenes,PROTOCOL as PLAN_PROTOCOL
from warehouse_nav.counterfactual.closed_loop_policy import SAMPLES,FLOW_STEPS,REPAIR_STEPS,RISK_WEIGHT,NOISE_SEED,REPAIR_METHODS,noise_for
from warehouse_nav.counterfactual.depth_recovery import DepthRecovery,obstacle_points,alignment_command
from warehouse_nav.counterfactual.committed_recovery import CommittedRecovery,PARAMETERS as COMMIT_PARAMETERS
from warehouse_nav.counterfactual.execution_guard import guard_action,PARAMETERS as GUARD_PARAMETERS
from warehouse_nav.counterfactual.camera_calibration import camera_from_robot
from warehouse_nav.data.collection_v3 import relative_state
from warehouse_nav.counterfactual.geometry import signed_clearance
from warehouse_nav.counterfactual.flow_rerank import progress_for_actions,rank_index

PROTOCOL='cf20_matched_residual_ppo_dev_v1'
MODES=('standard','absolute','counterfactual')
BASE='paired_bridge'
PARAMETERS=dict(residual_scale=.2,residual_decay_steps=3.,risk_weight=.5,relative_weight=.02,relative_logit_cap=2.,
                intervention_cost=.05,residual_cost=.01,max_steps=350,control_hz=10,
                architecture=[128,128],log_std_init=-1.5,lr=3e-4,gamma=.99,gae_lambda=.95,n_epochs=5,
                clip_range=.2,ent_coef=0.,vf_coef=.5,max_grad_norm=.5)
FEATURE_EXTRA=4+20+1+6+2 # state, chunk, risk, flags, previous command

def compose_chunk(chunk,residual):
    a=np.asarray(chunk,np.float32);z=np.asarray(residual,np.float32)
    if a.shape!=(10,2) or z.shape!=(2,) or not np.isfinite(a).all() or not np.isfinite(z).all() or np.abs(a).max()>1.00001:raise ValueError('Invalid residual input')
    z=np.clip(z,-1,1)
    decay=np.exp(-np.arange(10,dtype=np.float32)/PARAMETERS['residual_decay_steps'])
    return np.clip(a+PARAMETERS['residual_scale']*decay[:,None]*z,-1,1).astype(np.float32)

def sigmoid(x):
    return float(1/(1+np.exp(-np.clip(float(x),-60,60))))

def reward_parts(raw,mode,active,modified_logit,base_logit,residual,intervened):
    if mode not in MODES:raise ValueError('Unknown reward mode')
    if not np.isfinite(raw):raise ValueError('Invalid reward')
    p0=p1=delta=excess=None
    if active:
        if not np.isfinite([modified_logit,base_logit]).all():raise ValueError('Invalid risk logits')
        p0,p1=sigmoid(base_logit),sigmoid(modified_logit)
        delta=float(modified_logit-base_logit)
        excess=float(np.clip(delta,0,PARAMETERS['relative_logit_cap']))
    absolute=PARAMETERS['risk_weight']*p1 if active and mode!='standard' else 0.
    relative=PARAMETERS['relative_weight']*excess if active and mode=='counterfactual' else 0.
    intervention=PARAMETERS['intervention_cost']*bool(intervened)
    residual_penalty=PARAMETERS['residual_cost']*float(np.square(np.clip(residual,-1,1)).mean()) if active else 0.
    return dict(task_reward=float(raw),absolute_penalty=float(absolute),relative_penalty=float(relative),
                intervention_penalty=float(intervention),residual_penalty=float(residual_penalty),
                reward=float(raw-absolute-relative-intervention-residual_penalty),
                base_risk=p0,modified_risk=p1,logit_delta=delta,excess_logit=excess)

def features(context,state,chunk,base_risk,flags,previous,dim):
    c=np.asarray(context,np.float32).reshape(-1);st=np.asarray(state,np.float32);a=np.asarray(chunk,np.float32)
    if c.shape!=(dim,) or st.shape!=(4,) or a.shape!=(10,2) or len(flags)!=6 or np.asarray(previous).shape!=(2,):raise ValueError('Feature dimensions')
    # Per-sample fixed RMS scaling, identical train and inference; no running-stat leakage.
    c=c/max(float(np.sqrt(np.mean(c.astype(float)**2))),.1)
    x=np.concatenate([c,st/np.array([2,2,1.2,1.5]),a.ravel(),[base_risk],flags,previous]).astype(np.float32)
    if not np.isfinite(x).all():raise ValueError('Invalid observation')
    return np.clip(x,-10,10)

def balanced_missions(missions):
    """Cycle intervention locations as evenly as available pool permits.
    True target box is used ONLY for offline training reset scheduling.
    No target geometry enters policy observations or reward.
    """
    groups={}
    for m in sorted(missions,key=lambda m:m['seed']):
        groups.setdefault(tuple(m['target_box']),[]).append(m)
    order=[]
    while groups:
        for k in sorted(list(groups)):
            order.append(groups[k].pop(0))
            if not groups[k]:del groups[k]
    return order

def plan_info(path):
    plan=read_json(path)
    if plan['protocol']!=PLAN_PROTOCOL or plan['pairs']!=len(plan['missions']) or not plan['missions']:raise ValueError('Bad plan')
    specs=scenes(plan['cohort'])
    for k in specs:
        if json.loads(json.dumps(specs[k].metadata()))!=plan['scenes'][k]:raise ValueError('Scene mismatch')
    seeds=[int(m['seed']) for m in plan['missions']]
    if seeds!=list(range(plan['seed'],plan['seed']+len(seeds))):raise ValueError('Noncontiguous plan')
    return plan,specs,seeds

def validate_inputs(a,training=False):
    from scripts.audit_cf19d_camera import AUDIT_PROTOCOL
    from scripts.audit_cf19e_motion import PROTOCOL as MOTION_PROTOCOL,ACTIONS,STEPS,REPEATS
    plan,specs,seeds=plan_info(a.plan)
    audit_plan,_,audit_seeds=plan_info(a.audit_plan if training else a.plan)
    if training and (plan['cohort']!='hard' or not all(83000<=s<84000 for s in seeds) or set(seeds)&set(audit_seeds)):
        raise ValueError('Train on separate hard seeds 83000–83999')
    if not training and not all(81000<=s<83000 or 90000<=s<100000 for s in seeds):raise ValueError('Evaluation must not use training seeds')
    audit_hash=sha256(a.audit_plan if training else a.plan)
    if audit_plan['cohort']!=plan['cohort']:raise ValueError('Audit scene differs')
    cam=read_json(a.camera_audit);motion=read_json(a.motion_audit)
    if (cam['protocol']!=AUDIT_PROTOCOL or not cam['complete'] or not cam['gate_pass'] or cam['plan_sha256']!=audit_hash
        or cam['mission_seeds']!=audit_seeds or cam['cohort']!=plan['cohort']):raise ValueError('Camera audit mismatch')
    if (motion['protocol']!=MOTION_PROTOCOL or not motion['complete'] or not motion['gate_pass'] or motion['plan_sha256']!=audit_hash
        or motion['cohort']!=plan['cohort'] or motion['actions']!=ACTIONS or motion['steps']!=STEPS or motion['repeats']!=REPEATS):raise ValueError('Motion audit mismatch')
    ref=read_json(a.reference)
    if ref['protocol']!='cf18c_repair_dev_v1' or ref['smoke'] or ref['cohort']!=plan['cohort'] or ref['samples']!=SAMPLES or ref['repair_steps']!=REPAIR_STEPS or ref['risk_weight']!=RISK_WEIGHT:raise ValueError('Reference mismatch')
    risk_path=Path(a.risk_dir)/'interaction_cf.pt'
    hashes=dict(flow_sha256=sha256(a.flow_checkpoint),risk_sha256=sha256(risk_path),
        repair_sha256={m:sha256(Path(a.repair_dir)/f'{m}.pt') for m in REPAIR_METHODS})
    if any(ref[k]!=v for k,v in hashes.items()) or sha256(Path(a.risk_dir)/'plan.json')!=ref['repair_metadata']['phase17c_plan_sha256']:raise ValueError('Frozen model hash mismatch')
    meta=dict(protocol=PROTOCOL,plan_sha256=sha256(a.plan),cohort=plan['cohort'],mission_seeds=seeds,
        audit_plan_sha256=audit_hash,camera_audit_sha256=sha256(a.camera_audit),motion_audit_sha256=sha256(a.motion_audit),
        **hashes,repair_metadata=ref['repair_metadata'],parameters=PARAMETERS,
        guard_parameters=GUARD_PARAMETERS,commit_parameters=COMMIT_PARAMETERS,base=BASE,
        samples=SAMPLES,flow_steps=FLOW_STEPS,repair_steps=REPAIR_STEPS,risk_weight=RISK_WEIGHT,noise_seed=NOISE_SEED)
    return plan,specs,meta

def add_common_args(p):
    p.add_argument('--plan',required=True);p.add_argument('--flow-checkpoint',required=True)
    p.add_argument('--risk-dir',required=True);p.add_argument('--repair-dir',required=True);p.add_argument('--reference',required=True)
    p.add_argument('--camera-audit',required=True);p.add_argument('--motion-audit',required=True)

class FrozenBase:
    def __init__(self,a,meta):
        import torch
        from warehouse_nav.models.policy import Policy
        from warehouse_nav.counterfactual.risk import RiskNet
        from warehouse_nav.counterfactual.repair_model import RepairNet
        self.device=a.device
        ck=torch.load(a.flow_checkpoint,map_location='cpu',weights_only=True);cfg=ck['config']
        if cfg['backbone']!='dinov2' or cfg['head']!='flow' or cfg['horizon']!=10 or cfg.get('history',1)!=1:raise ValueError('Wrong base architecture')
        self.flow=Policy(**cfg);self.flow.load_state_dict(ck['model']);self.flow.to(a.device).eval().requires_grad_(False);del ck
        self.dim=int(cfg.get('d',128))
        ck=torch.load(Path(a.risk_dir)/'interaction_cf.pt',map_location='cpu',weights_only=True)
        used={int(s) for d in ck['metadata']['datasets'].values() for s in d['seeds']}
        if ck['method']!='interaction_cf' or used&set(meta['mission_seeds']):raise ValueError('Risk model or scenario overlap')
        self.risk=RiskNet();self.risk.load_state_dict(ck['model']);self.risk.to(a.device).eval().requires_grad_(False);del ck
        ck=torch.load(Path(a.repair_dir)/'paired_bridge.pt',map_location='cpu',weights_only=True)
        if ck['method']!=BASE or ck['metadata']!=meta['repair_metadata'] or ck['epoch']!=ck['metadata']['epochs']:raise ValueError('Repair mismatch')
        self.repair=RepairNet();self.repair.load_state_dict(ck['model']);self.repair.to(a.device).eval().requires_grad_(False)
        self.checked=False

    def select(self,obs,state,seed,step):
        import torch
        from warehouse_nav.counterfactual.flow_guidance import flow_trace
        with torch.no_grad():
            image=torch.as_tensor(obs['rgb'],device=self.device).unsqueeze(0)
            dep=torch.as_tensor(obs['depth'],device=self.device).unsqueeze(0)
            s=torch.as_tensor(state,device=self.device).unsqueeze(0)
            context=self.flow.context(image,dep,s)
            noise=torch.from_numpy(noise_for(seed,step)).to(self.device)
            _,trace=flow_trace(self.flow,context,noise,FLOW_STEPS)
            src=trace[-1].clamp(-1,1)[:,:8]
            bank=torch.cat([src,self.repair.repair(image,dep,s,src,BASE,REPAIR_STEPS)],dim=1)
            scores=self.risk(image,dep,s,bank).sigmoid()[0].cpu().numpy()
            arr=bank[0].cpu().numpy()
            if arr.shape!=(SAMPLES,10,2) or not np.isfinite(arr).all() or not np.isfinite(scores).all():raise RuntimeError('Invalid bank')
            idx=rank_index(progress_for_actions(state,arr),scores,RISK_WEIGHT)
            chunk=arr[idx].copy();c=context[0,0].cpu().numpy().copy();risk=float(scores[idx])
        if not self.checked:
            # Run the original exact Phase19F selector once as an interface parity gate.
            from warehouse_nav.counterfactual.closed_loop_policy import CandidatePolicy
            old,diag=CandidatePolicy(self.flow,self.risk,{BASE:self.repair},self.device).choose(BASE,obs['rgb'],obs['depth'],state,seed,step)
            np.testing.assert_allclose(old,chunk[0],atol=2e-5,rtol=0)
            if diag['index']!=idx:raise RuntimeError('Frozen selector parity failure')
            self.checked=True
        return dict(context=c,chunk=chunk,risk=risk,tensors=(image,dep,s),index=idx)

    def paired_logits(self,selected,modified):
        import torch
        x=np.stack([selected['chunk'],modified])[None]
        with torch.no_grad():
            logits=self.risk(*selected['tensors'],torch.as_tensor(x,device=self.device))[0].cpu().numpy()
        if logits.shape!=(2,) or not np.isfinite(logits).all():raise RuntimeError('Invalid paired logits')
        if np.array_equal(selected['chunk'],modified) and abs(logits[0]-logits[1])>1e-5:raise RuntimeError('Zero residual risk mismatch')
        return float(logits[0]),float(logits[1])

class NavCore:
    """One physical control tick per transition; identical in training and eval."""
    def __init__(self,sim,base,spec,mode):
        self.sim=sim;self.base=base;self.spec=spec;self.mode=mode;self.dim=base.dim+FEATURE_EXTRA

    def reset(self,mission):
        self.mission=mission;self.seed=int(mission['seed']);self.goal=np.asarray(mission['goal'],float)
        self.obs,_=self.sim.reset(seed=self.seed,options={'start':mission['start'],'goal':mission['goal']})
        self.pose=np.asarray(self.sim.pose()).copy()
        if np.linalg.norm(self.pose[:2]-np.asarray(mission['start'][:2]))>.15:raise RuntimeError('Reset deviation')
        self.start=self.pose.copy();self.tracker=DepthRecovery(self.spec.planning(),mission['path'],self.goal)
        self.supervisor=CommittedRecovery();self.previous=np.zeros(2,np.float32);self.step_index=0
        self.trajectory=[self.pose.tolist()];self.rows=[];self.length=0.;self.peak=0.
        self.min_clearance=float(signed_clearance(self.pose[None,:2],self.sim.obstacles)[0])
        return self.prepare()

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
        self.active=bool(self.valid and not self.takeover and self.override is None)
        self.selected=self.base.select(self.obs,self.state,self.seed,self.step_index) if self.active else None
        c=self.selected['context'] if self.active else np.zeros(self.base.dim)
        chunk=self.selected['chunk'] if self.active else np.zeros((10,2));risk=self.selected['risk'] if self.active else 0.
        flags=[float(self.active),float(self.rec['active']),float(self.takeover),float(not self.valid),float(self.override is not None),sum(self.supervisor.history)/COMMIT_PARAMETERS['intervention_window']]
        f=features(c,self.state,chunk,risk,flags,self.previous,self.base.dim)
        self.prepare_ms=(time.perf_counter()-t)*1000
        return f

    def step(self,residual):
        t=time.perf_counter();z=np.asarray(residual,np.float32)
        if z.shape!=(2,) or not np.isfinite(z).all():raise ValueError('Invalid PPO residual')
        z=np.clip(z,-1,1);bl=ml=None;proposal=None;base_action=None
        if self.takeover:
            cmd,guard=self.supervisor.command(self.tracker,self.pose,self.state[2:],self.wp,self.valid)
            guard.update(proposed_action=None,intervened=True);source='shared_committed_recovery' if self.valid else 'no_route_stop'
        else:
            if not self.valid:proposal=np.zeros(2,np.float32);source='no_route_stop'
            elif self.override is not None:proposal=self.override;source='shared_heading_alignment'
            else:
                chunk=compose_chunk(self.selected['chunk'],z)
                base_action=self.selected['chunk'][0].tolist();proposal=chunk[0].copy()
                bl,ml=self.base.paired_logits(self.selected,chunk)
                source='learned'
            cmd,guard=guard_action(self.tracker.grid,self.pose,self.state,proposal,self.valid)
            self.supervisor.observe(guard['reason'],self.pose,self.step_index)
        # Shared cost applies to actual intervention/committed/no-route ticks.
        intervened=bool(guard['intervened'] or self.takeover or not self.valid)
        latency=self.prepare_ms+(time.perf_counter()-t)*1000
        obs,raw,done,trunc,info=self.sim.step(cmd)
        parts=reward_parts(raw,self.mode,self.active,ml,bl,z,intervened)
        new=np.asarray(info['pose']).copy();self.length+=float(np.linalg.norm(new[:2]-self.pose[:2]));self.pose=new
        self.trajectory.append(new.tolist());self.peak=max(self.peak,float(info['contact_force']))
        self.min_clearance=min(self.min_clearance,float(signed_clearance(new[None,:2],self.sim.obstacles)[0]))
        out=('collision' if info['collision'] else 'success') if done else ('timeout' if trunc else 'running')
        row=dict(seed=self.seed,step=self.step_index,outcome=out,policy_active=self.active,source=source,
            guard_intervened=bool(guard['intervened'] and not self.takeover),takeover=bool(self.takeover),no_route=not self.valid,
            predicted_grid_clear=guard['predicted_grid_clear'],guard_reason=guard['reason'],base_action=base_action,
            residual=z.tolist() if self.active else None,proposal=None if proposal is None else np.asarray(proposal).tolist(),command=np.asarray(cmd).tolist(),
            selected_index=self.selected['index'] if self.active else None,controller_ms=float(latency),**parts)
        self.rows.append(row);self.previous=np.asarray(cmd,np.float32);self.obs=obs;self.step_index+=1
        # Gymnasium timeout bootstrap needs the actual next observation. True termination does not.
        f=np.zeros(self.dim,np.float32) if done else self.prepare()
        return f,parts['reward'],bool(done),bool(trunc),row

    def episode(self):
        e=self.rows;dist=float(np.linalg.norm(self.goal-self.pose[:2]))
        success=e[-1]['outcome']=='success'
        return dict(seed=self.seed,outcome=e[-1]['outcome'],steps=len(e),sim_seconds=.1*len(e),final_distance_m=dist,
                    path_length_m=self.length,path_efficiency=min(1.,float(np.linalg.norm(self.goal-self.start[:2]))/max(self.length,1e-8)) if success else None,
                    peak_base_contact_force_n=self.peak,min_proxy_clearance_m=self.min_clearance,
                    takeover_activations=self.supervisor.activations,**aggregate(e),trajectory=self.trajectory,decisions=e)

def aggregate(rows):
    if not rows:return {}
    active=[r for r in rows if r['policy_active']]
    out=dict(transitions=len(rows),active_steps=len(active),active_fraction=len(active)/len(rows),
             guard_fraction=float(np.mean([r['guard_intervened'] for r in rows])),
             takeover_fraction=float(np.mean([r['takeover'] for r in rows])),
             no_route_fraction=float(np.mean([r['no_route'] for r in rows])),
             predicted_occupied_fraction=float(np.mean([not r['predicted_grid_clear'] for r in rows])),
             mean_controller_ms=float(np.mean([r['controller_ms'] for r in rows])),
             p95_controller_ms=float(np.percentile([r['controller_ms'] for r in rows],95)))
    for k in ('task_reward','reward','absolute_penalty','relative_penalty','intervention_penalty','residual_penalty'):
        out['mean_'+k]=float(np.mean([r[k] for r in rows]))
    for k in ('base_risk','modified_risk','logit_delta','excess_logit'):
        out['mean_'+k]=float(np.mean([r[k] for r in active])) if active else None
    return out

def policy_hash(policy):
    h=hashlib.sha256()
    for key,x in sorted(policy.state_dict().items()):
        a=x.detach().cpu().contiguous().numpy()
        h.update(key.encode());h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()
