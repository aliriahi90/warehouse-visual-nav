"""Phase19F shared committed local recovery; same frozen policy and execution guard."""
import argparse,json,time,traceback
from pathlib import Path
from collections import Counter
import numpy as np
from scripts.evaluate_cf18_flow_candidates import sha256
from warehouse_nav.counterfactual.closed_loop_plan import scenes,PROTOCOL as PLAN_PROTOCOL
PROTOCOL="cf19f_committed_recovery_dev_v1"
from scripts.audit_cf19d_camera import AUDIT_PROTOCOL
from scripts.audit_cf19e_motion import PROTOCOL as MOTION_PROTOCOL,ACTIONS as MOTION_ACTIONS,STEPS as MOTION_STEPS,REPEATS as MOTION_REPEATS
from warehouse_nav.counterfactual.execution_guard import PARAMETERS as GUARD_PARAMETERS
from warehouse_nav.counterfactual.committed_recovery import PARAMETERS as COMMIT_PARAMETERS,CommittedRecovery
RECOVERY_METHODS=("depth_tracker","unguided_caei","brake_mix_caei","bridge","paired_bridge")
from warehouse_nav.counterfactual.closed_loop_policy import METHODS,REPAIR_METHODS,SAMPLES,FLOW_STEPS,REPAIR_STEPS,RISK_WEIGHT,NOISE_SEED
from scripts.traffic_shutdown import close_app

def summarize(rows):
    result={}
    for method in sorted({r['method'] for r in rows}):
        rr=[r for r in rows if r['method']==method]
        succ=[r for r in rr if r['outcome']=='success']
        result[method]=dict(episodes=len(rr),counts=dict(Counter(r['outcome'] for r in rr)),
            success_rate=len(succ)/len(rr),collision_rate=sum(r['outcome']=='collision' for r in rr)/len(rr),
            timeout_rate=sum(r['outcome']=='timeout' for r in rr)/len(rr),
            mean_final_distance_m=float(np.mean([r['final_distance_m'] for r in rr])),
            mean_goal_progress_m=float(np.mean([r['goal_progress_m'] for r in rr])),
            mean_path_length_m=float(np.mean([r['path_length_m'] for r in rr])),
            mean_sim_seconds=float(np.mean([r['sim_seconds'] for r in rr])),
            mean_success_path_efficiency=float(np.mean([r['path_efficiency'] for r in succ])) if succ else None,
            success_weighted_nominal_efficiency=float(np.mean([r['path_efficiency'] if r['outcome']=='success' else 0. for r in rr])),
            mean_success_sim_seconds=float(np.mean([r['sim_seconds'] for r in succ])) if succ else None,
            mean_min_proxy_clearance_m=float(np.mean([r['min_proxy_clearance_m'] for r in rr])),
            mean_near_stop_fraction=float(np.mean([r['near_stop_fraction'] for r in rr])),
            mean_reverse_fraction=float(np.mean([r['reverse_fraction'] for r in rr])),
            mean_episode_p95_policy_ms=float(np.mean([r['p95_policy_ms'] for r in rr])),
            mean_repair_selected_fraction=float(np.mean([r['repair_selected_fraction'] for r in rr])),
            recovery_activation_rate=float(np.mean([r['recovery_replans']>0 for r in rr])),
            mean_replans=float(np.mean([r['recovery_replans'] for r in rr])),
            mean_failed_plans=float(np.mean([r['recovery_failed_plans'] for r in rr])),
            mean_heading_alignment_steps=float(np.mean([r['heading_alignment_steps'] for r in rr])),
            mean_no_route_steps=float(np.mean([r['no_route_steps'] for r in rr])),
            mean_guard_intervention_fraction=float(np.mean([r['guard_intervention_fraction'] for r in rr])),
            mean_guard_brake_steps=float(np.mean([r['guard_brake_steps'] for r in rr])),
            mean_guard_predicted_occupied_steps=float(np.mean([r['guard_predicted_occupied_steps'] for r in rr])),
            mean_takeover_fraction=float(np.mean([r['takeover_fraction'] for r in rr])),
            mean_takeover_activations=float(np.mean([r['takeover_activations'] for r in rr])))
    return result

def main():
    from isaaclab.app import AppLauncher
    p=argparse.ArgumentParser()
    p.add_argument('--plan',required=True);p.add_argument('--condition',required=True,choices=['clean','clutter'])
    p.add_argument('--flow-checkpoint',required=True);p.add_argument('--risk-dir',required=True);p.add_argument('--repair-dir',required=True)
    p.add_argument('--reference',required=True,help='Exact matching cohort Phase18C full development report')
    p.add_argument('--camera-audit',required=True,help='Passing Phase19D audit, same plan')
    p.add_argument('--motion-audit',required=True,help='Passing Phase19E audit, same plan')
    p.add_argument('--mission-seeds',nargs='+',type=int,help='Select explicit smoke mission subset')
    p.add_argument('--output',required=True)
    p.add_argument('--methods',nargs='+',choices=RECOVERY_METHODS,default=list(RECOVERY_METHODS))
    p.add_argument('--max-steps',type=int,default=350);p.add_argument('--limit',type=int,help='Smoke only: limit number of missions')
    AppLauncher.add_app_launcher_args(p);a=p.parse_args()
    if a.max_steps<1 or (a.limit is not None and a.limit<1) or len(set(a.methods))!=len(a.methods) or (a.limit is not None and a.mission_seeds is not None):p.error('Invalid settings')
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError(out)
    plan=json.loads(Path(a.plan).read_text());ref=json.loads(Path(a.reference).read_text())
    audit=json.loads(Path(a.camera_audit).read_text())
    if (audit['protocol']!=AUDIT_PROTOCOL or not audit['complete'] or not audit['gate_pass']
            or audit['plan_sha256']!=sha256(a.plan) or audit['cohort']!=plan['cohort']
            or audit['mission_seeds']!=[m['seed'] for m in plan['missions']]):
        raise ValueError('Require passing camera calibration audit for exact plan')
    motion=json.loads(Path(a.motion_audit).read_text())
    if (motion['protocol']!=MOTION_PROTOCOL or not motion['complete'] or not motion['gate_pass']
        or motion['plan_sha256']!=sha256(a.plan) or motion['cohort']!=plan['cohort']
        or motion['actions']!=MOTION_ACTIONS or motion['steps']!=MOTION_STEPS or motion['repeats']!=MOTION_REPEATS):
        raise ValueError('Require passing matched Phase19E rolling motion audit')
    if plan['protocol']!=PLAN_PROTOCOL or plan['pairs']!=len(plan['missions']) or plan['seed']<80000:
        raise ValueError('Wrong mission plan')
    spec=scenes(plan['cohort'])[a.condition]
    if json.loads(json.dumps(spec.metadata()))!=plan['scenes'][a.condition]:raise ValueError('Plan scene mismatch')
    seeds=[int(m['seed']) for m in plan['missions']]
    if seeds!=list(range(plan['seed'],plan['seed']+len(seeds))):raise ValueError('Invalid mission seed identities')
    if a.mission_seeds is not None and (len(a.mission_seeds)!=len(set(a.mission_seeds)) or not set(a.mission_seeds)<=set(seeds)):
        raise ValueError('Unknown or duplicate requested smoke seeds')
    if ref['protocol']!='cf18c_repair_dev_v1' or ref['smoke'] or ref['cohort']!=plan['cohort'] or ref['samples']!=SAMPLES or ref['repair_steps']!=REPAIR_STEPS or ref['risk_weight']!=RISK_WEIGHT:
        raise ValueError('Wrong Phase18C report')
    flow_sha=sha256(a.flow_checkpoint)
    risk_path=Path(a.risk_dir)/'interaction_cf.pt';risk_sha=sha256(risk_path)
    if flow_sha!=ref['flow_sha256'] or risk_sha!=ref['risk_sha256']:raise ValueError('Flow/critic checkpoint hash mismatch')
    repair_hashes={m:sha256(Path(a.repair_dir)/f'{m}.pt') for m in REPAIR_METHODS}
    if repair_hashes!=ref['repair_sha256']:raise ValueError('Repair hashes do not match Phase18C')
    if sha256(Path(a.risk_dir)/'plan.json')!=ref['repair_metadata']['phase17c_plan_sha256']:raise ValueError('Risk plan hash mismatch')
    a.enable_cameras=True;app=AppLauncher(a).app;finished=False
    try:
        import torch
        from warehouse_nav.models.policy import Policy
        from warehouse_nav.counterfactual.risk import RiskNet
        from warehouse_nav.counterfactual.repair_model import RepairNet
        from warehouse_nav.counterfactual.closed_loop_policy import CandidatePolicy
        from warehouse_nav.counterfactual.geometry import signed_clearance
        from warehouse_nav.data.collection_v3 import relative_state
        from warehouse_nav.counterfactual.depth_recovery import DepthRecovery,obstacle_points,tracker_command,alignment_command
        from warehouse_nav.counterfactual.camera_calibration import camera_from_robot,pose_disagreement
        from warehouse_nav.counterfactual.execution_guard import guard_action
        from warehouse_nav.simulation.isaac.navigation_env import WarehouseNavEnv
        ck=torch.load(a.flow_checkpoint,map_location='cpu',weights_only=True)
        config=ck['config']
        if config['backbone']!='dinov2' or config['head']!='flow' or config['horizon']!=10 or config.get('history',1)!=1:
            raise ValueError('Wrong flow architecture')
        flow=Policy(**config);flow.load_state_dict(ck['model']);flow.to(a.device).eval();del ck
        ck=torch.load(risk_path,map_location='cpu',weights_only=True)
        if ck['method']!='interaction_cf':raise ValueError('Wrong risk model')
        used_seeds={int(s) for x in ck['metadata']['datasets'].values() for s in x['seeds']}
        if set(seeds)&used_seeds:raise ValueError('Scenario seeds overlap offline datasets')
        risk=RiskNet();risk.load_state_dict(ck['model']);risk.to(a.device).eval();del ck
        repairs={}
        for m in REPAIR_METHODS:
            ck=torch.load(Path(a.repair_dir)/f'{m}.pt',map_location='cpu',weights_only=True)
            if ck['method']!=m or ck['metadata']!=ref['repair_metadata'] or ck['epoch']!=ck['metadata']['epochs']:
                raise ValueError('Wrong repair checkpoint/metadata')
            net=RepairNet();net.load_state_dict(ck['model']);repairs[m]=net.to(a.device).eval()
        del ck
        actor=CandidatePolicy(flow,risk,repairs,a.device)
        env=WarehouseNavEnv(a.device,not a.headless,max_steps=a.max_steps,scene_spec=spec)
        missions=plan['missions'][:a.limit] if a.limit is not None else plan['missions']
        if a.mission_seeds is not None:missions=[m for m in missions if m['seed'] in a.mission_seeds]
        smoke=(len(missions)!=len(plan['missions']) or set(a.methods)!=set(RECOVERY_METHODS) or a.limit is not None or a.mission_seeds is not None)
        protocol=dict(plan_sha256=sha256(a.plan),cohort=plan['cohort'],condition=a.condition,
            scene=spec.metadata(),flow_sha256=flow_sha,risk_sha256=risk_sha,repair_sha256=repair_hashes,
            repair_metadata=ref['repair_metadata'],methods=a.methods,mission_seeds=[x['seed'] for x in missions],
            samples=SAMPLES,flow_steps=FLOW_STEPS,repair_steps=REPAIR_STEPS,risk_weight=RISK_WEIGHT,
            noise_seed=NOISE_SEED,control_hz=10,execute_steps=1,max_steps=a.max_steps,lookahead=.8,
            collision_rule='existing base_link contact force >100 N',goal_radius_m=.35,
            camera_audit_sha256=sha256(a.camera_audit),camera_extrinsics='current root link + fixed ROS optical mount',
            motion_audit_sha256=sha256(a.motion_audit),guard_parameters=GUARD_PARAMETERS,commit_parameters=COMMIT_PARAMETERS,
            fallback='phase19e_guard_plus_shared_committed_local_search',method_order='rotate by mission index',timing='includes camera projection and recovery planning',
            recovery_parameters=dict(depth_stride=4,depth_range_m=4.,hit_min_rays=3,projection_height_m=[.10,1.],nominal_inflation_m=.6,hit_inflation_m=.62,
                depth_update_steps=5,replan_cooldown_steps=15,stall_window_steps=30,stall_displacement_m=.1,turn_alignment_bearing_rad=.65,unknown_space='optimistic'))
        rows=[]
        def commit(complete=False):
            result=dict(protocol=PROTOCOL,smoke=smoke,complete=complete,settings=protocol,
                         summary=summarize(rows),episodes=rows)
            tmp=out.with_suffix(out.suffix+'.tmp');tmp.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8');tmp.replace(out)
        for i,mission in enumerate(missions):
            # Rotate equally-defined methods to reduce systematic device/renderer order effects.
            j=seeds.index(mission['seed'])
            order=a.methods[j%len(a.methods):]+a.methods[:j%len(a.methods)]
            for method in order:
                if not app.is_running():raise RuntimeError('Simulation interrupted')
                seed=int(mission['seed']);torch.manual_seed(seed)
                obs,_=env.reset(seed=seed,options={'start':mission['start'],'goal':mission['goal']})
                pose=env.pose();start=pose.copy();goal=np.asarray(mission['goal'],float)
                if np.linalg.norm(start[:2]-np.asarray(mission['start'][:2]))>.15:raise RuntimeError('Reset position deviated')
                # Only nominal route and measured proprioception enter the policy.
                tracker=DepthRecovery(spec.planning(),mission['path'],goal)
                supervisor=CommittedRecovery()
                trajectory=[pose.tolist()];commands=[];diagnostics=[];latencies=[]
                length=0.;outcome='timeout';peak=0.
                min_clearance=float(signed_clearance(pose[None,:2],env.obstacles)[0])
                min_scan=12.
                for step in range(a.max_steps):
                    if not app.is_running():raise RuntimeError('Simulation interrupted')
                    t=time.perf_counter()
                    points=None;camera_check=None
                    if step%5==0:
                        camera=env.camera.data
                        K=camera.intrinsic_matrices[0].detach().cpu().numpy()
                        # Cached CameraData pose is diagnostic only.
                        pos,quat=camera_from_robot(env.robot)
                        old_pos=camera.pos_w[0].detach().cpu().numpy()
                        old_quat=camera.quat_w_ros[0].detach().cpu().numpy()
                        camera_check=pose_disagreement(pos,quat,old_pos,old_quat)
                        points=obstacle_points(obs['depth'],K,pos,quat,pose)
                    wp,rec=tracker.update(pose,step,points)
                    state=relative_state(pose,wp,obs['state'][2:])
                    override=alignment_command(state,rec['active']) if rec['mode']!='no_route' else None
                    diag=dict(index=None,predicted_risk=None,predicted_progress=None,mean_candidate_risk=None,repair_selected=False)
                    valid=rec['mode']!='no_route'
                    takeover=supervisor.maybe_release(pose,wp,step,valid)
                    if takeover:
                        action,guard=supervisor.command(tracker,pose,state[2:],wp,valid)
                        source='shared_committed_recovery' if valid else 'no_route_stop'
                        # No learned candidate is sampled during takeover.
                        guard.update(proposed_action=None,intervened=True)
                    else:
                        if not valid:
                            action=np.zeros(2,np.float32);source='no_route_stop'
                        elif override is not None:
                            action=override;source='shared_heading_alignment'
                        elif method=='depth_tracker':
                            action=tracker_command(state);source='classical_tracker'
                        else:
                            action,diag=actor.choose(method,obs['rgb'],obs['depth'],state,seed,step);source='learned'
                        action,guard=guard_action(tracker.grid,pose,state,action,valid)
                        # Start committed search from the next control tick.
                        supervisor.observe(guard['reason'],pose,step)
                    diag.update(recovery=rec,waypoint=wp.tolist(),action_source=source,camera_disagreement=camera_check,
                                execution_guard=guard,committed_takeover=bool(takeover))
                    # Actor returns NumPy arrays, synchronizing CUDA before timing.
                    latencies.append((time.perf_counter()-t)*1000)
                    commands.append(action.tolist());diagnostics.append(diag)
                    obs,_,done,trunc,info=env.step(action)
                    new=np.asarray(info['pose']);length+=float(np.linalg.norm(new[:2]-pose[:2]));pose=new
                    trajectory.append(pose.tolist());peak=max(peak,float(info['contact_force']))
                    # Evaluation only: not passed into actor or waypoint tracker.
                    min_clearance=min(min_clearance,float(signed_clearance(pose[None,:2],env.obstacles)[0]))
                    min_scan=min(min_scan,float(info['lidar'].min()))
                    if done:
                        outcome='collision' if info['collision'] else 'success'
                        break
                    if trunc:break
                distance=float(np.linalg.norm(goal-pose[:2]));initial=float(np.linalg.norm(goal-start[:2]))
                cmd=np.asarray(commands)
                row=dict(seed=seed,method=method,outcome=outcome,requested_start=mission['start'],actual_start=start.tolist(),
                         goal=goal.tolist(),steps=len(cmd),sim_seconds=len(cmd)*.1,path_length_m=length,
                         planned_length_m=float(mission['planned_length']),final_distance_m=distance,goal_progress_m=initial-distance,
                         path_efficiency=min(1.,initial/max(length,1e-8)) if outcome=='success' else None,
                         peak_base_contact_force_n=peak,min_proxy_clearance_m=min_clearance,min_static_scan_m=min_scan,
                         mean_policy_ms=float(np.mean(latencies)),p95_policy_ms=float(np.percentile(latencies,95)),
                         near_stop_fraction=float((np.abs(cmd[:,0])<=.05).mean()),reverse_fraction=float((cmd[:,0]<0).mean()),
                         repair_selected_fraction=float(np.mean([x['repair_selected'] for x in diagnostics])),
                         mean_selected_predicted_risk=(float(np.mean([x['predicted_risk'] for x in diagnostics if x['predicted_risk'] is not None]))
                            if any(x['predicted_risk'] is not None for x in diagnostics) else None),
                         recovery_replans=tracker.replans,recovery_failed_plans=tracker.failed_plans,
                         recovery_active_steps=sum(x['recovery']['active'] for x in diagnostics),
                         heading_alignment_steps=sum(x['action_source']=='shared_heading_alignment' for x in diagnostics),
                         no_route_steps=sum(x['action_source']=='no_route_stop' for x in diagnostics),
                         observed_hit_cells=int(tracker.hits.sum()),
                         guard_intervention_fraction=float(np.mean([x['execution_guard']['intervened'] and not x['committed_takeover'] for x in diagnostics])),
                         takeover_fraction=float(np.mean([x['committed_takeover'] for x in diagnostics])),
                         takeover_activations=supervisor.activations,
                         takeover_steps=sum(x['committed_takeover'] for x in diagnostics),
                         takeover_brake_steps=sum(x['execution_guard']['reason']=='committed_brake' for x in diagnostics),
                         guard_brake_steps=sum(x['execution_guard']['reason']=='brake_no_admissible_action' for x in diagnostics),
                         guard_predicted_occupied_steps=sum(not x['execution_guard']['predicted_grid_clear'] for x in diagnostics),
                         guard_reason_counts=dict(Counter(x['execution_guard']['reason'] for x in diagnostics)),
                         max_camera_position_disagreement_m=max(x['camera_disagreement']['position_error_m'] for x in diagnostics if x['camera_disagreement'] is not None),
                         max_camera_orientation_disagreement_deg=max(x['camera_disagreement']['orientation_error_deg'] for x in diagnostics if x['camera_disagreement'] is not None),
                         final_recovery_route=tracker.path.tolist(),
                         trajectory=trajectory,commands=commands,decisions=diagnostics)
                rows.append(row);commit()
                print({k:v for k,v in row.items() if k not in ('trajectory','commands','decisions')},flush=True)
        expected={(int(m['seed']),method) for m in missions for method in a.methods}
        if len(rows)!=len(expected) or {(r['seed'],r['method']) for r in rows}!=expected:raise RuntimeError('Incomplete matched evaluation')
        commit(True);print(json.dumps(summarize(rows),indent=2),flush=True);finished=True
    except BaseException:
        traceback.print_exc();raise
    finally:close_app(app,a.headless,finished)
if __name__=='__main__':main()
