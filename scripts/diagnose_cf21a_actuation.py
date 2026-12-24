"""Independent open-loop actuation diagnostic. Does not modify benchmark or gates."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from scripts.audit_cf21a_motion import ACTIONS,STEPS,PROTOCOL,motion_metrics
from warehouse_nav.counterfactual.stress_plan import validate_plan
from warehouse_nav.rl.ppo13_common import atomic_json,sha256
from scripts.traffic_shutdown import close_app

def classify(records,expected,metrics):
    """Describe observations, not a claimed friction or actuator root cause."""
    expected=np.asarray(expected,float);v=np.asarray([r['wheel_velocity'] for r in records[1:]],float)
    if not len(v):return dict(wheel_tracking_error_rad_s=None,mean_abs_wheel_velocity_rad_s=None,
                             raw_displacement_m=None,observation='no_samples')
    tail=v[-min(6,len(v)):]
    error=float(np.mean(abs(tail-expected)));speed=float(np.mean(abs(tail)))
    a,b=records[0].get('physx_root_transform'),records[-1].get('physx_root_transform')
    direct=float(np.linalg.norm(np.asarray(b[:2])-np.asarray(a[:2]))) if isinstance(a,list) and isinstance(b,list) else None
    stalled=metrics['displacement_m']<.01 and abs(metrics['yaw_change_rad'])<.05
    if direct is not None and abs(direct-metrics['displacement_m'])>.03:label='cached_vs_physx_position_disagreement'
    elif stalled and error<.5 and speed>.4:label='wheel_tracking_with_chassis_stall'
    elif stalled and error>=.5:label='wheel_tracking_error_with_chassis_stall'
    elif stalled:label='chassis_stall'
    elif metrics['passed']:label='motion_pass'
    else:label='motion_outside_gate'
    return dict(wheel_tracking_error_rad_s=error,mean_abs_wheel_velocity_rad_s=speed,
                raw_displacement_m=direct,observation=label)

def main():
    from isaaclab.app import AppLauncher
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',required=True);p.add_argument('--motion-report',required=True);p.add_argument('--output',type=Path,required=True)
    AppLauncher.add_app_launcher_args(p);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    plan=json.loads(Path(a.plan).read_text());specs=validate_plan(plan)
    orig=json.loads(Path(a.motion_report).read_text())
    if (orig['protocol']!=PROTOCOL or not orig['complete'] or orig['plan_sha256']!=sha256(a.plan)
        or orig['cohort']!=plan['cohort'] or orig['actions']!=ACTIONS or orig['steps']!=STEPS):
        raise ValueError('Original motion audit does not match plan')
    # Keep the original audit immutable, including failures.
    a.output.parent.mkdir(parents=True,exist_ok=True);a.enable_cameras=True
    app=AppLauncher(a).app;finished=False
    try:
        from warehouse_nav.simulation.isaac.navigation_env import WarehouseNavEnv
        from warehouse_nav.simulation.isaac.controller import wheel_targets
        env=WarehouseNavEnv(a.device,not a.headless,max_steps=STEPS+10,scene_spec=specs['clean'])
        robot=env.robot;view=robot.root_physx_view;ids=env.ids
        def arr(x):
            return x.detach().cpu().numpy() if hasattr(x,'detach') else np.asarray(x)
        def optional(method,index=None):
            try:
                v=arr(getattr(view,method)());v=v[0] if v.ndim>=2 else v
                if index is not None:v=v[index]
                return v.tolist()
            except Exception as e:return dict(unavailable=str(e))
        def snapshot():
            return dict(pose=env.pose().tolist(),root_xyz=arr(robot.data.root_pos_w)[0].tolist(),
                root_quaternion=arr(robot.data.root_quat_w)[0].tolist(),
                root_lin_vel_b=arr(robot.data.root_lin_vel_b)[0].tolist(),
                root_ang_vel_b=arr(robot.data.root_ang_vel_b)[0].tolist(),
                wheel_velocity=arr(robot.data.joint_vel)[0,ids].tolist(),
                wheel_position=arr(robot.data.joint_pos)[0,ids].tolist(),
                wheel_target=arr(robot.data.joint_vel_target)[0,ids].tolist(),
                physx_root_transform=optional('get_root_transforms'),
                physx_root_velocity=optional('get_root_velocities'),
                physx_wheel_velocity=optional('get_dof_velocities',ids),
                physx_wheel_target=optional('get_dof_velocity_targets',ids))
        report=dict(protocol='cf21a_actuation_diagnostic_v1',complete=False,cohort=plan['cohort'],
            plan_sha256=sha256(a.plan),original_motion_sha256=sha256(a.motion_report),
            original_gate_pass=orig['gate_pass'],original_counts=orig['counts'],
            backend=dict(damping=optional('get_dof_dampings',ids),stiffness=optional('get_dof_stiffnesses',ids),
                max_forces=optional('get_dof_max_forces',ids),max_velocities=optional('get_dof_max_velocities',ids)),
            trials=[])
        for m in (plan['missions'][0],plan['missions'][-1]):
            for condition in ('original_reset','forward_preroll','yaw_plus_15deg'):
                for name,action in ACTIONS.items():
                    if not app.is_running():raise RuntimeError('Interrupted')
                    start=list(m['start'])
                    if condition=='yaw_plus_15deg':start[2]=math.atan2(math.sin(start[2]+math.radians(15)),math.cos(start[2]+math.radians(15)))
                    env.reset(seed=m['seed'],options=dict(start=start,goal=m['goal']))
                    warm=[];terminated=False
                    if condition=='forward_preroll':
                        warm.append(snapshot())
                        for _ in range(5):
                            _,_,done,trunc,info=env.step(np.array([.3,0],np.float32))
                            z=snapshot();z['contact_force']=float(info['contact_force']);warm.append(z)
                            if done or trunc:terminated=True;break
                    records=[snapshot()];peak=0.
                    if not terminated:
                        for _ in range(STEPS):
                            _,_,done,trunc,info=env.step(np.asarray(action,np.float32))
                            peak=max(peak,float(info['contact_force']));z=snapshot();z['contact_force']=float(info['contact_force']);records.append(z)
                            if done or trunc:terminated=True;break
                    expected=wheel_targets(action[0]*1.2,action[1]*1.5).tolist()
                    metrics=motion_metrics([r['pose'] for r in records],action,peak,STEPS)
                    row=dict(seed=m['seed'],condition=condition,command=name,action=action,requested_start=start,
                        expected_wheel_target=expected,terminated=terminated,**metrics,**classify(records,expected,metrics),
                        warmup_records=warm,records=records)
                    report['trials'].append(row);atomic_json(a.output,report)
                    print({k:v for k,v in row.items() if k not in ('records','warmup_records')},flush=True)
        report['complete']=True;atomic_json(a.output,report);finished=True
        print('Diagnostic complete. No benchmark gate changed.',flush=True)
    finally:close_app(app,a.headless,finished)

if __name__=='__main__':main()
