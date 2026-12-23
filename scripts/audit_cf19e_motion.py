"""Open-loop motion audit; unchanged robot, clean matched plan scene."""
import argparse,json,traceback
from pathlib import Path
import numpy as np
from scripts.evaluate_cf18_flow_candidates import sha256
from scripts.traffic_shutdown import close_app
from warehouse_nav.counterfactual.closed_loop_plan import scenes,PROTOCOL as PLAN_PROTOCOL
from warehouse_nav.counterfactual.execution_guard import PARAMETERS

PROTOCOL='cf19e_motion_audit_v1'
ACTIONS={'forward':[.3,0.],'pivot_left':[0.,.65],'pivot_right':[0.,-.65],
         'arc_left':[PARAMETERS['arc_linear'],PARAMETERS['arc_angular']],
         'arc_right':[PARAMETERS['arc_linear'],-PARAMETERS['arc_angular']]}
STEPS=12
REPEATS=2

def motion_metrics(poses,action,peak,steps):
    p=np.asarray(poses,float);delta=np.diff(p[:,2]);yaw=float(np.sum(np.arctan2(np.sin(delta),np.cos(delta))))
    dist=float(np.linalg.norm(p[-1,:2]-p[0,:2]))
    moving=(dist>=.1 if action[1]==0 else np.sign(action[1])*yaw>=.20)
    if action[0]>0 and action[1]!=0:moving=bool(moving and .05<=dist<=.45)
    if action[0]==0:moving=bool(moving and dist<=.12)
    return dict(displacement_m=dist,yaw_change_rad=yaw,peak_contact_force_n=float(peak),
                passed=bool(moving and peak<=100. and len(p)==steps+1))

def main():
    from isaaclab.app import AppLauncher
    p=argparse.ArgumentParser();p.add_argument('--plan',required=True);p.add_argument('--output',required=True)
    AppLauncher.add_app_launcher_args(p);a=p.parse_args()
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError(out)
    plan=json.loads(Path(a.plan).read_text());spec=scenes(plan['cohort'])['clean']
    if plan['protocol']!=PLAN_PROTOCOL or len(plan['missions'])<2 or json.loads(json.dumps(spec.metadata()))!=plan['scenes']['clean']:raise ValueError('Invalid plan')
    # First and last missions of the existing development plan; no new tuning scenes.
    missions=[plan['missions'][0],plan['missions'][-1]]
    a.enable_cameras=True;app=AppLauncher(a).app;finished=False
    try:
        from warehouse_nav.simulation.isaac.navigation_env import WarehouseNavEnv
        from warehouse_nav.simulation.isaac.controller import wheel_targets
        env=WarehouseNavEnv(a.device,not a.headless,max_steps=STEPS+2,scene_spec=spec)
        rows=[]
        def snapshot():
            robot=env.robot
            return dict(pose=env.pose().tolist(),wheel_velocity=robot.data.joint_vel[0,env.ids].detach().cpu().numpy().tolist(),
                wheel_target=robot.data.joint_vel_target[0,env.ids].detach().cpu().numpy().tolist(),
                root_lin_vel_b=robot.data.root_lin_vel_b[0].detach().cpu().numpy().tolist(),
                root_ang_vel_b=robot.data.root_ang_vel_b[0].detach().cpu().numpy().tolist())
        for m in missions:
            for repeat in range(REPEATS):
                # Reverse order in repeat 2 to reduce systematic reset-order effects.
                names=list(ACTIONS) if repeat==0 else list(reversed(ACTIONS))
                for name in names:
                    if not app.is_running():raise RuntimeError('Interrupted')
                    action=ACTIONS[name]
                    env.reset(seed=m['seed'],options={'start':m['start'],'goal':m['goal']})
                    records=[snapshot()];peak=0.
                    for step in range(STEPS):
                        _,_,done,trunc,info=env.step(np.asarray(action,np.float32))
                        peak=max(peak,float(info['contact_force']));records.append(snapshot())
                        if done or trunc:break
                    stats=motion_metrics([r['pose'] for r in records],action,peak,STEPS)
                    row=dict(seed=m['seed'],repeat=repeat,command=name,action=action,expected_wheel_target=wheel_targets(action[0]*1.2,action[1]*1.5).tolist(),**stats,records=records)
                    rows.append(row);print({k:v for k,v in row.items() if k!='records'},flush=True)
        counts={k:dict(passed=sum(r['passed'] for r in rows if r['command']==k),trials=sum(r['command']==k for r in rows)) for k in ACTIONS}
        gate=all(counts[k]['passed']==counts[k]['trials'] for k in ('forward','arc_left','arc_right'))
        report=dict(protocol=PROTOCOL,complete=True,plan_sha256=sha256(a.plan),cohort=plan['cohort'],scene=spec.metadata(),steps=STEPS,repeats=REPEATS,actions=ACTIONS,counts=counts,gate_pass=bool(gate),rows=rows)
        with out.open('x',encoding='utf8') as f:json.dump(report,f,indent=2,allow_nan=False)
        print('Motion audit:',counts,'gate_pass:',gate,flush=True)
        if not gate:raise RuntimeError('Rolling arc validation failed. Do not proceed with Phase19E.')
        finished=True
    except BaseException:
        traceback.print_exc();raise
    finally:close_app(app,a.headless,finished)
if __name__=='__main__':main()
