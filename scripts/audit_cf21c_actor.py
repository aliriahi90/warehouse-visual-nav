"""Stationary robot sees a moving physical crossing; separate first-tick drive audit."""
import argparse,traceback
from pathlib import Path
import numpy as np
from warehouse_nav.counterfactual.dynamic_stress import GATE_PROTOCOL,validate_plan,track_for,actor_box,gate_metrics
from warehouse_nav.counterfactual.camera_calibration import camera_from_robot,audit_depth
from warehouse_nav.rl.ppo13_common import read_json,sha256,atomic_json
from scripts.traffic_shutdown import close_app
def main():
    from isaaclab.app import AppLauncher
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',required=True);p.add_argument('--output',type=Path,required=True)
    AppLauncher.add_app_launcher_args(p);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    a.output.parent.mkdir(parents=True,exist_ok=True);plan=read_json(a.plan);spec=validate_plan(plan)
    m=plan['missions'][0];track=track_for(m);mid=track.delay+np.linalg.norm(np.subtract(track.end,track.start))/(2*track.speed)
    center=int(round(mid*10));check_steps=(center-4,center,center+4);n=center+7
    a.enable_cameras=True;app=AppLauncher(a).app;finished=False
    try:
        from warehouse_nav.simulation.isaac.cf21c_traffic_env import CounterfactualTrafficEnv
        env=CounterfactualTrafficEnv(a.device,not a.headless,max_steps=max(350,n+1),scene_spec=spec)
        opts=dict(start=m['start'],goal=m['goal'],traffic=track)
        env.reset(seed=m['seed'],options=opts);p0=env.pose().copy();drive_forces=[]
        for _ in range(12):
            if not app.is_running():raise RuntimeError('Interrupted')
            _,_,done,trunc,info=env.step(np.array([.3,0],np.float32));drive_forces.append(float(info['contact_force']))
            if done or trunc:raise RuntimeError('Drive audit terminated')
        drive=float(np.linalg.norm(env.pose()[:2]-p0[:2]))
        drive_error=env.max_nonterminal_tracking_error
        env.reset(seed=m['seed'],options=opts);checks=[]
        for i in range(1,n+1):
            if not app.is_running():raise RuntimeError('Interrupted')
            obs,_,done,trunc,info=env.step(np.zeros(2,np.float32))
            if done or trunc:raise RuntimeError('Stationary audit terminated')
            if i in check_steps:
                K=env.camera.data.intrinsic_matrices[0].detach().cpu().numpy();pos,q=camera_from_robot(env.robot)
                # Tracking holds the cube near upright; projection is a conservative XY AABB audit.
                x=audit_depth(obs['depth'],K,pos,q,actor_box(env.actor_transform),tolerance=.18)
                x.update(step=i,actor_transform=env.actor_transform.tolist());checks.append(x)
        metrics=gate_metrics(env.actor_trace,env.force_trace,checks,drive)
        metrics['gate_pass']=bool(metrics['gate_pass'] and max(drive_forces)<=100 and max(drive_error,env.max_nonterminal_tracking_error)<=.08)
        result=dict(protocol=GATE_PROTOCOL,complete=True,cohort=plan['cohort'],plan_sha256=sha256(a.plan),actor_model=env.ACTOR_MODEL,
            seed=m['seed'],actor_trace=env.actor_trace,force_trace=env.force_trace,camera_checks=checks,drive_forces=drive_forces,
            max_nonterminal_actor_tracking_error_m=max(drive_error,env.max_nonterminal_tracking_error),**metrics)
        atomic_json(a.output,result);print({k:v for k,v in result.items() if k not in ('actor_trace','force_trace','drive_forces')},flush=True)
        if not result['gate_pass']:raise RuntimeError('Actor/camera gate failed; preserve report')
        finished=True
    except BaseException:traceback.print_exc();raise
    finally:close_app(app,a.headless,finished)
if __name__=='__main__':main()
