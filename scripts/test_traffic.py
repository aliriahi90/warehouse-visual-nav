"""Gate benchmark on open-loop AMR drive, actor tracking and camera validity."""
import argparse
from isaaclab.app import AppLauncher
from scripts.traffic_shutdown import close_app

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--steps",type=int,default=80)
    p.add_argument("--output",default=None)
    AppLauncher.add_app_launcher_args(p);p.set_defaults(device="cuda:0");a=p.parse_args()
    if a.steps<80:p.error("Use at least 80 steps to test a completed crossing")
    print(f"[traffic] Launching Isaac with physics on {a.device} and cameras enabled...",flush=True)
    a.enable_cameras=True;app=AppLauncher(a).app
    success=False
    try:
        import json
        from pathlib import Path
        import numpy as np
        from warehouse_nav.simulation.dynamic_traffic import make_scenario
        from warehouse_nav.simulation.isaac.traffic_env import TrafficEnv
        s=make_scenario(41000,"crossing")
        env=TrafficEnv(a.device,not a.headless,max_steps=max(a.steps,30))
        opts={"start":[*s.start,s.yaw],"goal":s.goal,"traffic":s.track}
        obs,info=env.reset(seed=s.seed,options=opts)
        start=env.pose()[:2].copy()
        raw_start=env.robot.root_physx_view.get_root_transforms()[0,:2].detach().cpu().numpy().copy()
        out=Path(a.output) if a.output else None
        if out and out.exists():raise FileExistsError(out)
        report=dict(physics_device=a.device,actor_model=env.ACTOR_MODEL,passed=False)
        def save():
            if out:
                out.parent.mkdir(parents=True,exist_ok=True)
                tmp=out.with_suffix(out.suffix+".tmp")
                tmp.write_text(json.dumps(report,indent=2,allow_nan=False))
                tmp.replace(out)
        print("[preflight] Open-loop forward command 0.3 for 30 control steps",flush=True)
        for k in range(30):
            if not app.is_running():raise RuntimeError("Smoke test interrupted")
            _,_,done,_,_=env.step(np.array([.3,0],np.float32))
            if done:raise RuntimeError("Unexpected termination in forward drive")
            if (k+1)%10==0:print(f"[preflight] drive step {k+1}: displacement={np.linalg.norm(env.pose()[:2]-start):.3f}m",flush=True)
        displacement=float(np.linalg.norm(env.pose()[:2]-start))
        raw_end=env.robot.root_physx_view.get_root_transforms()[0,:2].detach().cpu().numpy()
        direct=float(np.linalg.norm(raw_end-raw_start))
        report.update(robot_displacement_m=displacement,direct_physx_displacement_m=direct)
        save()
        if not displacement>.1 or abs(direct-displacement)>.05:
            raise RuntimeError(f"Ground locomotion failed: cached={displacement:.6f}m, PhysX={direct:.6f}m. Do not run benchmark.")
        print(f"[PASS] Robot ground motion: {displacement:.3f}m (direct {direct:.3f}m)",flush=True)
        obs,info=env.reset(seed=s.seed,options=opts)
        initial=info["actor_xy"].copy();motion=False;scan_changed=False
        max_travel=0.
        for k in range(a.steps):
            if not app.is_running():raise RuntimeError("Smoke test interrupted")
            obs,_,done,_,info=env.step(np.zeros(2,np.float32))
            max_travel=max(max_travel,float(np.linalg.norm(info["actor_xy"]-initial)))
            motion|=bool(max_travel>1.)
            scan_changed|=bool(np.any(info["lidar"]<info["static_lidar"]-.05))
            if done:raise RuntimeError("Unexpected termination with stationary robot")
            if k%20==0:print(f"[preflight] Actor step {k}: xy={info['actor_xy'].tolist()}",flush=True)
        valid_camera=(obs["rgb"].shape==(224,224,3) and obs["depth"].shape==(224,224,1)
                      and np.isfinite(obs["depth"]).all() and np.any(obs["depth"]<20.))
        report.update(actor_travel_m=max_travel,scan_changed=scan_changed,valid_camera=bool(valid_camera),
                      max_actor_tracking_error_m=env.max_tracking_error,passed=bool(motion and scan_changed and valid_camera))
        save()
        if not report["passed"]:raise RuntimeError("Actor motion, scan or camera failed")
        print(f"[PASS] Traffic motion, scan and camera; max tracking error {env.max_tracking_error:.4f}m",flush=True)
        success=True
    except BaseException:
        import traceback
        traceback.print_exc()
        raise
    finally:
        close_app(app,a.headless,success)
if __name__=="__main__":main()
