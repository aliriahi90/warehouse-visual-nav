"""Isaac-only smoke test of kinematic tracking, camera and moving scan proxy."""
import argparse
from isaaclab.app import AppLauncher

def main():
    p=argparse.ArgumentParser();p.add_argument("--steps",type=int,default=80);AppLauncher.add_app_launcher_args(p);a=p.parse_args()
    if a.steps<80:p.error("Use at least 80 steps to test a completed crossing")
    a.enable_cameras=True;app=AppLauncher(a).app
    try:
        import numpy as np
        from warehouse_nav.simulation.dynamic_traffic import make_scenario
        from warehouse_nav.simulation.isaac.traffic_env import TrafficEnv
        s=make_scenario(41000,"crossing")
        env=TrafficEnv(a.device,not a.headless,max_steps=a.steps)
        obs,info=env.reset(seed=s.seed,options={"start":[*s.start,s.yaw],"goal":s.goal,"traffic":s.track})
        initial=info["actor_xy"].copy();motion=False;scan_changed=False
        print("Initial actor:",initial.tolist(),flush=True)
        for k in range(a.steps):
            if not app.is_running():raise RuntimeError("Smoke test interrupted")
            obs,_,done,_,info=env.step(np.zeros(2,np.float32))
            motion|=bool(np.linalg.norm(info["actor_xy"]-initial)>1.)
            scan_changed|=bool(np.any(info["lidar"]<info["static_lidar"]-.05))
            if done:raise RuntimeError("Unexpected termination with stationary robot")
            if k%20==0:print(f"Step {k}: actor={info['actor_xy'].tolist()} velocity={info['actor_velocity'].tolist()}",flush=True)
        assert motion,"Actor did not travel"
        assert scan_changed,"Moving actor did not appear in scan proxy"
        assert obs["rgb"].shape==(224,224,3) and obs["depth"].shape==(224,224,1),"Invalid camera"
        print(f"[PASS] Traffic motion, scan and camera shape; max tracking error {env.max_tracking_error:.4f}m",flush=True)
    finally:app.close()
if __name__=="__main__":main()
