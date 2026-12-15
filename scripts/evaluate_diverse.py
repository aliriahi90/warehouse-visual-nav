"""Matched held-out start/goal/heading scenarios; expert or raw student, no noise."""
import argparse
from isaaclab.app import AppLauncher

def main():
    p=argparse.ArgumentParser();p.add_argument("--config",default="configs/collection_v3.yaml")
    p.add_argument("--policy",choices=["expert_v2","expert_v3","bc"],required=True)
    p.add_argument("--checkpoint");p.add_argument("--episodes",type=int,default=20)
    p.add_argument("--seed",type=int,default=10000);p.add_argument("--max-steps",type=int,default=1200)
    p.add_argument("--output",required=True);p.add_argument("--rack-usd")
    AppLauncher.add_app_launcher_args(p);a=p.parse_args()
    if a.policy=="bc" and not a.checkpoint:p.error("--checkpoint required for bc")
    if min(a.episodes,a.max_steps)<1:p.error("positive episodes and max steps required")
    a.enable_cameras=True;app=AppLauncher(a).app
    try:
        import json,time,hashlib
        from pathlib import Path
        from collections import Counter
        import numpy as np
        import torch
        from warehouse_nav.data.v3_config import read_config
        from warehouse_nav.data.scenario_sampler import schedule,ScenarioSampler
        from warehouse_nav.data.collection_v3 import relative_state
        from warehouse_nav.data.trajectory_quality import QualityConfig,StagnationDetector
        from warehouse_nav.planning.astar import Grid
        from warehouse_nav.planning.dwa import Expert
        from warehouse_nav.planning.recovery import RecoveringExpert
        from warehouse_nav.simulation.isaac.navigation_env import WarehouseNavEnv
        from warehouse_nav.simulation.isaac.sensors import scan_static
        cfg=read_config(a.config);init=cfg["initialization"];st=cfg["stagnation"]
        env=WarehouseNavEnv(a.device,not a.headless,a.rack_usd,max_steps=a.max_steps)
        grid=Grid(env.obstacles,inflation=init["obstacle_clearance"])
        scenarios=schedule(cfg["scenario_sampling"],a.episodes,a.seed);rows=[]
        manifest=dict(seed=a.seed,episodes=a.episodes,max_steps=a.max_steps,rack_usd=a.rack_usd,
                      initialization=init,scenario_sampling=cfg["scenario_sampling"],stagnation=st,obstacles=env.obstacles,
                      control_hz=cfg["control_hz"])
        scenario_hash=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
        if a.policy=="bc":
            from warehouse_nav.models.policy import Policy
            ck=torch.load(a.checkpoint,map_location=a.device,weights_only=True)
            model=Policy(**ck["config"]).to(a.device);model.load_state_dict(ck["model"]);model.eval()
        for i,name in enumerate(scenarios):
            if not app.is_running():break
            seed=a.seed+i;torch.manual_seed(seed)
            scenario=ScenarioSampler(grid,seed,init["minimum_goal_distance"],init["random_start"],init["random_heading"]).sample(name)
            obs,_=env.reset(seed=seed,options={"start":[*scenario.start,scenario.yaw],"goal":scenario.goal})
            pose=env.pose();start=pose.copy();scan=scan_static(pose,env.obstacles)
            q=QualityConfig(control_hz=10,**{k:v for k,v in st.items() if k!="enabled"})
            monitor=StagnationDetector(q)
            tracker=RecoveringExpert(scenario.path,Grid(env.obstacles,inflation=.5),scenario.goal,q.max_recovery_attempts) if a.policy=="expert_v3" else Expert(scenario.path)
            length=0.;latency=[];actions=[];trajectory=[pose.tolist()];outcome="timeout";min_scan=12.
            for k in range(a.max_steps):
                if not app.is_running():outcome="interrupted";break
                t=time.perf_counter()
                if a.policy=="bc":
                    # The global planner supplies local waypoints; no expert
                    # action or LiDAR input is used by the student policy.
                    state=relative_state(pose,tracker.waypoint(pose),obs["state"][2:])
                    with torch.inference_mode():
                        action=model.sample(*(torch.as_tensor(x,device=a.device).unsqueeze(0) for x in (obs["rgb"],obs["depth"],state)))[0,0].cpu().numpy()
                else:action,_=tracker.action(pose,obs["state"][2:],scan)
                latency.append(time.perf_counter()-t);actions.append(action.tolist())
                obs,_,done,trunc,info=env.step(action);new=info["pose"]
                length+=float(np.linalg.norm(new[:2]-pose[:2]));pose=new;trajectory.append(pose.tolist())
                scan=info["lidar"];min_scan=min(min_scan,float(scan.min()))
                if done:outcome="collision" if info["collision"] else "success";break
                if trunc:break
                if a.policy=="expert_v3" and st["enabled"]:
                    flag=monitor.update(pose,action)["stagnant"]
                    if flag and not tracker.remaining:
                        if tracker.recover(pose):monitor.reset()
                        else:outcome="stagnation";break
            row=dict(seed=seed,scenario=name,requested_start=[*scenario.start.tolist(),scenario.yaw],start=start.tolist(),goal=scenario.goal.tolist(),outcome=outcome,
                     steps=len(actions),sim_seconds=.1*len(actions),path_length=length,planned_length=scenario.path_length,
                     final_distance=float(np.linalg.norm(scenario.goal-pose[:2])),min_static_scan_m=min_scan,
                     p95_inference_ms=float(np.percentile(latency,95)*1000) if latency else None,
                     recovery_attempts=getattr(tracker,"attempts",0),trajectory=trajectory,commands=actions)
            rows.append(row);print({k:v for k,v in row.items() if k not in ("trajectory","commands")},flush=True)
            out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
            out.write_text(json.dumps(dict(policy=a.policy,checkpoint=a.checkpoint,seed=a.seed,
                requested_episodes=a.episodes,scenario_hash=scenario_hash,manifest=manifest,counts=dict(Counter(r["outcome"] for r in rows)),episodes=rows),indent=2))
            if outcome=="interrupted":break
    finally:app.close()
if __name__=="__main__":main()
