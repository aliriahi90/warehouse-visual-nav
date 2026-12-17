"""Matched closed-loop scenarios, scene stress tests and raw BC/PPO evaluation."""
import argparse
from scripts.traffic_shutdown import close_app
from isaaclab.app import AppLauncher
from warehouse_nav.simulation.scene_spec import SceneSpec,add_scene_args,scene_from_args,sample_scene_scenario

def main():
    p=argparse.ArgumentParser();p.add_argument("--config",default="configs/collection_v3.yaml")
    p.add_argument("--policy",choices=["expert_v2","expert_v3","bc","ppo","ppo13"],required=True)
    p.add_argument("--checkpoint");p.add_argument("--ppo-checkpoint");p.add_argument("--sensor-mode",choices=["full","rgb-missing","depth-missing","both-missing"],default="full");p.add_argument("--episodes",type=int,default=20)
    p.add_argument("--seed",type=int,default=10000);p.add_argument("--max-steps",type=int,default=1200)
    p.add_argument("--output",required=True);p.add_argument("--rack-usd")
    p.add_argument("--action-samples",type=int,default=1,help="Generative first-action medoid from N samples")
    p.add_argument("--actor-init",help="Phase 13 actor bundle")
    p.add_argument("--execute-steps",type=int,default=1,help="Replan after K predicted commands")
    p.add_argument("--history-mode",choices=["trained","past","repeat"],default="trained")
    add_scene_args(p);AppLauncher.add_app_launcher_args(p);a=p.parse_args()
    scene=scene_from_args(a)
    if a.policy in ("bc","ppo","ppo13") and not a.checkpoint:p.error("--checkpoint required for bc/ppo")
    if a.policy in ("ppo","ppo13") and not a.ppo_checkpoint:p.error("--ppo-checkpoint required for ppo")
    if a.policy=="ppo13" and not a.actor_init:p.error("--actor-init required for ppo13")
    if min(a.episodes,a.max_steps,a.action_samples)<1:p.error("positive episodes and max steps required")
    if a.execute_steps<1:p.error("Positive execution horizon required")
    if a.policy!="bc" and (a.execute_steps!=1 or a.history_mode!="trained"):p.error("History and chunk execution are BC-only")
    a.enable_cameras=True;app=AppLauncher(a).app
    success=False
    try:
        import json,time,hashlib
        from pathlib import Path
        from collections import Counter
        import numpy as np
        import torch
        from warehouse_nav.data.v3_config import read_config
        from warehouse_nav.data.scenario_sampler import schedule,ScenarioSampler
        from warehouse_nav.data.collection_v3 import relative_state
        from warehouse_nav.data.temporal import ObservationHistory,ActionChunk
        from warehouse_nav.data.trajectory_quality import QualityConfig,StagnationDetector
        from warehouse_nav.planning.astar import Grid
        from warehouse_nav.planning.dwa import Expert
        from warehouse_nav.planning.recovery import RecoveringExpert
        from warehouse_nav.simulation.isaac.navigation_env import WarehouseNavEnv
        from warehouse_nav.simulation.isaac.sensors import scan_static
        out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
        if out.exists():raise FileExistsError(out)
        cfg=read_config(a.config);init=cfg["initialization"];st=cfg["stagnation"]
        env=WarehouseNavEnv(a.device,not a.headless,a.rack_usd,max_steps=a.max_steps,scene_spec=scene)
        scenarios=schedule(cfg["scenario_sampling"],a.episodes,a.seed);rows=[]
        manifest=dict(seed=a.seed,episodes=a.episodes,max_steps=a.max_steps,rack_usd=a.rack_usd,
                      initialization=init,scenario_sampling=cfg["scenario_sampling"],stagnation=st,obstacles=env.obstacles,
                      control_hz=cfg["control_hz"])
        # Preserve exact legacy hash for default scene, allowing comparison with existing pilot.
        if scene!=SceneSpec() or a.challenge_only:
            manifest.update(scene=scene.metadata(),challenge_only=a.challenge_only)
        if a.action_samples!=1:manifest["action_samples"]=a.action_samples
        scenario_hash=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
        policy_settings={}
        if a.policy=="bc":
            from warehouse_nav.models.policy import Policy
            ck=torch.load(a.checkpoint,map_location=a.device,weights_only=True)
            model=Policy(**ck["config"]).to(a.device);model.load_state_dict(ck["model"]);model.eval()
            if model.history>1 and cfg["control_hz"]!=10:raise ValueError("Temporal policy expects 10 Hz observations")
            history_mode=ck.get("training",{}).get("history_mode","past") if a.history_mode=="trained" else a.history_mode
            history=ObservationHistory(model.history,model.history_stride,history_mode)
            chunk=ActionChunk(a.execute_steps,model.horizon)
            with open(a.checkpoint,"rb") as f:checkpoint_hash=hashlib.file_digest(f,"sha256").hexdigest()
            policy_settings=dict(history=model.history,history_stride=model.history_stride,history_mode=history_mode,
                prediction_horizon=model.horizon,execute_steps=a.execute_steps,checkpoint_sha256=checkpoint_hash)
        elif a.policy=="ppo":
            from stable_baselines3 import PPO
            from warehouse_nav.rl.residual import FrozenBC
            from warehouse_nav.rl.common import compose_action
            ppo_path=Path(a.ppo_checkpoint)
            if ppo_path.suffix!=".zip":ppo_path=Path(str(ppo_path)+".zip")
            ppo_meta=json.loads(ppo_path.with_suffix(".meta.json").read_text())
            if ppo_meta.get("version")!="residual-ppo-v2":raise ValueError("Expected PPO v2 metadata")
            base=FrozenBC(a.checkpoint,a.device)
            if base.sha!=ppo_meta["base_sha256"] or base.dim!=ppo_meta["feature_dim"]:raise ValueError("PPO base checkpoint mismatch")
            ppo=PPO.load(str(ppo_path),device="cpu")
        elif a.policy=="ppo13":
            from stable_baselines3 import PPO
            from warehouse_nav.rl.ppo13 import FrozenContext,ActorBundle
            from warehouse_nav.rl.ppo13_common import VERSION,sha256,init_metadata_valid,validate_disjoint
            if cfg["control_hz"]!=10:raise ValueError("Phase13 expects 10 Hz")
            encoder=FrozenContext(a.checkpoint,a.device);bundle=ActorBundle(a.actor_init,encoder)
            ppo_path=Path(a.ppo_checkpoint)
            if ppo_path.suffix!=".zip":ppo_path=Path(str(ppo_path)+".zip")
            ppo_meta=json.loads(ppo_path.with_suffix(".meta.json").read_text())
            if ppo_meta["version"]!=VERSION or ppo_meta["encoder_sha256"]!=encoder.sha or ppo_meta["actor_init_sha256"]!=bundle.sha or ppo_meta["feature_dim"]!=encoder.dim or ppo_meta["checkpoint_sha256"]!=sha256(ppo_path):
                raise ValueError("PPO13 artifact mismatch")
            init_metadata_valid(bundle.meta,encoder.sha,ppo_meta["seed"])
            validate_disjoint(ppo_meta["scenario_seed"],ppo_meta["scenario_count"],a.seed,a.episodes)
            ppo=PPO.load(str(ppo_path),device="cpu")
            if ppo.num_timesteps!=ppo_meta["actual_steps"]:raise ValueError("PPO13 step count mismatch")
            policy_settings=dict(mode=ppo_meta["mode"],actual_steps=ppo_meta["actual_steps"],train_seed=ppo_meta["seed"],
                checkpoint_sha256=ppo_meta["checkpoint_sha256"],encoder_sha256=encoder.sha,actor_init_sha256=bundle.sha)
        for i,name in enumerate(scenarios):
            if not app.is_running():break
            seed=a.seed+i;torch.manual_seed(seed)
            scenario=sample_scene_scenario(scene,seed,name,init,a.challenge_only)
            obs,_=env.reset(seed=seed,options={"start":[*scenario.start,scenario.yaw],"goal":scenario.goal})
            pose=env.pose();start=pose.copy();scan=scan_static(pose,env.obstacles)
            q=QualityConfig(control_hz=10,**{k:v for k,v in st.items() if k!="enabled"})
            monitor=StagnationDetector(q)
            tracker=RecoveringExpert(scenario.path,Grid(env.obstacles,inflation=.5),scenario.goal,q.max_recovery_attempts) if a.policy=="expert_v3" else Expert(scenario.path)
            if a.policy=="bc":history.reset();chunk.reset()
            elif a.policy=="ppo13":encoder.reset()
            length=0.;latency=[];plan_latency=[];actions=[];trajectory=[pose.tolist()];outcome="timeout";min_scan=12.
            for k in range(a.max_steps):
                if not app.is_running():outcome="interrupted";break
                t=time.perf_counter()
                policy_obs=obs
                if a.sensor_mode!="full" and a.policy in ("bc","ppo","ppo13"):
                    policy_obs=dict(obs)
                    if a.sensor_mode in ("rgb-missing","both-missing"):policy_obs["rgb"]=np.zeros_like(obs["rgb"])
                    if a.sensor_mode in ("depth-missing","both-missing"):policy_obs["depth"]=np.full_like(obs["depth"],20.)
                if a.policy=="bc":
                    # The global planner supplies local waypoints; no expert
                    # action or LiDAR input is used by the student policy.
                    state=relative_state(pose,tracker.waypoint(pose),obs["state"][2:])
                    history.append(policy_obs["rgb"],policy_obs["depth"],state)
                    if chunk.needs_plan:
                        plan_start=time.perf_counter()
                        with torch.inference_mode():
                            inputs=tuple(torch.as_tensor(x,device=a.device).unsqueeze(0) for x in history.inputs())
                            if a.action_samples==1 or model.head=="deterministic":
                                plan=model.sample(*inputs)[0]
                            else:
                                context=model.context(*inputs).expand(a.action_samples,-1,-1)
                                candidates=model.sample_from_context(context)
                                prefix=candidates[:,:a.execute_steps].flatten(1)
                                plan=candidates[torch.cdist(prefix,prefix).mean(1).argmin()]
                            chunk.load(plan.cpu().numpy())
                        plan_latency.append(time.perf_counter()-plan_start)
                    action=chunk.pop()
                elif a.policy=="ppo":
                    features,base_action=base.features(policy_obs,pose,tracker)
                    proposal,_=ppo.predict(features,deterministic=True)
                    action=compose_action(base_action,proposal,ppo_meta["mode"],ppo_meta["scale"])
                elif a.policy=="ppo13":
                    features=bundle.features(encoder.observation(policy_obs,pose,tracker))
                    proposal,_=ppo.predict(features,deterministic=True)
                    action=bundle.command(features,proposal,ppo_meta["mode"],ppo_meta["scale"])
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
            if a.policy=="bc":
                row.update(plan_calls=chunk.plan_calls,plan_calls_per_sim_second=chunk.plan_calls/max(.1,len(actions)*.1),
                    mean_plan_ms=float(np.mean(plan_latency)*1000) if plan_latency else None,
                    p95_plan_ms=float(np.percentile(plan_latency,95)*1000) if plan_latency else None,
                    mean_policy_ms_per_step=float(np.mean(latency)*1000) if latency else None)
            rows.append(row);print({k:v for k,v in row.items() if k not in ("trajectory","commands")},flush=True)
            tmp=out.with_suffix(out.suffix+".tmp")
            tmp.write_text(json.dumps(dict(policy=a.policy,checkpoint=a.checkpoint,seed=a.seed,action_samples=a.action_samples,
                policy_settings=policy_settings,requested_episodes=a.episodes,ppo_checkpoint=a.ppo_checkpoint,actor_init=a.actor_init,sensor_mode=a.sensor_mode,scenario_hash=scenario_hash,manifest=manifest,counts=dict(Counter(r["outcome"] for r in rows)),episodes=rows),indent=2,allow_nan=False))
            tmp.replace(out)
            if outcome=="interrupted":break
        if len(rows)!=a.episodes or any(r["outcome"]=="interrupted" for r in rows):raise RuntimeError("Incomplete evaluation")
        print(f"All {len(rows)} episodes committed: {out}",flush=True);success=True
    except BaseException:
        import traceback;traceback.print_exc();raise
    finally:close_app(app,a.headless,success)
if __name__=="__main__":main()
