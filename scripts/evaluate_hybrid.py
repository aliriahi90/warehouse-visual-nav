"""Evaluate identical learned proposals with/without uncertainty and analytic-scan guards."""
import argparse
from isaaclab.app import AppLauncher
from warehouse_nav.simulation.scene_spec import SceneSpec,add_scene_args,scene_from_args,sample_scene_scenario

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",default="configs/collection_v3.yaml")
    p.add_argument("--mode",choices=["raw","uncertainty","shield","hybrid"],required=True)
    p.add_argument("--checkpoint",action="append",required=True);p.add_argument("--calibration",required=True)
    p.add_argument("--samples",type=int,default=6);p.add_argument("--flow-steps",type=int,default=8)
    p.add_argument("--release-ratio",type=float,default=.8);p.add_argument("--hold-steps",type=int,default=3)
    p.add_argument("--sensor-mode",choices=["full","rgb-missing","depth-missing","both-missing"],default="full")
    p.add_argument("--episodes",type=int,default=20);p.add_argument("--seed",type=int,default=20000)
    p.add_argument("--max-steps",type=int,default=1200);p.add_argument("--output",required=True);p.add_argument("--rack-usd")
    p.add_argument("--log-every",type=int,default=100)
    add_scene_args(p);AppLauncher.add_app_launcher_args(p);a=p.parse_args()
    if min(a.episodes,a.max_steps,a.log_every,a.hold_steps)<1 or not 0<a.release_ratio<=1:p.error("Invalid episode or gate settings")
    scene=scene_from_args(a);a.enable_cameras=True;app=AppLauncher(a).app
    try:
        import json,time,hashlib
        from pathlib import Path
        from collections import Counter
        import numpy as np
        import torch
        from warehouse_nav.data.v3_config import read_config
        from warehouse_nav.data.scenario_sampler import schedule
        from warehouse_nav.data.collection_v3 import relative_state
        from warehouse_nav.planning.dwa import Expert,choose
        from warehouse_nav.planning.recovery import feasible,SCALE
        from warehouse_nav.simulation.isaac.navigation_env import WarehouseNavEnv
        from warehouse_nav.simulation.isaac.sensors import scan_static
        from warehouse_nav.uncertainty.statistics import Gate,decide
        from warehouse_nav.uncertainty.predictor import Predictor,validate_calibration,sha256
        out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
        if out.exists():raise FileExistsError(f"Choose a new report path: {out}")
        calibration=json.loads(Path(a.calibration).read_text())
        predictor=Predictor(a.checkpoint,a.device,a.samples,a.flow_steps)
        threshold=validate_calibration(calibration,predictor)
        cfg=read_config(a.config);init=cfg["initialization"]
        env=WarehouseNavEnv(a.device,not a.headless,a.rack_usd,max_steps=a.max_steps,scene_spec=scene)
        scenarios=schedule(cfg["scenario_sampling"],a.episodes,a.seed);rows=[]
        manifest=dict(seed=a.seed,episodes=a.episodes,max_steps=a.max_steps,rack_usd=a.rack_usd,
                      initialization=init,scenario_sampling=cfg["scenario_sampling"],stagnation=cfg["stagnation"],
                      obstacles=env.obstacles,control_hz=cfg["control_hz"])
        if scene!=SceneSpec() or a.challenge_only:manifest.update(scene=scene.metadata(),challenge_only=a.challenge_only)
        scenario_hash=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
        settings=dict(predictor=predictor.identity,calibration_sha256=sha256(a.calibration),threshold=threshold,
                      release_ratio=a.release_ratio,hold_steps=a.hold_steps,guard="static-scan-braking-sweep-v1",
                      fallback="same-waypoint-DWA-with-feasibility-check",aggregation="sample_medoid")
        def save():
            report=dict(policy="uncertainty-evaluation",mode=a.mode,checkpoint=a.checkpoint,seed=a.seed,
                        requested_episodes=a.episodes,sensor_mode=a.sensor_mode,scenario_hash=scenario_hash,
                        manifest=manifest,settings=settings,counts=dict(Counter(r["outcome"] for r in rows)),episodes=rows)
            temp=out.with_suffix(out.suffix+".tmp");temp.write_text(json.dumps(report,indent=2,allow_nan=False));temp.replace(out)
        print(json.dumps(settings),flush=True)
        for i,name in enumerate(scenarios):
            if not app.is_running():break
            seed=a.seed+i;torch.manual_seed(seed)
            s=sample_scene_scenario(scene,seed,name,init,a.challenge_only)
            obs,_=env.reset(seed=seed,options={"start":[*s.start,s.yaw],"goal":s.goal})
            pose=env.pose();start=pose.copy();scan=scan_static(pose,env.obstacles)
            tracker=Expert(s.path);gate=Gate(threshold,a.release_ratio,a.hold_steps)
            length=0.;latency=[];actions=[];trajectory=[pose.tolist()]
            sources=[];reasons=[];scores=[];unsafe=[];gate_active=[]
            outcome="timeout";min_scan=float(scan.min())
            for k in range(a.max_steps):
                if not app.is_running():outcome="interrupted";break
                t=time.perf_counter()
                rgb,depth=obs["rgb"],obs["depth"]
                if a.sensor_mode in ("rgb-missing","both-missing"):rgb=np.zeros_like(rgb)
                if a.sensor_mode in ("depth-missing","both-missing"):depth=np.full_like(depth,20.)
                vel=obs["state"][2:]
                state=relative_state(pose,tracker.waypoint(pose),vel)
                actions_batch,score_batch=predictor.predict(rgb[None],depth[None],state[None])
                proposal=actions_batch[0];score=float(score_batch[0]);uncertain=gate.update(score)
                # For raw/uncertainty-only, scan check is logged but never gates learned control.
                finite=bool(np.isfinite(proposal).all())
                safe=finite and feasible(proposal,scan,vel)
                def fallback():
                    cmd,diag=choose(state[:2],vel,scan)
                    return (cmd/SCALE).astype(np.float32),diag["blocked"]
                action,source,reason=decide(a.mode,proposal if finite else None,uncertain,safe,
                                            fallback,lambda x:feasible(x,scan,vel))
                latency.append(time.perf_counter()-t);actions.append(action.tolist())
                sources.append(source);reasons.append(reason);scores.append(score if np.isfinite(score) else None)
                unsafe.append(not safe);gate_active.append(bool(uncertain))
                obs,_,done,trunc,info=env.step(action);new=info["pose"]
                length+=float(np.linalg.norm(new[:2]-pose[:2]));pose=new;trajectory.append(pose.tolist())
                scan=info["lidar"];min_scan=min(min_scan,float(scan.min()))
                if (k+1)%a.log_every==0:
                    print(f"Episode {i+1}/{a.episodes} step {k+1}/{a.max_steps} distance={np.linalg.norm(s.goal-pose[:2]):.2f}m sources={dict(Counter(sources))}",flush=True)
                if done:outcome="collision" if info["collision"] else "success";break
                if trunc:break
            row=dict(seed=seed,scenario=name,requested_start=[*s.start.tolist(),s.yaw],start=start.tolist(),goal=s.goal.tolist(),
                     outcome=outcome,steps=len(actions),sim_seconds=len(actions)/cfg["control_hz"],path_length=length,
                     planned_length=s.path_length,final_distance=float(np.linalg.norm(s.goal-pose[:2])),
                     min_static_scan_m=min_scan,p95_inference_ms=float(np.percentile(latency,95)*1000) if latency else None,
                     recovery_attempts=0,trajectory=trajectory,commands=actions,
                     controller_sources=sources,intervention_reasons=reasons,disagreement=scores,
                     unsafe_proposal=unsafe,gate_active=gate_active,source_counts=dict(Counter(sources)))
            rows.append(row);save()
            print(f"Episode {i+1}/{a.episodes}: {outcome}, steps={len(actions)}, sources={row['source_counts']}",flush=True)
            if outcome=="interrupted":break
    finally:app.close()
if __name__=="__main__":main()
