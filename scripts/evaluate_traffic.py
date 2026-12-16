"""Matched dynamic-traffic rollout with vision, snapshot guard, and predictive guard."""
import argparse
from isaaclab.app import AppLauncher
from warehouse_nav.simulation.dynamic_traffic import TRAFFIC_TYPES,make_suite

MODES=("raw","snapshot","predictive","hybrid","expert","expert-predictive")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=MODES,required=True)
    p.add_argument("--checkpoint",action="append");p.add_argument("--calibration")
    p.add_argument("--samples",type=int,default=6);p.add_argument("--flow-steps",type=int,default=8)
    p.add_argument("--release-ratio",type=float,default=.8);p.add_argument("--hold-steps",type=int,default=3)
    p.add_argument("--prediction-horizon",type=float,default=1.5)
    p.add_argument("--episodes",type=int,default=3);p.add_argument("--seed",type=int,default=41000)
    p.add_argument("--types",nargs="+",choices=TRAFFIC_TYPES,default=list(TRAFFIC_TYPES))
    p.add_argument("--max-steps",type=int,default=600);p.add_argument("--log-every",type=int,default=50)
    p.add_argument("--output",required=True);AppLauncher.add_app_launcher_args(p);a=p.parse_args()
    if min(a.episodes,a.max_steps,a.log_every,a.hold_steps)<1 or not 0<a.release_ratio<=1 or not 0<a.prediction_horizon<=5:
        p.error("Invalid evaluation parameters")
    is_expert=a.mode in ("expert","expert-predictive")
    if not is_expert and not (a.checkpoint and a.calibration):p.error("Learned modes require checkpoint and calibration")
    suite=make_suite(a.seed,a.episodes,a.types)
    a.enable_cameras=True;app=AppLauncher(a).app
    try:
        import json,time,hashlib
        from pathlib import Path
        from collections import Counter
        import numpy as np
        import torch
        from warehouse_nav.simulation.scene_spec import SceneSpec
        from warehouse_nav.simulation.dynamic_traffic import ACTOR_SIDE,ACTOR_HEIGHT,ROBOT_RADIUS,ACTOR_RADIUS
        from warehouse_nav.simulation.isaac.traffic_env import TrafficEnv
        from warehouse_nav.planning.dwa import Expert,choose
        from warehouse_nav.planning.recovery import feasible,SCALE
        from warehouse_nav.planning.dynamic_guard import predictive_feasible,constant_velocity_ttc,clearance
        from warehouse_nav.data.collection_v3 import relative_state
        from warehouse_nav.uncertainty.statistics import Gate
        from warehouse_nav.uncertainty.predictor import Predictor,validate_calibration,sha256

        out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
        if out.exists():raise FileExistsError(f"Choose a new output: {out}")
        predictor=None;gate_settings=None
        if not is_expert:
            pred=Predictor(a.checkpoint,a.device,a.samples,a.flow_steps)
            threshold=validate_calibration(json.loads(Path(a.calibration).read_text()),pred)
            predictor=pred
            gate_settings=dict(predictor=pred.identity,calibration_sha256=sha256(a.calibration),threshold=threshold,
                               release_ratio=a.release_ratio,hold_steps=a.hold_steps)
        scene=SceneSpec()
        manifest=dict(version="dynamic-traffic-v1",seed=a.seed,episodes=a.episodes,max_steps=a.max_steps,
                      control_hz=10,physics_hz=60,scene=scene.metadata(),actor_side=ACTOR_SIDE,actor_height=ACTOR_HEIGHT,
                      robot_radius=ROBOT_RADIUS,actor_radius=ACTOR_RADIUS,near_miss_clearance_m=.2,ttc_warning_s=2.,
                      fixtures=[s.metadata() for s in suite])
        scenario_hash=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
        settings=dict(prediction_horizon=a.prediction_horizon,snapshot_guard="static-scan-braking-sweep-v1",
                      predictive_guard="constant-velocity-tracked-disc-v1",fallback="same-waypoint-DWA",
                      actor_observation="privileged physics pose and finite-difference velocity",gate=gate_settings)
        rows=[]
        env=TrafficEnv(a.device,not a.headless,max_steps=a.max_steps,scene_spec=scene)
        def save():
            report=dict(policy="dynamic-traffic",mode=a.mode,checkpoint=a.checkpoint,requested_episodes=a.episodes,
                        scenario_hash=scenario_hash,manifest=manifest,settings=settings,
                        counts=dict(Counter(r["outcome"] for r in rows)),episodes=rows)
            tmp=out.with_suffix(out.suffix+".tmp")
            tmp.write_text(json.dumps(report,indent=2,allow_nan=False));tmp.replace(out)

        for i,s in enumerate(suite):
            if not app.is_running():break
            torch.manual_seed(s.seed)
            obs,info=env.reset(seed=s.seed,options={"start":[*s.start,s.yaw],"goal":s.goal,"traffic":s.track})
            pose=env.pose();start=pose.copy()
            if np.linalg.norm(start[:2]-s.start)>.15:raise RuntimeError("Robot reset outside tolerance")
            tracker=Expert(s.path())
            if not is_expert:gate=Gate(threshold,a.release_ratio,a.hold_steps)
            trajectories=[pose.tolist()];actor_trajectory=[info["actor_xy"].tolist()]
            clearances=[clearance(pose,info["actor_xy"])]
            ttcs=[constant_velocity_ttc(pose,obs["state"][2:],info["actor_xy"],info["actor_velocity"])]
            commands=[];sources=[];reasons=[];scores=[];snapshot_flags=[];predictive_flags=[]
            latency=[];actor_velocities=[info["actor_velocity"].tolist()]
            length=0.;min_scan=float(info["static_lidar"].min());outcome="timeout";peak_force=0.
            for k in range(a.max_steps):
                if not app.is_running():outcome="interrupted";break
                t=time.perf_counter();vel=obs["state"][2:]
                state=relative_state(pose,tracker.waypoint(pose),vel)
                scan=info["lidar"];static=info["static_lidar"];actor=info["actor_xy"];av=info["actor_velocity"]
                def dwa():
                    cmd,diag=choose(state[:2],vel,scan)
                    return (cmd/SCALE).astype(np.float32),diag["blocked"]
                def snapshot(cmd):
                    return bool(np.isfinite(cmd).all() and feasible(cmd,scan,vel))
                def predictive(cmd):
                    return bool(predictive_feasible(cmd,static,pose,vel,actor,av,a.prediction_horizon))
                score=None;uncertain=False;blocked=False
                if is_expert:
                    proposal,blocked=dwa()
                else:
                    proposal_batch,score_batch=predictor.predict(obs["rgb"][None],obs["depth"][None],state[None])
                    proposal=proposal_batch[0];score=float(score_batch[0]);uncertain=gate.update(score)
                finite=bool(np.isfinite(proposal).all())
                ss=finite and snapshot(proposal);ps=finite and predictive(proposal)
                source="expert" if is_expert else "learned";reason="none";action=proposal
                if not finite:
                    action=np.zeros(2,np.float32);source="stop";reason="invalid_prediction"
                elif is_expert:
                    if blocked or (a.mode=="expert-predictive" and not ps):
                        action=np.zeros(2,np.float32);source="stop";reason="blocked" if blocked else "predictive"
                else:
                    snap_trigger=a.mode=="snapshot" and not ss
                    pred_trigger=a.mode in ("predictive","hybrid") and not ps
                    unc_trigger=a.mode=="hybrid" and uncertain
                    if snap_trigger or pred_trigger or unc_trigger:
                        reason="both" if pred_trigger and unc_trigger else "uncertainty" if unc_trigger else "predictive" if pred_trigger else "snapshot"
                        candidate,blocked=dwa()
                        guard=snapshot if a.mode=="snapshot" else predictive
                        if blocked or not guard(candidate):
                            action=np.zeros(2,np.float32);source="stop"
                        else:action=candidate;source="fallback"
                latency.append(time.perf_counter()-t)
                commands.append(action.tolist());sources.append(source);reasons.append(reason)
                scores.append(score if score is not None and np.isfinite(score) else None)
                snapshot_flags.append(not ss);predictive_flags.append(not ps)
                obs,_,done,trunc,info=env.step(action)
                new=info["pose"];length+=float(np.linalg.norm(new[:2]-pose[:2]));pose=new
                trajectories.append(pose.tolist());actor_trajectory.append(info["actor_xy"].tolist())
                actor_velocities.append(info["actor_velocity"].tolist())
                clearances.append(clearance(pose,info["actor_xy"]))
                ttcs.append(constant_velocity_ttc(pose,obs["state"][2:],info["actor_xy"],info["actor_velocity"]))
                min_scan=min(min_scan,float(info["static_lidar"].min()));peak_force=max(peak_force,float(info["contact_force"]))
                if (k+1)%a.log_every==0:
                    print(f"Episode {i+1}/{a.episodes} {s.name} step {k+1}/{a.max_steps}: distance={np.linalg.norm(np.asarray(s.goal)-pose[:2]):.2f} actor_clearance={clearances[-1]:.2f} sources={dict(Counter(sources))}",flush=True)
                if done:outcome="collision" if info["collision"] else "success";break
                if trunc:break
            n=len(commands);valid_ttc=[x for x in ttcs if x is not None]
            row=dict(seed=s.seed,scenario=s.name,fixture=s.metadata(),requested_start=[*s.start,s.yaw],start=start.tolist(),
                     goal=list(s.goal),planned_length=s.length,outcome=outcome,steps=n,sim_seconds=n*.1,path_length=length,
                     final_distance=float(np.linalg.norm(np.asarray(s.goal)-pose[:2])),min_static_scan_m=min_scan,
                     p95_inference_ms=float(np.percentile(latency,95)*1000) if latency else None,
                     recovery_attempts=0,trajectory=trajectories,commands=commands,actor_trajectory=actor_trajectory,
                     actor_velocities=actor_velocities,traffic_clearance_m=clearances,ttc_s=ttcs,
                     min_traffic_clearance_m=min(clearances),min_ttc_s=min(valid_ttc) if valid_ttc else None,
                     near_miss=any(x<.2 for x in clearances),disc_overlap=any(x<=0 for x in clearances),
                     ttc_warning_steps=sum(x is not None and x<2. for x in ttcs[1:]),max_contact_force=peak_force,
                     max_actor_tracking_error_m=env.max_tracking_error,controller_sources=sources,
                     intervention_reasons=reasons,disagreement=scores,snapshot_unsafe=snapshot_flags,
                     predictive_unsafe=predictive_flags,source_counts=dict(Counter(sources)))
            rows.append(row);save()
            print(f"Episode {i+1}/{a.episodes}: {s.name} {outcome}, steps={n}, clearance={min(clearances):.2f}m, sources={row['source_counts']}",flush=True)
            if outcome=="interrupted":break
    finally:app.close()
if __name__=="__main__":main()
