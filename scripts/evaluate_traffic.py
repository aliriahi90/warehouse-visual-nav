"""Matched dynamic-traffic rollout with vision, snapshot guard, and predictive guard."""
import argparse
from scripts.traffic_shutdown import close_app
from isaaclab.app import AppLauncher
from warehouse_nav.simulation.dynamic_traffic import TRAFFIC_TYPES,make_suite

MODES=("raw","snapshot","predictive","hybrid","expert","expert-predictive","yielding","hybrid-yielding","expert-yielding","estimated-yielding","estimated-hybrid-yielding","expert-estimated-yielding","oracle-rgbd-yielding","oracle-rgbd-hybrid-yielding")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=MODES,required=True)
    p.add_argument("--checkpoint",action="append");p.add_argument("--calibration")
    p.add_argument("--samples",type=int,default=6);p.add_argument("--flow-steps",type=int,default=8)
    p.add_argument("--release-ratio",type=float,default=.8);p.add_argument("--hold-steps",type=int,default=3)
    p.add_argument("--prediction-horizon",type=float,default=1.5)
    p.add_argument("--shadow-rgbd",action="store_true",help="Log image-only actor estimates; never use them for control")
    p.add_argument("--actor-color",choices=["red","blue","green","yellow","purple","gray","white","teal"],default="red")
    p.add_argument("--lighting",choices=["normal","dim","bright"],default="normal")
    p.add_argument("--detector-checkpoint",help="Phase 10 learned RGB-D segmentation checkpoint for estimated modes")
    p.add_argument("--shadow-checkpoint",help="Optional learned RGB-D mask model; shadow only")
    p.add_argument("--episodes",type=int,default=3);p.add_argument("--seed",type=int,default=41000)
    p.add_argument("--types",nargs="+",choices=TRAFFIC_TYPES,default=list(TRAFFIC_TYPES))
    p.add_argument("--max-steps",type=int,default=600);p.add_argument("--log-every",type=int,default=50)
    p.add_argument("--policy-device",default="cuda:0",help="PyTorch inference device, independent of the physics device")
    p.add_argument("--output",required=True);AppLauncher.add_app_launcher_args(p);p.set_defaults(device="cuda:0");a=p.parse_args()
    if min(a.episodes,a.max_steps,a.log_every,a.hold_steps)<1 or not 0<a.release_ratio<=1 or not 0<a.prediction_horizon<=5:
        p.error("Invalid evaluation parameters")
    if a.shadow_checkpoint and not a.shadow_rgbd:p.error("--shadow-checkpoint requires --shadow-rgbd")
    is_expert=a.mode.startswith("expert")
    estimated_mode="estimated" in a.mode
    oracle_depth_mode=a.mode.startswith("oracle-rgbd")
    depth_control=estimated_mode or oracle_depth_mode
    yielding_mode=a.mode in ("yielding","hybrid-yielding","expert-yielding") or depth_control
    if estimated_mode and not a.detector_checkpoint:p.error("Estimated control needs --detector-checkpoint")
    if not is_expert and not (a.checkpoint and a.calibration):p.error("Learned modes require checkpoint and calibration")
    suite=make_suite(a.seed,a.episodes,a.types)
    print(f"[traffic] Launching Isaac with physics on {a.device} and cameras enabled...",flush=True)
    a.enable_cameras=True;app=AppLauncher(a).app
    print("[traffic] Isaac app initialized.",flush=True)
    success=False
    try:
        import json,time,hashlib
        from pathlib import Path
        from collections import Counter
        import numpy as np
        import torch
        from warehouse_nav.simulation.scene_spec import SceneSpec
        from warehouse_nav.simulation.dynamic_traffic import ACTOR_SIDE,ACTOR_HEIGHT,ROBOT_RADIUS,ACTOR_RADIUS
        from warehouse_nav.simulation.isaac.traffic_env import TrafficEnv
        from warehouse_nav.simulation.traffic_motion import ACTOR_MASS,XY_SPEED_MARGIN,Z_SPEED_LIMIT,ANGULAR_SPEED_LIMIT,ANGULAR_GAIN
        from warehouse_nav.planning.dwa import Expert,choose
        from warehouse_nav.planning.recovery import feasible,SCALE
        from warehouse_nav.planning.dynamic_guard import predictive_feasible,constant_velocity_ttc,clearance
        from warehouse_nav.planning.yielding_guard import YieldConfig,choose_yielding
        from warehouse_nav.planning.estimated_guard import EstimatedGuardCfg,depth_scan,control_estimated
        from warehouse_nav.perception.rgbd_tracker import CVTracker,detect_red_box,rotation_wxyz
        from warehouse_nav.data.collection_v3 import relative_state
        from warehouse_nav.uncertainty.statistics import Gate
        from warehouse_nav.uncertainty.predictor import Predictor,validate_calibration,sha256

        out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
        if out.exists():raise FileExistsError(f"Choose a new output: {out}")
        predictor=None;gate_settings=None
        if not is_expert:
            policy_device=torch.device(a.policy_device)
            if policy_device.type not in ("cpu","cuda"):
                raise ValueError("--policy-device must be cpu or cuda[:index]")
            if policy_device.type=="cuda":
                if not torch.cuda.is_available():raise RuntimeError("CUDA inference unavailable; use --policy-device cpu if intended")
                if policy_device.index is None:policy_device=torch.device("cuda:0")
                if policy_device.index>=torch.cuda.device_count():raise RuntimeError("Requested CUDA device does not exist")
            print(f"[traffic] Loading policy on {policy_device}...",flush=True)
            pred=Predictor(a.checkpoint,str(policy_device),a.samples,a.flow_steps)
            print("[traffic] Policy loaded.",flush=True)
            threshold=validate_calibration(json.loads(Path(a.calibration).read_text()),pred)
            predictor=pred
            gate_settings=dict(predictor=pred.identity,calibration_sha256=sha256(a.calibration),threshold=threshold,
                               release_ratio=a.release_ratio,hold_steps=a.hold_steps,policy_device=str(policy_device))
        from warehouse_nav.perception.annotations import COLORS
        scene=SceneSpec(lighting=a.lighting)
        manifest=dict(version="dynamic-traffic-v2-velocity",physics_device=a.device,actor_model=TrafficEnv.ACTOR_MODEL,
                      actor_mass_kg=ACTOR_MASS,actor_velocity_settings=dict(xy_speed_margin=XY_SPEED_MARGIN,z_speed_limit=Z_SPEED_LIMIT,angular_speed_limit=ANGULAR_SPEED_LIMIT,angular_gain=ANGULAR_GAIN),seed=a.seed,episodes=a.episodes,max_steps=a.max_steps,
                      control_hz=10,physics_hz=60,scene=scene.metadata(),actor_side=ACTOR_SIDE,actor_height=ACTOR_HEIGHT,
                      robot_radius=ROBOT_RADIUS,actor_radius=ACTOR_RADIUS,near_miss_clearance_m=.2,ttc_warning_s=2.,
                      fixtures=[s.metadata() for s in suite])
        if a.actor_color!="red" or a.lighting!="normal":manifest.update(actor_color=a.actor_color,actor_rgb=COLORS[a.actor_color])
        scenario_hash=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
        learned_shadow=None
        if a.shadow_checkpoint:
            from warehouse_nav.perception.mask_model import LearnedMaskDetector
            learned_shadow=LearnedMaskDetector(a.shadow_checkpoint,a.policy_device)
        yield_cfg=YieldConfig();est_cfg=EstimatedGuardCfg()
        estimated_detector=None
        if estimated_mode:
            from warehouse_nav.perception.mask_model import LearnedMaskDetector
            estimated_detector=LearnedMaskDetector(a.detector_checkpoint,a.policy_device)
        detector_sha=sha256(a.detector_checkpoint) if a.detector_checkpoint else None
        settings=dict(yielding_guard=yield_cfg.metadata(),shadow_rgbd=bool(a.shadow_rgbd),shadow_checkpoint_sha256=sha256(a.shadow_checkpoint) if a.shadow_checkpoint else None,prediction_horizon=a.prediction_horizon,snapshot_guard="static-scan-braking-sweep-v1",
                      predictive_guard="constant-velocity-tracked-disc-v1",fallback="same-waypoint-DWA",
                      actor_observation="RGB-D learned mask + depth geometry + CV track; no dynamic truth in control" if estimated_mode else "privileged dynamics with identical depth guard" if oracle_depth_mode else "privileged physics pose and finite-difference velocity",gate=gate_settings)
        if detector_sha or depth_control:
            settings.update(estimated_guard=est_cfg.metadata(),detector_checkpoint_sha256=detector_sha)
        rows=[]
        env=TrafficEnv(a.device,not a.headless,max_steps=a.max_steps,scene_spec=scene,actor_color=COLORS[a.actor_color] if a.actor_color!="red" else (.9,.18,.08))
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
            shadow_filter=CVTracker();shadow_rows=[];yield_rows=[];shadow_debug=set()
            live_filter=CVTracker();live_rows=[]
            def shadow_record(obs,info):
                # Camera pose/intrinsics are simulated ego localization/calibration.
                # Never send privileged actor state into detector/filter.
                camera=env.camera.data
                K=camera.intrinsic_matrices[0].detach().cpu().numpy()
                pos=camera.pos_w[0].detach().cpu().numpy()
                q=camera.quat_w_ros[0].detach().cpu().numpy()
                begin=time.perf_counter()
                detection,mask=(learned_shadow.detect(obs["rgb"],obs["depth"],K,pos,q) if learned_shadow else detect_red_box(obs["rgb"],obs["depth"],K,pos,q))
                estimate=shadow_filter.step(detection)
                estimate["latency_ms"]=(time.perf_counter()-begin)*1000
                estimate["detected"]=detection is not None
                estimate["bbox"]=list(detection.bbox) if detection is not None else None
                # Ground truth is used strictly AFTER estimation, for scoring.
                gt=np.asarray(info["actor_xy"]);av=np.asarray(info["actor_velocity"])
                optical=(np.r_[gt,ACTOR_HEIGHT/2+.025]-pos)@rotation_wxyz(q)
                visible=False
                if .15<optical[2]<12.:
                    pixel=K@optical;pixel=pixel[:2]/pixel[2]
                    h,w=obs["depth"].shape[:2]
                    visible=bool(0<=pixel[0]<w and 0<=pixel[1]<h)
                estimate["gt_center_in_fov_12m"]=visible
                estimate["gt_range_m"]=float(np.linalg.norm(gt-pos[:2]))
                estimate["position_error_m"]=None if estimate["xy"] is None else float(np.linalg.norm(np.asarray(estimate["xy"])-gt))
                estimate["velocity_error_mps"]=None if estimate["velocity"] is None else float(np.linalg.norm(np.asarray(estimate["velocity"])-av))
                # Save a few diagnostic frames only, not a full video.
                tags=[]
                if visible:tags.append("fov")
                if detection is not None:tags.append("detection")
                if visible and estimate["gt_range_m"]<4.:tags.append("near")
                for tag in tags:
                    if tag in shadow_debug:continue
                    from PIL import Image
                    debug=out.parent/(out.stem+"_rgbd_debug")
                    debug.mkdir(exist_ok=True)
                    overlay=np.asarray(obs["rgb"]).copy();overlay[mask]=[255,0,255]
                    Image.fromarray(np.concatenate([obs["rgb"],overlay],axis=1)).save(debug/f"{s.seed}_{tag}.png")
                    shadow_debug.add(tag)
                return estimate
            latency=[];actor_velocities=[info["actor_velocity"].tolist()]
            length=0.;min_scan=float(info["static_lidar"].min());outcome="timeout";peak_force=0.
            for k in range(a.max_steps):
                if not app.is_running():outcome="interrupted";break
                t=time.perf_counter();vel=obs["state"][2:]
                state=relative_state(pose,tracker.waypoint(pose),vel)
                scan=info["lidar"];static=info["static_lidar"];actor=info["actor_xy"];av=info["actor_velocity"]
                def dwa(use_static=False):
                    cmd,diag=choose(state[:2],vel,static if use_static else scan)
                    return (cmd/SCALE).astype(np.float32),diag["blocked"]
                def snapshot(cmd):
                    return bool(np.isfinite(cmd).all() and feasible(cmd,scan,vel))
                def predictive(cmd):
                    return bool(predictive_feasible(cmd,static,pose,vel,actor,av,a.prediction_horizon))
                if a.shadow_rgbd:
                    shadow_rows.append(shadow_record(obs,info));t=time.perf_counter()
                score=None;uncertain=False;blocked=False
                if is_expert:
                    proposal,blocked=dwa(use_static=yielding_mode)
                else:
                    proposal_batch,score_batch=predictor.predict(obs["rgb"][None],obs["depth"][None],state[None])
                    proposal=proposal_batch[0];score=float(score_batch[0]);uncertain=gate.update(score)
                finite=bool(np.isfinite(proposal).all())
                # Oracle proposal scores are computed only after new estimated control.
                ss=ps=False
                if not depth_control:
                    ss=finite and snapshot(proposal);ps=finite and predictive(proposal)
                source="expert" if is_expert else "learned";reason="none";action=proposal
                if not finite:
                    action=np.zeros(2,np.float32);source="stop";reason="invalid_prediction"
                elif depth_control:
                    camera=env.camera.data
                    K=camera.intrinsic_matrices[0].detach().cpu().numpy()
                    pos=camera.pos_w[0].detach().cpu().numpy()
                    q=camera.quat_w_ros[0].detach().cpu().numpy()
                    if estimated_mode:
                        det,mask=estimated_detector.detect(obs["rgb"],obs["depth"],K,pos,q)
                        estimate=live_filter.step(det)
                    else:
                        # Deliberately privileged comparator for the same
                        # controller, not a deployable estimated policy.
                        estimate=dict(status="observed",xy=actor.tolist(),velocity=av.tolist(),position_sigma=0.)
                    vs,coverage=depth_scan(obs["depth"],K,pos,q,pose,est_cfg.depth_stride)
                    candidate=proposal
                    if a.mode in ("estimated-hybrid-yielding","oracle-rgbd-hybrid-yielding") and uncertain:
                        candidate,blocked=dwa(use_static=True)
                        source="fallback";reason="uncertainty"
                    action,diag=control_estimated(candidate,state[:2],pose,vel,static,vs,coverage,estimate,est_cfg,yield_cfg)
                    yield_rows.append(diag)
                    if diag["reason"]!="accepted":
                        source="stop" if not np.any(action) else "fallback";reason=diag["reason"]
                    elif is_expert and blocked:
                        source="stop";reason="blocked"
                    # Truth used only for diagnostics after the command is fixed.
                    if estimated_mode:live_rows.append(dict(**estimate,detected=det is not None,depth_coverage=coverage,track_used=diag.get("track_used",False),
                        position_error_m=None if estimate["xy"] is None else float(np.linalg.norm(np.asarray(estimate["xy"])-actor)),
                        velocity_error_mps=None if estimate["velocity"] is None else float(np.linalg.norm(np.asarray(estimate["velocity"])-av))))
                elif yielding_mode:
                    candidate=proposal
                    if a.mode=="hybrid-yielding" and uncertain:
                        candidate,blocked=dwa(use_static=True)
                        source="fallback";reason="uncertainty"
                    action,diag=choose_yielding(candidate,state[:2],pose,vel,static,actor,av,yield_cfg)
                    yield_rows.append(diag)
                    if diag["reason"]!="accepted":
                        reason=diag["reason"]
                        source="stop" if not np.any(action) else "fallback"
                    elif is_expert and blocked:
                        source="stop";reason="blocked"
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
                if yielding_mode and not finite:
                    yield_rows.append({"reason":"invalid_prediction","no_safe_plan":True})
                    if estimated_mode:
                        live_filter=CVTracker()
                        live_rows.append(dict(status="invalid_prediction",detected=False,track_used=False,position_error_m=None,velocity_error_mps=None))
                if depth_control:
                    ss=finite and snapshot(proposal);ps=finite and predictive(proposal)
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
                     max_actor_tracking_error_m=env.max_tracking_error,max_actor_nonterminal_tracking_error_m=env.max_nonterminal_tracking_error,controller_sources=sources,
                     intervention_reasons=reasons,disagreement=scores,snapshot_unsafe=snapshot_flags,
                     predictive_unsafe=predictive_flags,source_counts=dict(Counter(sources)))
            if a.shadow_rgbd:row["rgbd_shadow"]=shadow_rows
            if estimated_mode:row["rgbd_control"]=live_rows
            if yielding_mode:
                row["yielding_diagnostics"]=yield_rows
                row["no_safe_plan_steps"]=sum(r["no_safe_plan"] for r in yield_rows)
            rows.append(row);save()
            print(f"Episode {i+1}/{a.episodes}: {s.name} {outcome}, steps={n}, clearance={min(clearances):.2f}m, sources={row['source_counts']}",flush=True)
            if outcome=="interrupted":break
        if len(rows)!=a.episodes or any(r["outcome"]=="interrupted" for r in rows):
            raise RuntimeError("Incomplete rollout report; not a valid benchmark")
        print(f"[traffic] All {len(rows)} episodes committed to {out}; exiting.",flush=True)
        success=True
    except BaseException:
        import traceback
        traceback.print_exc()
        raise
    finally:
        close_app(app,a.headless,success)
if __name__=="__main__":main()
