"""Simulation-independent collection loop; env implements the existing Gym API."""
import numpy as np
from .trajectory_quality import QualityConfig,StagnationDetector
from .perturbations import PerturbationConfig,PerturbationInjector
from .diversity_sampler import compute_frame_scores
from warehouse_nav.planning.recovery import RecoveringExpert
from warehouse_nav.planning.astar import Grid

def relative_state(pose,waypoint,velocity):
    dx,dy=np.asarray(waypoint)-pose[:2];c,s=np.cos(pose[2]),np.sin(pose[2])
    return np.array([c*dx+s*dy,-s*dx+c*dy,*velocity],np.float32)

def rollout(env,scenario,seed,cfg,scan_fn,emit,running=lambda:True):
    """emit(row) receives pre-action observation, label and post-action outcome."""
    obs,_=env.reset(seed=seed,options={"start":[*scenario.start,scenario.yaw],"goal":scenario.goal})
    pose=env.pose();start=pose.copy()
    if np.linalg.norm(pose[:2]-scenario.start)>.15:raise RuntimeError("Reset failed to place robot at requested start")
    scan=scan_fn(pose,env.obstacles)
    st=cfg["stagnation"];q=QualityConfig(control_hz=cfg["control_hz"],**{k:v for k,v in st.items() if k!="enabled"})
    monitor=StagnationDetector(q)
    # Separate inflated start sampling grid from normal replan grid.
    expert=RecoveringExpert(scenario.path,Grid(env.obstacles,inflation=.5),scenario.goal,q.max_recovery_attempts)
    injector=PerturbationInjector(PerturbationConfig(**cfg["perturbations"]),seed+1000000)
    previous_rgb=None;count=0;outcome="interrupted"
    for step in range(cfg["max_steps"]):
        if not running():break
        label,diag=expert.action(pose,obs["state"][2:],scan)
        label=np.asarray(label,np.float32); waypoint=np.asarray(diag["waypoint"],np.float32)
        commanded,event=injector.apply(label,step,scan,obs["state"][2:],allow=not diag["recovery"] and not diag["blocked"])
        if diag["recovery"]:event="replan_recovery"
        state=relative_state(pose,waypoint,obs["state"][2:])
        rgb=obs["rgb"].copy(); depth=obs["depth"].copy(); small=rgb[::16,::16].astype(np.float32)/255
        novelty=0. if previous_rgb is None else float(np.abs(small-previous_rgb).mean())
        previous_rgb=small
        nxt,reward,done,trunc,info=env.step(commanded)
        new_pose=np.asarray(info["pose"])
        # Use measured next pose and actual commanded action, not the expert label.
        if event=="perturbation":monitor.reset();quality={"stagnant":False}
        elif st["enabled"]:quality=monitor.update(new_pose,commanded)
        else:quality={"stagnant":False}
        stagnant=bool(quality["stagnant"])
        recovery_trigger=False
        if stagnant and not (done or trunc) and not expert.remaining:
            if expert.recover(new_pose):monitor.reset();recovery_trigger=True
            else:trunc=True;outcome="stagnation"
        if done:outcome="collision" if info["collision"] else "success"
        elif trunc and outcome!="stagnation":outcome="timeout"
        elif step+1==cfg["max_steps"] and not (done or trunc):trunc=True;outcome="timeout"
        # A label is useful for one-step BC even on a disturbed state if
        # expert was feasible. A multi-step chunk must be expert-executed.
        valid=not diag["blocked"] and not stagnant and not info["collision"]
        row=dict(rgb=rgb,depth=depth.astype(np.float16),state=state,
                 action=label,executed_action=np.asarray(commanded,np.float32),
                 pose=pose.astype(np.float32),lidar=scan.astype(np.float32),waypoint=waypoint,
                 time=np.float64(step/cfg["control_hz"]),reward=np.float32(reward),
                 terminated=np.bool_(done),truncated=np.bool_(trunc and not done),blocked=np.bool_(diag["blocked"]),
                 stagnant=np.bool_(stagnant),valid_label=np.bool_(valid),event_type=np.bytes_(event),
                 recovery_trigger=np.bool_(recovery_trigger),visual_change=np.float32(novelty),
                 contact_force=np.float32(info["contact_force"]))
        emit(row);count+=1
        obs=nxt;pose=new_pose;scan=info["lidar"]
        if done or trunc:break
    return {"outcome":outcome,"steps":count,"start":start,"recovery_attempts":expert.attempts,
            "perturbation_selected":injector.selected,"perturbation_triggered":injector.triggered,
            "final_rgb":obs["rgb"],"final_depth":obs["depth"].astype(np.float16),
            "final_pose":pose,"final_state":obs["state"]}

def frame_priority(group):
    event=np.asarray(group["event_type"])
    recovery=np.isin(event,[b"recovery",b"replan_recovery"])
    return compute_frame_scores(group["action"],group["pose"],lidar=group["lidar"],
                                novelty=group["visual_change"],recovery=recovery)

def invalidate_stalled_windows(group, window):
    """Retrospectively mask the history that caused a stagnation alert."""
    valid=np.asarray(group["valid_label"],dtype=bool)
    for t in np.flatnonzero(np.asarray(group["stagnant"],dtype=bool)):
        valid[max(0,t+1-window):t+1]=False
    group["valid_label"][:]=valid
