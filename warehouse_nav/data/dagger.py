"""One-step, simulation-only DAgger: query the expert at learner-visited states."""
import numpy as np
from .collection_v3 import relative_state
from .trajectory_quality import QualityConfig,StagnationDetector
from .diversity_sampler import compute_frame_scores,sampling_probabilities
from warehouse_nav.planning.dwa import Expert
from warehouse_nav.planning.recovery import feasible

def mix_command(student,teacher,teacher_valid,scan,velocity,rng,beta,shield):
    """Beta is the expert-execution probability, not the labeling probability."""
    student=np.asarray(student,dtype=np.float32)
    teacher=np.asarray(teacher,dtype=np.float32)
    if student.shape!=(2,) or not np.isfinite(student).all():raise ValueError("Invalid student action")
    student=np.clip(student,-1,1)
    use_teacher=bool(rng.random()<beta and teacher_valid)
    command=teacher.copy() if use_teacher else student.copy()
    source="expert" if use_teacher else "student"
    if shield and not feasible(command,scan,velocity):
        command=teacher.copy() if teacher_valid else np.zeros(2,np.float32)
        source="shield_expert" if teacher_valid else "shield_stop"
    return command,source

def dagger_rollout(env,scenario,seed,cfg,scan_fn,student_fn,emit,beta=.2,shield=True,running=lambda:True):
    """All pre-action states receive a same-state teacher label. No future labels."""
    obs,_=env.reset(seed=seed,options={"start":[*scenario.start,scenario.yaw],"goal":scenario.goal})
    pose=env.pose();start=pose.copy()
    if np.linalg.norm(pose[:2]-scenario.start)>.15:raise RuntimeError("Reset failed")
    scan=scan_fn(pose,env.obstacles);teacher=Expert(scenario.path)
    rng=np.random.default_rng(seed+2000000)
    st=cfg["stagnation"];q=QualityConfig(control_hz=cfg["control_hz"],**{k:v for k,v in st.items() if k!="enabled"})
    monitor=StagnationDetector(q);outcome="interrupted";counts={k:0 for k in ("student","expert","shield_expert","shield_stop")}
    previous=None;valid_count=0;count=0
    for step in range(cfg["max_steps"]):
        if not running():break
        label,diag=teacher.action(pose,obs["state"][2:],scan)
        label=np.asarray(label,np.float32);waypoint=np.asarray(diag["waypoint"],np.float32)
        state=relative_state(pose,waypoint,obs["state"][2:])
        rgb=obs["rgb"].copy();depth=obs["depth"].copy()
        small=rgb[::16,::16].astype(np.float32)/255
        novelty=0. if previous is None else float(np.abs(small-previous).mean());previous=small
        student=np.asarray(student_fn(rgb,depth,state),np.float32)
        label_valid=bool(not diag["blocked"] and np.isfinite(label).all() and np.all(np.abs(label)<=1.00001)
                         and feasible(label,scan,state[2:]))
        command,source=mix_command(student,label,label_valid,scan,state[2:],rng,beta,shield)
        counts[source]+=1
        nxt,reward,done,trunc,info=env.step(command)
        next_pose=np.asarray(info["pose"])
        stagnant=bool(monitor.update(next_pose,command)["stagnant"]) if st["enabled"] else False
        if done:outcome="collision" if info["collision"] else "success"
        elif trunc or step+1==cfg["max_steps"]:trunc=True;outcome="timeout"
        elif stagnant:trunc=True;outcome="stagnation"
        # Learner stagnation or a failed episode does not invalidate an expert's
        # pre-action correction. Exclude blocked/unsafe teacher and contact transition.
        valid=bool(label_valid and not info["collision"])
        valid_count+=int(valid)
        emit(dict(rgb=rgb,depth=depth.astype(np.float16),state=state,action=label,
                  student_action=np.clip(student,-1,1),executed_action=command,pose=pose.astype(np.float32),
                  lidar=scan.astype(np.float32),waypoint=waypoint,time=np.float64(step/cfg["control_hz"]),
                  reward=np.float32(reward),terminated=np.bool_(done),truncated=np.bool_(trunc and not done),
                  blocked=np.bool_(diag["blocked"]),stagnant=np.bool_(stagnant),valid_label=np.bool_(valid),
                  event_type=np.bytes_(source),recovery_trigger=np.bool_(False),visual_change=np.float32(novelty),
                  contact_force=np.float32(info["contact_force"]),
                  disagreement=np.float32(np.linalg.norm(label-student))))
        count+=1;obs=nxt;pose=next_pose;scan=info["lidar"]
        if done or trunc:break
    return dict(outcome=outcome,steps=count,start=start,valid_labels=valid_count,
                **{k+"_steps":v for k,v in counts.items()},
                final_rgb=obs["rgb"],final_depth=obs["depth"].astype(np.float16),final_pose=pose,final_state=obs["state"])

def dagger_priority(g):
    return compute_frame_scores(g["action"],g["pose"],lidar=g["lidar"],novelty=g["visual_change"],disagreement=g["disagreement"])

def mixed_probabilities(expert,dagger,fraction,rho,exponent):
    """A fixed probability mass per source, with optional priority within each."""
    if not 0<fraction<1:raise ValueError("DAgger sampling fraction must be in (0,1)")
    return np.concatenate([(1-fraction)*sampling_probabilities(expert,rho,exponent),
                            fraction*sampling_probabilities(dagger,rho,exponent)])
