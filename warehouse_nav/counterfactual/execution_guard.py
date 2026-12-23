"""Development shared execution envelope, not a certified safety controller.

Only the depth-observed inflated grid, ego pose/velocity and local waypoint
are used; no hidden scene truth. Keep all candidate-generation methods frozen.
"""
import numpy as np
from .geometry import integrate,DT,SCALE
from .depth_recovery import tracker_command

PARAMETERS=dict(arc_linear=.22,arc_angular=.65,rest_speed_mps=.08,
                pivot_linear_threshold=.03,pivot_angular_threshold=.30,
                braking_steps=16,acceleration_model=[.8,3.],
                check_during_nominal=True,grid_resolution_m=.2)

def grid_path_free(grid,path):
    """Check sampled path cells and diagonal supercover; no occupancy edits."""
    points=np.asarray(path,float)[...,:2]
    cells=np.floor((points-grid.origin)/grid.res).astype(int)
    shape=np.asarray(grid.shape)
    if not ((cells>=0)&(cells<shape)).all():return False
    if grid.blocked[cells[:,0],cells[:,1]].any():return False
    delta=np.diff(cells,axis=0)
    if (np.abs(delta)>1).any():raise ValueError('Oversized prediction step')
    diag=(delta[:,0]!=0)&(delta[:,1]!=0)
    a,b=cells[:-1][diag],cells[1:][diag]
    if grid.blocked[a[:,0],b[:,1]].any() or grid.blocked[b[:,0],a[:,1]].any():return False
    return True

def stop_paths(pose,velocity,action):
    """One executed control tick followed by modeled braking to rest.
    Check both measured-motion acceleration-limited and immediate-command
    approximations. The assumed deceleration is NOT measured stopping distance.
    """
    a=np.asarray(action,float)
    seq=np.zeros((1+PARAMETERS['braking_steps'],2))
    seq[0]=a
    measured=integrate(pose,velocity,seq)
    immediate=integrate(pose,a*SCALE,seq)
    return measured,immediate

def admissible(grid,pose,velocity,action):
    return all(grid_path_free(grid,p) for p in stop_paths(pose,velocity,action))

def rolling_alignment(a,velocity):
    """Avoid repeatedly commanding a stationary pivot from rest.
    The same arc is prevalidated in the motion audit, in both directions.
    """
    a=np.asarray(a,float).copy()
    if (abs(a[0])<PARAMETERS['pivot_linear_threshold'] and
        abs(a[1])>=PARAMETERS['pivot_angular_threshold'] and
        abs(velocity[0])<PARAMETERS['rest_speed_mps']):
        a[:]=[PARAMETERS['arc_linear'],np.sign(a[1])*PARAMETERS['arc_angular']]
    return a

def guard_action(grid,pose,state,action,route_valid=True):
    """Check the proposed action, only substitute when necessary.

    A planner stop is preserved. If no safe predicted action exists, stop;
    even a commanded stop may not avoid occupancy under unmodeled dynamics.
    """
    action=np.asarray(action,float)
    pose=np.asarray(pose,float);state=np.asarray(state,float)
    if action.shape!=(2,) or state.shape!=(4,) or pose.shape!=(3,) or not np.isfinite(np.r_[action,state,pose]).all() or np.max(abs(action))>1.00001:raise ValueError('Invalid guard input')
    def result(command,reason,safe):
        command=np.asarray(command,np.float32)
        return command,dict(proposed_action=action.tolist(),reason=reason,
            intervened=bool(np.max(abs(command-action))>1e-6),predicted_grid_clear=bool(safe))
    vel=state[2:]
    if not route_valid or not grid.free(grid.cell(pose[:2])):
        stop=np.zeros(2);return result(stop,'planner_stop',admissible(grid,pose,vel,stop))
    preferred=rolling_alignment(action,vel)
    if admissible(grid,pose,vel,preferred):
        return result(preferred,'rolling_alignment' if not np.allclose(preferred,action) else 'accepted',True)
    # Shared deterministic fallback, not additional learned action samples.
    # Prefer the classical local-goal tracker; if needed try slower alternatives.
    track=rolling_alignment(tracker_command(state),vel)
    bearing=float(np.arctan2(state[1],state[0]));w=float(np.clip(1.8*bearing/1.5,-.65,.65))
    alternatives=[(track,'tracker_fallback')]
    for scale in (.5,.25):
        alternatives.append((np.array([preferred[0]*scale,preferred[1]]),'scaled_proposal'))
    for v in (.22,.12):
        alternatives.append((np.array([v,w]),'slow_tracker_fallback'))
    # Preserve an admissible original pivot as a last resort if the arc is blocked.
    alternatives.append((action,'original_after_arc_rejection'))
    for cand,reason in alternatives:
        if np.max(abs(cand))<1e-6:continue
        if admissible(grid,pose,vel,cand):return result(cand,reason,True)
    stop=np.zeros(2)
    return result(stop,'brake_no_admissible_action',admissible(grid,pose,vel,stop))
