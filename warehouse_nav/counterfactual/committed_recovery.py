"""Shared short-horizon cell-centred recovery after repeated guard rejection.

This is navigation infrastructure, not a learned-policy contribution. Uses
only the current inflated sensor/map grid, route, pose and measured velocity.
"""
from collections import deque
import numpy as np
from .geometry import DT,SCALE
from .execution_guard import PARAMETERS as GUARD_PARAMETERS,grid_path_free,admissible
from warehouse_nav.data.scenario_sampler import clear_line

PARAMETERS=dict(intervention_window=5,intervention_trigger=3,commit_min_steps=8,
                release_displacement_m=.45,release_bearing_rad=.35,
                cell_lookahead_m=.30,prediction_steps=3,braking_steps=16,
                linear_candidates=[.12,.22,.32],angular_candidates=[-.65,-.35,0.,.35,.65],
                heading_weight_m_per_rad=.15,turn_cost=.005)
BLOCKING_REASONS=frozenset(('tracker_fallback','scaled_proposal','slow_tracker_fallback',
                            'brake_no_admissible_action','original_after_arc_rejection'))

def wrap(x):
    return np.arctan2(np.sin(x),np.cos(x))

def bearing(pose,target):
    d=np.asarray(target)-np.asarray(pose[:2])
    return float(wrap(np.arctan2(d[1],d[0])-pose[2]))

def centered_target(grid,pose,tail,waypoint):
    """Use nearby free route-cell centers rather than long corner-cutting goals."""
    x=np.asarray(pose[:2],float);current=grid.cell(x)
    best=None
    # The route tail is ordered; never skip across an obstructed center.
    for point in np.asarray(tail,float).reshape(-1,2):
        cell=grid.cell(point)
        if cell==current:continue
        center=grid.point(cell)
        dist=np.linalg.norm(center-x)
        if not grid.free(cell) or not clear_line(grid,x,center):break
        if dist>PARAMETERS['cell_lookahead_m']:
            if best is None and dist<=.45:best=center
            break
        if dist>.09:best=center
    if best is not None:return np.asarray(best,float)
    center=grid.point(current)
    if grid.free(current) and np.linalg.norm(center-x)>.09 and clear_line(grid,x,center):
        return center
    # Near the end of the route the actual goal is preferable to a cell center.
    wp=np.asarray(waypoint,float)
    if clear_line(grid,x,wp):return wp
    return x.copy()

def rollout_bank(pose,velocity,actions,steps=None):
    """Vectorized equivalent of geometry.integrate for held actions and braking.
    Both measured and immediately-commanded velocity initializations are checked.
    Returns [2,N,T,3], with 20 ms substeps. No learned model or simulator truth.
    """
    steps=PARAMETERS['prediction_steps'] if steps is None else int(steps)
    actions=np.asarray(actions,float)
    if actions.ndim!=2 or actions.shape[1]!=2 or not np.isfinite(actions).all() or np.max(abs(actions))>1.00001 or steps<1:raise ValueError('Invalid action bank')
    n=len(actions);commands=np.broadcast_to(actions*SCALE,(2,n,2))
    v=np.stack([np.broadcast_to(np.asarray(velocity,float),(n,2)),commands[1]]).copy()
    p=np.broadcast_to(np.asarray(pose,float),(2,n,3)).copy()
    hist=[p.copy()];h=DT/5
    limits=np.array(GUARD_PARAMETERS['acceleration_model'])*h
    for i in range(steps+PARAMETERS['braking_steps']):
        target=commands if i<steps else np.zeros_like(commands)
        for _ in range(5):
            v+=np.clip(target-v,-limits,limits)
            angle=v[...,1]*h
            travel=v[...,0]*h*np.sinc(angle/(2*np.pi))
            theta=p[...,2]+angle/2
            p[...,0]+=travel*np.cos(theta);p[...,1]+=travel*np.sin(theta);p[...,2]+=angle
            hist.append(p.copy())
    return np.stack(hist,axis=2)

def local_search(grid,pose,velocity,target):
    """Choose positive-progress or heading-improving command with modeled stop.
    Stationary pivots are deliberate candidates if rolling arcs cannot fit.
    If neither optimistic nor measured rollout fits, request brake.
    """
    pose=np.asarray(pose,float);velocity=np.asarray(velocity,float);target=np.asarray(target,float)
    actions=np.asarray([[v,w] for v in PARAMETERS['linear_candidates'] for w in PARAMETERS['angular_candidates']]
                       +[[0.,-.65],[0.,.65],[0.,0.]])
    paths=rollout_bank(pose,velocity,actions)
    safe=np.asarray([all(grid_path_free(grid,paths[k,i]) for k in range(2)) for i in range(len(actions))])
    # Score on predicted state at end of committed command, not on the
    # artificial braking segment. Recheck the executed single tick separately.
    t=PARAMETERS['prediction_steps']*5
    end=paths[0,:,t,:]
    dist0=np.linalg.norm(target-pose[:2]);dist=np.linalg.norm(target-end[:,:2],axis=1)
    heading0=abs(bearing(pose,target));delta=target-end[:,:2]
    heading=np.abs(wrap(np.arctan2(delta[:,1],delta[:,0])-end[:,2]))
    # Heading at a target inside the goal tolerance is immaterial.
    heading=np.where(dist<.04,0.,heading)
    utility=(dist0-dist)+PARAMETERS['heading_weight_m_per_rad']*(heading0-heading)-PARAMETERS['turn_cost']*abs(actions[:,1])
    utility[~safe]=-np.inf
    # Deterministic tie-breaking; no geometry beyond the grid supplied.
    for i in np.argsort(-utility,kind='stable'):
        if not np.isfinite(utility[i]) or utility[i]<=1e-6:break
        if admissible(grid,pose,velocity,actions[i]):
            a=actions[i].astype(np.float32)
            return a,dict(reason='committed_local_search',predicted_grid_clear=True,
                         local_target=target.tolist(),candidate_count=len(actions),feasible_candidates=int(safe.sum()),utility=float(utility[i]))
    stop=np.zeros(2,np.float32)
    return stop,dict(reason='committed_brake',predicted_grid_clear=admissible(grid,pose,velocity,stop),
                     local_target=target.tolist(),candidate_count=len(actions),feasible_candidates=int(safe.sum()),utility=None)

class CommittedRecovery:
    def __init__(self):
        self.history=deque(maxlen=PARAMETERS['intervention_window'])
        self.active=False;self.entry=None;self.entry_step=None;self.activations=0

    def observe(self,reason,pose,step):
        if self.active:return True
        self.history.append(reason in BLOCKING_REASONS)
        if sum(self.history)>=PARAMETERS['intervention_trigger']:
            self.active=True;self.entry=np.asarray(pose[:2],float).copy()
            self.entry_step=step;self.activations+=1;self.history.clear()
        return self.active

    def maybe_release(self,pose,waypoint,step,route_valid):
        if (self.active and route_valid and step-self.entry_step>=PARAMETERS['commit_min_steps']
            and np.linalg.norm(np.asarray(pose[:2])-self.entry)>=PARAMETERS['release_displacement_m']
            and abs(bearing(pose,waypoint))<=PARAMETERS['release_bearing_rad']):
            self.active=False;self.entry=None;self.entry_step=None;self.history.clear()
        return self.active

    def command(self,tracker,pose,velocity,waypoint,route_valid):
        if not route_valid or not tracker.grid.free(tracker.grid.cell(pose[:2])):
            a=np.zeros(2,np.float32)
            return a,dict(reason='planner_stop',predicted_grid_clear=admissible(tracker.grid,pose,velocity,a),
                          local_target=None,candidate_count=0,feasible_candidates=0,utility=None)
        target=centered_target(tracker.grid,pose,tracker.path[tracker.index:],waypoint)
        return local_search(tracker.grid,pose,velocity,target)
