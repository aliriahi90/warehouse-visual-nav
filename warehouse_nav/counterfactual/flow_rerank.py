"""Obstacle-free candidate utility and matched selection for Phase 18A.

No oracle geometry, clearance labels, future observations or contact outcomes
enter the deployable scoring functions. Progress is a kinematic proxy, not
a safety guarantee.
"""
import numpy as np
from .geometry import HORIZON,integrate

def progress_for_actions(state,actions):
    s=np.asarray(state,dtype=float);a=np.asarray(actions,dtype=float)
    if s.shape!=(4,) or not np.isfinite(s).all():raise ValueError('Expected finite local state')
    if a.ndim!=3 or a.shape[1:]!=(HORIZON,2) or not len(a):raise ValueError('Expected [K,10,2]')
    # Goal is expressed in robot-relative coordinates. No global pose/map input.
    goal=s[:2];velocity=s[2:]
    ep=np.array([integrate(np.zeros(3),velocity,x)[-1,:2] for x in a])
    return np.linalg.norm(goal)-np.linalg.norm(goal-ep,axis=1)

def first_action_medoid(actions):
    a=np.asarray(actions,dtype=float)
    if a.ndim!=3 or a.shape[1:]!=(HORIZON,2) or not np.isfinite(a).all() or not len(a):
        raise ValueError('Invalid candidate bank')
    x=a[:,0]
    return int(np.linalg.norm(x[:,None]-x[None,:],axis=-1).mean(1).argmin())

def rank_index(progress,risk,weight=2.):
    p=np.asarray(progress,dtype=float);r=np.asarray(risk,dtype=float)
    if p.ndim!=1 or not len(p) or p.shape!=r.shape or not np.isfinite(np.r_[p,r,weight]).all():
        raise ValueError('Invalid scores')
    if (r<0).any() or (r>1).any() or weight<0:raise ValueError('Expected risk in [0,1] and weight >=0')
    return int(np.argmax(p-weight*r))

def oracle_index(progress,risk,certain):
    p=np.asarray(progress,dtype=float);r=np.asarray(risk,bool);c=np.asarray(certain,bool)
    feasible=(~r)&c
    if not feasible.any():return None
    return int(np.argmax(np.where(feasible,p,-np.inf)))
