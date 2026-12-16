"""Constant-velocity tracked-obstacle proxy; not a certified safety controller."""
import numpy as np
from warehouse_nav.simulation.dynamic_traffic import ACTOR_RADIUS,ROBOT_RADIUS
from .recovery import feasible,SCALE

def clearance(pose,actor_xy):
    """Signed clearance of conservative enclosing discs, not mesh contact."""
    return float(np.linalg.norm(np.asarray(actor_xy)-np.asarray(pose)[:2])-ACTOR_RADIUS-ROBOT_RADIUS)

def constant_velocity_ttc(pose,velocity,actor_xy,actor_velocity):
    """Seconds until disc contact under constant world-linear velocities; None if no impact."""
    p=np.asarray(actor_xy)-np.asarray(pose)[:2]
    ego=float(velocity[0])*np.array([np.cos(pose[2]),np.sin(pose[2])])
    v=np.asarray(actor_velocity)-ego
    a=float(v@v);b=float(2*p@v);c=float(p@p-(ROBOT_RADIUS+ACTOR_RADIUS)**2)
    if c<=0:return 0.
    if a<1e-10 or b>=0:return None
    disc=b*b-4*a*c
    if disc<0:return None
    t=(-b-np.sqrt(disc))/(2*a)
    return float(t) if t>=0 else None

def predicted_clearance(action,pose,velocity,actor_xy,actor_velocity,horizon=1.5):
    """Time-aligned unicycle command and linear actor extrapolation.

    Uses current tracked pose/finite-difference velocity only, never future script timing.
    Braking allowance accounts for current robot speed but is heuristic.
    """
    data=np.concatenate([np.asarray(action),np.asarray(pose),np.asarray(velocity),np.asarray(actor_xy),np.asarray(actor_velocity)])
    if not np.isfinite(data).all() or not np.isfinite(horizon) or horizon<=0:return -np.inf
    v,w=np.asarray(action)*SCALE
    t=np.linspace(0,horizon,max(2,int(np.ceil(horizon/.05))+1))
    theta=w*t
    local=np.stack([v*t*np.sinc(theta/np.pi),v*t*np.sin(theta/2)*np.sinc(theta/(2*np.pi))],axis=1)
    c,s=np.cos(pose[2]),np.sin(pose[2])
    ego=np.asarray(pose[:2])+local@np.array([[c,s],[-s,c]])
    actor=np.asarray(actor_xy)+t[:,None]*np.asarray(actor_velocity)
    # Conservative margin for velocity lag, not a guarantee of braking behavior.
    braking=max(abs(v),abs(float(velocity[0])))**2/(2*.8)
    return float(np.linalg.norm(ego-actor,axis=1).min()-ROBOT_RADIUS-ACTOR_RADIUS-.05-braking)

def predictive_feasible(action,static_scan,pose,velocity,actor_xy,actor_velocity,horizon=1.5):
    if not np.isfinite(action).all() or np.any(np.abs(action)>1.00001):return False
    return feasible(action,static_scan,velocity) and predicted_clearance(action,pose,velocity,actor_xy,actor_velocity,horizon)>0
