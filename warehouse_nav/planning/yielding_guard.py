"""Receding-horizon yielding baseline for a single tracked moving obstacle.

The rollout holds an (v,w) command briefly, then brakes to a stationary
terminal state. Both ego and actor are evaluated across the full horizon,
including after the ego stops. This is a simulation experiment, not certified
safety control. No actor script, future poses, or scenario labels are used.
"""
from dataclasses import dataclass,asdict
import numpy as np
from .dwa import scan_points,wrap
from .recovery import SCALE
from warehouse_nav.simulation.dynamic_traffic import ROBOT_RADIUS,ACTOR_RADIUS

@dataclass(frozen=True)
class YieldConfig:
    horizon:float=4.0
    dt:float=.1
    hold:float=1.2
    linear_accel:float=.8
    angular_accel:float=3.
    static_margin:float=.05
    dynamic_margin:float=.08
    def metadata(self):return asdict(self)

def rollout(commands,velocity,cfg):
    """Simulate acceleration-limited unicycle in current ego frame."""
    cmd=np.asarray(commands,float)*SCALE
    n=len(cmd);v=np.full(n,float(velocity[0]));w=np.full(n,float(velocity[1]))
    p=np.zeros((n,2));theta=np.zeros(n);paths=[p.copy()];headings=[theta.copy()]
    ts=np.linspace(0,cfg.horizon,int(round(cfg.horizon/cfg.dt))+1)
    for i,t in enumerate(ts[1:]):
        dt=t-ts[i]
        target=cmd if ts[i]<cfg.hold-1e-8 else np.zeros_like(cmd)
        vn=v+np.clip(target[:,0]-v,-cfg.linear_accel*dt,cfg.linear_accel*dt)
        wn=w+np.clip(target[:,1]-w,-cfg.angular_accel*dt,cfg.angular_accel*dt)
        dyaw=(w+wn)*.5*dt
        distance=(v+vn)*.5*dt*np.sinc(dyaw/(2*np.pi))
        p=p+distance[:,None]*np.column_stack([np.cos(theta+dyaw/2),np.sin(theta+dyaw/2)])
        theta=theta+dyaw;v,w=vn,wn
        paths.append(p.copy());headings.append(theta.copy())
    return ts,np.stack(paths,axis=1),np.stack(headings,axis=1)

def evaluate(commands,pose,velocity,static_scan,actor_xy,actor_velocity,cfg=YieldConfig(),position_margin=0.):
    commands=np.asarray(commands,float).reshape(-1,2)
    if not np.isfinite(commands).all() or np.any(np.abs(commands)>1.00001):raise ValueError("Invalid action lattice")
    if not np.isfinite(position_margin) or position_margin<0:raise ValueError("Invalid tracking margin")
    t,xy,theta=rollout(commands,velocity,cfg)
    c,s=np.cos(pose[2]),np.sin(pose[2])
    world_from_body=np.array([[c,-s],[s,c]])
    actor=(np.asarray(actor_xy)-np.asarray(pose[:2]))@world_from_body + t[:,None]*(np.asarray(actor_velocity)@world_from_body)
    d=np.linalg.norm(xy-actor[None],axis=-1)
    dynamic=d.min(axis=1)-ROBOT_RADIUS-ACTOR_RADIUS-cfg.dynamic_margin-position_margin
    pts=scan_points(static_scan)
    if len(pts):
        static=np.full(len(commands),np.inf)
        for j in range(0,len(pts),90):
            delta=xy[:,:,None,:]-pts[None,None,j:j+90,:]
            static=np.minimum(static,np.sqrt(np.sum(delta*delta,axis=-1).min((1,2))))
        static-=ROBOT_RADIUS+cfg.static_margin
    else:static=np.full(len(commands),12.-ROBOT_RADIUS-cfg.static_margin)
    return dict(safe=(static>0)&(dynamic>0),dynamic=dynamic,static=static,xy=xy,heading=theta)

def choose_yielding(proposal,local_goal,pose,velocity,static_scan,actor_xy,actor_velocity,cfg=YieldConfig(),position_margin=0.):
    """Keep safe proposal, otherwise search joint speed/steering alternatives."""
    proposal=np.asarray(proposal,float)
    if proposal.shape!=(2,) or not np.isfinite(proposal).all() or np.any(abs(proposal)>1.00001):
        return np.zeros(2,np.float32),{"reason":"invalid_proposal","no_safe_plan":True}
    scan=np.asarray(static_scan,float)
    if scan.shape!=(360,) or not np.isfinite(scan).all() or (scan<0).any():
        return np.zeros(2,np.float32),{"reason":"invalid_scan","no_safe_plan":True}
    if not all(np.isfinite(x).all() for x in [local_goal,pose,velocity,actor_xy,actor_velocity]):
        return np.zeros(2,np.float32),{"reason":"invalid_state","no_safe_plan":True}
    first=evaluate([proposal],pose,velocity,scan,actor_xy,actor_velocity,cfg,position_margin)
    if first["safe"][0]:
        return proposal.astype(np.float32),{"reason":"accepted","no_safe_plan":False,
            "dynamic_margin":float(first["dynamic"][0]),"static_margin":float(first["static"][0])}
    # Explicitly consider stopping AND steering; the previous DWA fallback
    # only targeted the original path waypoint.
    linear=np.array([0.,.18,.35,.55,.75,1.])/1.2
    angular=np.array([-1.5,-1.05,-.6,-.3,0.,.3,.6,1.05,1.5])/1.5
    vv,ww=np.meshgrid(linear,angular)
    lattice=np.vstack([np.zeros(2),np.column_stack([vv.ravel(),ww.ravel()])])
    result=evaluate(lattice,pose,velocity,scan,actor_xy,actor_velocity,cfg,position_margin)
    safe=result["safe"]
    if not safe.any():
        return np.zeros(2,np.float32),{"reason":"no_safe_plan","no_safe_plan":True,
            "dynamic_margin":float(result["dynamic"][0]),"static_margin":float(result["static"][0])}
    endpoint=result["xy"][:,-1];remaining=np.asarray(local_goal)-endpoint
    # Progress and heading keep the vehicle navigating; additional clearance
    # breaks ties in favor of moving away from an approaching obstacle.
    cost=np.linalg.norm(remaining,axis=1)+.20*abs(wrap(np.arctan2(remaining[:,1],remaining[:,0])-result["heading"][:,-1]))
    cost+=.15*np.linalg.norm(lattice-proposal,axis=1)-.55*np.clip(result["dynamic"],0,1.5)
    i=int(np.argmin(np.where(safe,cost,np.inf)))
    return lattice[i].astype(np.float32),{"reason":"yielding" if np.linalg.norm(lattice[i])>1e-6 else "safe_stop",
        "no_safe_plan":False,"dynamic_margin":float(result["dynamic"][i]),"static_margin":float(result["static"][i])}
