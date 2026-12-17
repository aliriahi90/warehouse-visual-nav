"""Simulation-only guard with learned actor estimates and a depth obstacle check.

The input must be the static-map scan, never the simulator's combined
actor scan. No actor truth, trajectory, or fixture is accepted here.
Missing tracks are unknown, not evidence of empty space.
"""
from dataclasses import dataclass,asdict
import numpy as np
from warehouse_nav.perception.rgbd_tracker import backproject
from .dwa import choose
from .recovery import SCALE,feasible
from .yielding_guard import choose_yielding,YieldConfig

@dataclass(frozen=True)
class EstimatedGuardCfg:
    unknown_v:float=.35  # normalized; 0.42 m/s
    tentative_v:float=.35
    tracked_v:float=.75
    min_depth_fraction:float=.25
    sigma_multiplier:float=2.
    min_position_margin:float=.20
    coasting_margin:float=.20
    max_track_speed:float=1.5
    depth_stride:int=4
    def metadata(self):return asdict(self)


def depth_scan(depth,K,pos,q,pose,stride=4):
    """Project measured obstacle surfaces to a horizontal pseudo-scan.

    Ignore floor returns, use only heights relevant to the robot, no
    semantic labels. Empty bins are *unobserved*, not inferred free space.
    Return a separate lower-central image coverage heuristic.
    """
    d=np.asarray(depth,float).squeeze()
    if d.ndim!=2 or stride<1:raise ValueError("Invalid depth image")
    h,w=d.shape
    roi=d[h//2:3*h//4,w//4:3*w//4]
    coverage=float(np.mean(np.isfinite(roi)&(roi>.15)&(roi<12.))) if roi.size else 0.
    y,x=np.mgrid[0:h:stride,0:w:stride];z=d[y,x]
    valid=np.isfinite(z)&(z>.15)&(z<12.)
    scans=np.full(360,12.,dtype=np.float32)
    if not valid.any():return scans,coverage
    pts=backproject(x[valid],y[valid],z[valid],K,pos,q)
    pts=pts[(pts[:,2]>.08)&(pts[:,2]<1.0)]
    delta=pts[:,:2]-np.asarray(pose[:2]);c,s=np.cos(pose[2]),np.sin(pose[2])
    u=delta@np.array([[c,-s],[s,c]])
    ranges=np.linalg.norm(u,axis=1)
    # Exclude likely self returns, not an obstacle-free distance assertion.
    good=(u[:,0]>.05)&(ranges>.30)&(ranges<12.)
    u,ranges=u[good],ranges[good]
    bins=np.rint(np.degrees(np.arctan2(u[:,1],u[:,0]))).astype(int)%360
    np.minimum.at(scans,bins,ranges.astype(np.float32))
    return scans,coverage


def control_estimated(proposal,goal,pose,velocity,static_scan,visible_scan,coverage,estimate,
                      cfg=EstimatedGuardCfg(),yield_cfg=YieldConfig()):
    """Return command and reason. A brake request is not guaranteed safe."""
    stop=np.zeros(2,np.float32)
    def result(action,reason,**kw):return np.asarray(action,np.float32),dict(reason=reason,no_safe_plan=kw.pop("no_safe_plan",False),**kw)
    a=np.asarray(proposal,float);static=np.asarray(static_scan,float);visual=np.asarray(visible_scan,float)
    if a.shape!=(2,) or not np.isfinite(a).all() or np.any(abs(a)>1.00001):
        return result(stop,"invalid_proposal",no_safe_plan=True)
    if (static.shape!=(360,) or visual.shape!=(360,) or not all(np.isfinite(x).all() for x in (static,visual,pose,velocity,goal))
            or (static<0).any() or (visual<0).any() or not np.isfinite(coverage) or coverage<cfg.min_depth_fraction):
        return result(stop,"insufficient_depth_or_state",no_safe_plan=True)
    scan=np.minimum(static,visual)
    status=estimate.get("status","missing")
    xy=estimate.get("xy");av=estimate.get("velocity");sigma=estimate.get("position_sigma")
    tracked=(status in ("observed","coasting","tentative") and xy is not None and av is not None and sigma is not None
        and np.asarray(xy).shape==(2,) and np.asarray(av).shape==(2,) and np.isfinite(xy).all() and np.isfinite(av).all()
        and np.isfinite(sigma) and sigma>=0 and np.linalg.norm(av)<=cfg.max_track_speed)
    confident=tracked and status=="observed"
    vmax=cfg.tracked_v if confident else cfg.tentative_v if tracked else cfg.unknown_v
    margin=max(cfg.min_position_margin,cfg.sigma_multiplier*float(sigma))+(0. if confident else cfg.coasting_margin) if tracked else None
    diag=dict(track_status=status,track_used=bool(tracked),depth_coverage=coverage,position_margin_m=margin)
    def bounded(x):
        x=np.asarray(x,float).copy();x[0]=np.clip(x[0],0.,vmax);x[1]=np.clip(x[1],-1.,1.)
        return x
    def check(x):
        x=bounded(x)
        if tracked:
            # Use the estimated actor trajectory; raw measured depth is an
            # independent braking check after dynamic candidate selection.
            x,gd=choose_yielding(x,goal,pose,velocity,static,xy,av,yield_cfg,position_margin=margin)
            if gd["no_safe_plan"]:return None
            # A yielding lattice may propose a higher speed than this mode.
            # Reject, rather than clipping an already-checked trajectory.
            if x[0]>vmax+1e-6 or x[0]<-1e-6:return None
        if not feasible(x,scan,velocity):return None
        return x
    candidate=check(a)
    if candidate is not None:
        reason="accepted" if np.allclose(candidate,a,atol=1e-6,rtol=0) else ("estimated_yielding" if tracked else "unknown_speed_cap")
        return result(candidate,reason,**diag)
    cmd,dwa=choose(goal,velocity,scan)
    if not dwa["blocked"]:
        fallback=check(cmd/SCALE)
        if fallback is not None:return result(fallback,"estimated_fallback",**diag)
    return result(stop,"estimated_stop",no_safe_plan=True,**diag)
