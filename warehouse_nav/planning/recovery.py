"""Bounded static-scan recovery, not a hardware safety controller."""
import numpy as np
from .dwa import Expert,scan_points

SCALE=np.array([1.2,1.5])

def feasible(action,scan,velocity=(0.,0.)):
    """Conservative sampled unicycle sweep + approximate braking margin."""
    scan=np.asarray(scan)
    if scan.shape!=(360,) or not np.isfinite(scan).all() or (scan<0).any():return False
    v,w=np.asarray(action)*SCALE
    speed=max(abs(v),abs(float(velocity[0])))
    margin=.43+.05+speed**2/(2*.8)
    points=scan_points(scan)
    if not len(points):return True
    t=np.linspace(0,1.0,21);a=w*t
    xy=np.stack([v*t*np.sinc(a/np.pi),v*t*np.sin(a/2)*np.sinc(a/(2*np.pi))],axis=1)
    return bool(np.linalg.norm(xy[:,None,:]-points[None,:,:],axis=-1).min()>margin)

class RecoveringExpert:
    """V2 DWA on a V3 route; replan and try larger checked commands after stagnation."""
    def __init__(self,path,grid,goal,max_attempts=3,recovery_steps=30):
        self.tracker=Expert(path);self.grid=grid;self.goal=np.asarray(goal)
        self.attempts=0;self.remaining=0;self.max_attempts=max_attempts;self.recovery_steps=recovery_steps
        self.exhausted=False
    def recover(self,pose):
        if self.attempts>=self.max_attempts:
            self.exhausted=True;return False
        self.attempts+=1;self.remaining=self.recovery_steps
        try:self.tracker=Expert(self.grid.plan(pose[:2],self.goal))
        except ValueError:
            # Retain the last route if inflated current cell is occupied.
            # Never teleport or reduce the robot footprint.
            pass
        return True
    def action(self,pose,velocity,scan):
        a,diag=self.tracker.action(pose,velocity,scan)
        a=np.asarray(a,np.float32);diag=dict(diag)
        diag["recovery"]=bool(self.remaining)
        if self.remaining:
            self.remaining-=1
            delta=np.asarray(diag["waypoint"])-pose[:2]
            bearing=(np.arctan2(delta[1],delta[0])-pose[2]+np.pi)%(2*np.pi)-np.pi
            # V2 frequently stalls on tiny wheel commands. Try a stronger
            # rotation or low-speed translation only when the scan permits.
            candidates=[]
            if abs(bearing)>.12:
                candidates.append(np.array([0.,np.clip(np.sign(bearing)*max(.4,abs(bearing)*2)/1.5,-1,1)]))
            else:
                candidates.append(np.array([.18/1.2,np.clip(bearing*2/1.5,-1,1)]))
            candidates.append(a)
            for candidate in candidates:
                if feasible(candidate,scan,velocity):
                    diag["blocked"]=False
                    return candidate.astype(np.float32),diag
            diag["blocked"]=True;return np.zeros(2,np.float32),diag
        return a,diag
