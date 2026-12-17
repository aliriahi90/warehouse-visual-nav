"""Single synthetic red-obstacle RGB-D detector + constant-velocity Kalman tracker.

No actor pose, future script, semantic masks or simulator object IDs enter the
detector or filter. Camera world pose is supplied by the simulated ego
localization/calibration interface. The color detector is a diagnostic
baseline, not a learned detector or general warehouse perception system.
"""
from dataclasses import dataclass
import numpy as np

def rotation_wxyz(q):
    q=np.asarray(q,float)
    if q.shape!=(4,) or not np.isfinite(q).all() or np.linalg.norm(q)<1e-9:raise ValueError("Invalid camera quaternion")
    w,x,y,z=q/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])

def backproject(u,v,z,K,pos,q):
    K=np.asarray(K,float);z=np.asarray(z,float)
    if K.shape!=(3,3) or not np.isfinite(K).all() or min(K[0,0],K[1,1])<=0:
        raise ValueError("Invalid camera intrinsics")
    optical=np.column_stack([(u-K[0,2])*z/K[0,0],(v-K[1,2])*z/K[1,1],z])
    return optical@rotation_wxyz(q).T+np.asarray(pos,float)

@dataclass
class Detection:
    xy:np.ndarray
    sigma:float
    pixels:int
    bbox:tuple

def detect_red_box(rgb,depth,K,pos,q,side=.65):
    """Detect connected red regions, then filter by 3D extent and height."""
    rgb=np.asarray(rgb);d=np.asarray(depth).squeeze()
    if rgb.ndim!=3 or rgb.shape[-1]<3 or d.shape!=rgb.shape[:2]:raise ValueError("Camera shape mismatch")
    r,g,b=rgb[...,:3].astype(np.float32).transpose(2,0,1)
    # Actor is saturated red; shelving is orange. Tune only on development runs.
    mask=(r>65)&(r>1.5*g)&(r>1.7*b)&(r-g>32)&np.isfinite(d)&(d>.15)&(d<12.)
    return detection_from_mask(mask,d,K,pos,q,side),mask

def detection_from_mask(mask,depth,K,pos,q,side=.65):
    """Geometry from a predicted mask, with no semantic labels or actor state."""
    from scipy.ndimage import label,find_objects
    d=np.asarray(depth).squeeze();mask=np.asarray(mask,bool)
    if d.shape!=mask.shape:raise ValueError("Mask/depth shape mismatch")
    mask=mask&np.isfinite(d)&(d>.15)&(d<12.)
    labels,n=label(mask)
    candidates=[]
    for i,sl in enumerate(find_objects(labels),start=1):
        if sl is None:continue
        yy,xx=np.nonzero(labels[sl]==i)
        if len(yy)<12:continue
        yy+=sl[0].start;xx+=sl[1].start
        zz=d[yy,xx]
        med=np.median(zz)
        keep=abs(zz-med)<.8
        if keep.sum()<12:continue
        yy,xx,zz=yy[keep],xx[keep],zz[keep]
        xyz=backproject(xx,yy,zz,K,pos,q)
        # Suppress high shelves and ground fragments; actor top is ~0.875 m.
        xyz=xyz[(xyz[:,2]>.015)&(xyz[:,2]<1.02)]
        if len(xyz)<12:continue
        lo,hi=np.percentile(xyz,[5,95],axis=0);span=hi-lo
        if span[2]<.12 or span[2]>.92 or max(span[:2])>side+.25:continue
        mid=(lo+hi)/2
        # Recover a center from visible surfaces using a known box width;
        # incomplete faces and occlusion can bias this estimate.
        delta=mid[:2]-np.asarray(pos)[:2]
        center=mid[:2]+np.sign(delta)*np.maximum(0.,side-span[:2])/2
        border=(sl[0].start==0 or sl[1].start==0 or sl[0].stop==d.shape[0] or sl[1].stop==d.shape[1])
        sigma=.12+.02*float(med)+(.15 if border else 0.)
        candidates.append(Detection(center,sigma,int(len(xyz)),(int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max()))))
    return max(candidates,key=lambda x:x.pixels,default=None)

class CVTracker:
    """2D world-frame constant-velocity Kalman filter, with gated updates and TTL."""
    def __init__(self,dt=.1,ttl=.8,accel_sigma=1.0,gate=9.21):
        self.dt=float(dt);self.ttl=float(ttl);self.accel_sigma=float(accel_sigma);self.gate=float(gate)
        self.x=None;self.P=None;self.age=0.;self.hits=0
    def step(self,detection):
        dt=self.dt; H=np.eye(4)[:2]
        F=np.eye(4);F[:2,2:]=np.eye(2)*dt
        G=np.vstack([np.eye(2)*dt**2/2,np.eye(2)*dt])
        accepted=False
        if self.x is not None:
            self.x=F@self.x;self.P=F@self.P@F.T+self.accel_sigma**2*(G@G.T);self.age+=dt
            if self.age>self.ttl:self.x=None;self.P=None;self.hits=0
        if detection is not None:
            z=np.asarray(detection.xy,float);R=np.eye(2)*detection.sigma**2
            if self.x is None:
                self.x=np.r_[z,[0.,0.]];self.P=np.diag([detection.sigma**2]*2+[1.,1.])
                self.age=0.;self.hits=1;accepted=True
            else:
                innovation=z-H@self.x;S=H@self.P@H.T+R
                if innovation@np.linalg.solve(S,innovation)<=self.gate:
                    gain=np.linalg.solve(S,H@self.P).T
                    self.x=self.x+gain@innovation
                    A=np.eye(4)-gain@H
                    self.P=A@self.P@A.T+gain@R@gain.T
                    self.hits+=1;self.age=0.;accepted=True
        if self.x is None:return {"status":"missing","accepted":False,"xy":None,"velocity":None,"position_sigma":None,"age":None}
        return {"status":"tentative" if self.hits<3 else ("observed" if accepted else "coasting"),
                "accepted":accepted,"xy":self.x[:2].tolist(),"velocity":self.x[2:].tolist(),
                "position_sigma":float(np.sqrt(np.linalg.eigvalsh(self.P[:2,:2]).max())),"age":float(self.age)}
