import numpy as np

def wrap(a): return (a+np.pi)%(2*np.pi)-np.pi

def scan_points(scan):
    scan=np.asarray(scan); a=np.arange(len(scan))*2*np.pi/len(scan)
    valid=np.isfinite(scan)&(scan>=0)&(scan<11.999)
    return np.column_stack((scan[valid]*np.cos(a[valid]),scan[valid]*np.sin(a[valid])))

def choose(goal,velocity,scan,dt=.1):
    """Body-frame waypoint and scan; return SI command and diagnostics."""
    pts=scan_points(scan); v,w=velocity
    v=max(0.,float(v)); w=float(w)
    # Align before translating when the waypoint is far off-axis.
    bearing=float(np.arctan2(goal[1],goal[0]))
    if abs(bearing)>.65 and np.linalg.norm(goal)>.15 and (not len(pts) or np.linalg.norm(pts,axis=1).min()>.48):
        return np.array([0.,np.clip(2*bearing,-1.5,1.5)]), {"blocked":False,"aligning":True}
    vs=np.linspace(np.clip(v-.8*dt,0,1.2),np.clip(v+.8*dt,0,1.2),7)
    ws=np.linspace(np.clip(w-3*dt,-1.5,1.5),np.clip(w+3*dt,-1.5,1.5),11)
    V,W=np.meshgrid(vs,ws); V=V.ravel(); W=W.ravel()
    t=np.arange(1,16)*dt; angle=W[:,None]*t
    # Exact unicycle integration, stable at zero yaw rate.
    x=V[:,None]*t*np.sinc(angle/np.pi); y=V[:,None]*t*np.sin(angle/2)*np.sinc(angle/(2*np.pi))
    xy=np.stack((x,y),axis=-1)
    clearance=np.full(len(V),12.) if not len(pts) else np.sqrt(((xy[:,:,None,:]-pts[None,None,:,:])**2).sum(-1)).min((1,2))
    end=xy[:,-1]; delta=np.asarray(goal)-end; dist=np.linalg.norm(delta,axis=1)
    heading=abs(wrap(np.arctan2(delta[:,1],delta[:,0])-angle[:,-1]))
    safe=clearance>.43+V*V/(2*.8)+.05
    score=2*dist+.8*heading-.4*V-.15*np.minimum(clearance,2)+.05*abs(W)
    if not safe.any(): return np.zeros(2),{'blocked':True}
    i=np.argmin(np.where(safe,score,np.inf)); return np.array([V[i],W[i]]),{'blocked':False,'clearance':float(clearance[i])}

class Expert:
    def __init__(self,path): self.path=np.asarray(path); self.index=0; self.lookahead=.8
    def waypoint(self,pose):
        p=pose[:2]; remaining=self.path[self.index:]; self.index+=int(np.argmin(np.linalg.norm(remaining-p,axis=1)))
        j=self.index
        while j<len(self.path)-1 and np.linalg.norm(self.path[j]-p)<.8: j+=1
        return self.path[j]
    def action(self,pose,velocity,scan):
        p=pose[:2]; waypoint=self.waypoint(pose)
        d=waypoint-p; c,s=np.cos(pose[2]),np.sin(pose[2]); goal=np.array([c*d[0]+s*d[1],-s*d[0]+c*d[1]])
        cmd,info=choose(goal,velocity,scan); info['waypoint']=waypoint.tolist(); return cmd/np.array([1.2,1.5]),info
