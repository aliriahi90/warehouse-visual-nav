"""Development recovery: online depth hits on nominal grid, no actor truth.

Unknown space is optimistically traversable for planning; observed hits are
persistent (static scenes only). This is not a safety certificate.
"""
from collections import deque
import numpy as np
from warehouse_nav.planning.astar import Grid
from warehouse_nav.data.scenario_sampler import clear_line,simplify
from warehouse_nav.perception.rgbd_tracker import backproject

def obstacle_points(depth,K,pos,q,pose,stride=4):
    d=np.asarray(depth,float).squeeze()
    if d.ndim!=2 or stride<1:raise ValueError('Bad depth shape')
    yy,xx=np.mgrid[0:d.shape[0]:stride,0:d.shape[1]:stride]
    z=d[yy,xx];good=np.isfinite(z)&(z>.15)&(z<4.)
    if not good.any():return np.empty((0,2),float)
    p=backproject(xx[good],yy[good],z[good],K,pos,q)
    dist=np.linalg.norm(p[:,:2]-np.asarray(pose[:2]),axis=1)
    # Suppress floor, overhead shelves, and self returns.
    valid=(p[:,2]>.10)&(p[:,2]<1.0)&(dist>.40)&(dist<4.)
    return p[valid,:2]

def inflate_cells(shape,cells,res=.2,radius=.62):
    out=np.zeros(shape,bool)
    cells=np.asarray(cells,int).reshape(-1,2)
    if not len(cells):return out
    n=int(np.ceil(radius/res))
    for dx in range(-n,n+1):
        for dy in range(-n,n+1):
            if np.hypot(dx,dy)*res>radius+1e-9:continue
            v=cells+[dx,dy];ok=((v>=0)&(v<np.array(shape))).all(1);v=v[ok]
            out[v[:,0],v[:,1]]=True
    return out

def densify(path,res=.2):
    points=[np.asarray(path[0],float)]
    for u,v in zip(path[:-1],path[1:]):
        points.extend(np.linspace(u,v,max(2,int(np.ceil(np.linalg.norm(np.asarray(v)-u)/res))+1))[1:])
    return np.asarray(points)

class DepthRecovery:
    def __init__(self,nominal_obstacles,nominal_path,goal):
        self.nominal=np.asarray(nominal_obstacles,float).reshape(-1,4)
        self.grid=Grid(nominal_obstacles,inflation=.6);self.nominal_blocked=self.grid.blocked.copy()
        self.hits=np.zeros(self.grid.shape,bool)
        self.path=np.asarray(nominal_path,float).copy();self.goal=np.asarray(goal,float)
        self.index=0;self.active=False;self.replans=0;self.failed_plans=0
        self.history=deque(maxlen=31);self.last_plan=-100;self.no_route=False

    def add_points(self,pts):
        pts=np.asarray(pts,float).reshape(-1,2)
        if not len(pts):return 0
        # Do not re-add surfaces already represented by the known map.
        if len(self.nominal):
            inside=(np.abs(pts[:,None,:]-self.nominal[None,:,:2])<=self.nominal[None,:,2:]/2+.16).all(-1).any(-1)
            pts=pts[~inside]
        cells=np.floor((pts-self.grid.origin)/self.grid.res).astype(int)
        cells=cells[((cells>=0)&(cells<np.asarray(self.grid.shape))).all(1)]
        if not len(cells):return 0
        unique,count=np.unique(cells,axis=0,return_counts=True)
        unique=unique[count>=3] # at least three depth rays in a cell
        if not len(unique):return 0
        new=unique[~self.hits[unique[:,0],unique[:,1]]]
        if len(new):
            self.hits[new[:,0],new[:,1]]=True
            self.grid.blocked |= inflate_cells(self.grid.shape,new,self.grid.res)
        return len(new)

    def remaining(self,pose):
        x=np.asarray(pose[:2]);tail=self.path[self.index:]
        if len(tail):self.index+=int(np.argmin(np.linalg.norm(tail-x,axis=1)))
        return self.path[self.index:]

    def route_blocked(self,pose):
        x=np.asarray(pose[:2]);tail=self.remaining(pose)
        p=np.vstack([x,tail])
        return any(not clear_line(self.grid,u,v) for u,v in zip(p[:-1],p[1:]))

    def replan(self,pose,step):
        self.last_plan=step
        # Never erase observed obstacles to force a route through a blocked start.
        start=np.asarray(pose[:2])
        try:
            route=self.grid.plan(start,self.goal)
            compact=simplify(self.grid,np.vstack([start,route]))
            if not all(clear_line(self.grid,u,v) for u,v in zip(compact[:-1],compact[1:])):
                raise ValueError('Invalid replanned path')
        except ValueError:
            self.failed_plans+=1;self.no_route=True;return False
        self.path=densify(compact);self.index=0;self.active=True;self.replans+=1;self.no_route=False
        self.history.clear()
        return True

    def update(self,pose,step,points=None):
        self.history.append(np.asarray(pose[:2],float).copy())
        new=self.add_points(points) if points is not None else 0
        # Only a blocked route or measured-motion stall can activate recovery.
        stalled=len(self.history)==31 and np.linalg.norm(self.history[-1]-self.history[0])<.10 and np.linalg.norm(self.goal-pose[:2])>.5
        # Geometry checks use solely nominal map and projected depth hits.
        blocked=self.route_blocked(pose) if step%5==0 or new else self.no_route
        if (blocked or stalled or self.no_route) and step-self.last_plan>=15:
            self.replan(pose,step)
        if self.no_route or not self.grid.free(self.grid.cell(pose[:2])):
            return np.asarray(pose[:2]),dict(mode='no_route',active=self.active,new_hits=new,occupied_hits=int(self.hits.sum()),replans=self.replans,stalled=bool(stalled))
        tail=self.remaining(pose)
        x=np.asarray(pose[:2]);wp=None
        # Look ahead along the committed path but never cut a known occupied corner.
        for v in tail:
            dist=np.linalg.norm(v-x)
            if dist>.85:break
            if dist>.12 and clear_line(self.grid,x,v):wp=v
        if wp is None:
            # If nearest route sample is farther than the lookahead, take the
            # nearest forward point only if its connecting segment is clear.
            for v in tail[:8]:
                if np.linalg.norm(v-x)>.06 and clear_line(self.grid,x,v):
                    wp=v;break
        if wp is None:
            wp=x
            mode='no_route'
        else:mode='detour' if self.active else 'nominal'
        return np.asarray(wp,float),dict(mode=mode,active=self.active,new_hits=new,occupied_hits=int(self.hits.sum()),replans=self.replans,stalled=bool(stalled))

def tracker_command(state):
    """Classical waypoint tracking baseline, normalized velocity commands."""
    x,y,v,w=map(float,state)
    bearing=np.arctan2(y,x);distance=np.hypot(x,y)
    if distance<.08:return np.zeros(2,np.float32)
    cmd_w=np.clip(1.8*bearing/1.5,-.8,.8)
    cmd_v=0. if abs(bearing)>.55 else min(.42,distance*.55)*max(0.,np.cos(bearing))
    return np.array([cmd_v,cmd_w],np.float32)

def alignment_command(state,active):
    """Shared turn-in-place on committed detours, otherwise use learned policy."""
    bearing=float(np.arctan2(state[1],state[0]))
    if active and abs(bearing)>.65:
        return np.array([0.,np.clip(1.7*bearing/1.5,-.8,.8)],np.float32)
    return None
