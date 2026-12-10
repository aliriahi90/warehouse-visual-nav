"""Fast 2-D raycast surrogate; NOT Isaac Sim or photorealistic RGB-D."""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

class Warehouse(gym.Env):
    def __init__(self):
        self.action_space=spaces.Box(-1,1,(2,),dtype=np.float32)
        self.observation_space=spaces.Dict({'depth':spaces.Box(0,1,(1,64,64),dtype=np.float32),'state':spaces.Box(-np.inf,np.inf,(4,),dtype=np.float32)})
        self.angles=np.linspace(-np.pi,np.pi,360,endpoint=False)
    def reset(self,seed=None,options=None):
        super().reset(seed=seed)
        self.p=np.array([1.,1.,0.]); self.goal=np.array([9.,1.]); self.t=0; self.last=np.zeros(2); self.collisions=0
        self.obs=np.array([[3.5,self.np_random.uniform(.65,1.35),.35],[6.,self.np_random.uniform(.65,1.35),.35],[5.,3.,.7]])
        return self.observe(),{}
    def scan(self,p=None):
        p=self.p if p is None else p
        d=np.stack([np.cos(self.angles+p[2]),np.sin(self.angles+p[2])],axis=1)
        with np.errstate(divide='ignore',invalid='ignore'):
            wall=np.where(d>0,(10-p[:2])/d,-p[:2]/d)
        r=np.minimum(6,wall.min(axis=1))
        for x,y,a in self.obs:
            q=np.array([x,y])-p[:2]; b=d@q; disc=b*b-q@q+a*a
            hit=b-np.sqrt(np.maximum(disc,0)); r=np.minimum(r,np.where((disc>=0)&(hit>=0),hit,6))
        return np.clip(r,0,6)
    def observe(self):
        delta=self.goal-self.p[:2]; angle=np.arctan2(delta[1],delta[0])-self.p[2]
        scan=self.scan()[135:225]; depth=np.interp(np.linspace(0,89,64),np.arange(90),scan)/6
        return {'depth':np.tile(depth,(1,64,1)).astype(np.float32),'state':np.array([np.linalg.norm(delta)/10,np.sin(angle),np.cos(angle),self.last[0]],np.float32)}
    def clearance(self,p):
        return min(*p[:2],*(10-p[:2]),np.min(np.linalg.norm(self.obs[:,:2]-p[:2],axis=1)-self.obs[:,2]))-.25
    def advance(self,p,a,dt=.1):
        v=(a[0]+1)*.6; w=a[1]*1.5; th=p[2]+w*dt/2
        return p+dt*np.array([v*np.cos(th),v*np.sin(th),w])
    def expert(self):
        best=-np.inf; action=np.array([-1.,0.],np.float32)
        for v in [-1.,-.4,.2,1.]:
            for w in np.linspace(-1,1,9):
                a=np.array([v,w],np.float32); p=self.p.copy(); c=10.
                for _ in range(10):
                    p=self.advance(p,a); c=min(c,self.clearance(p))
                if c<.08: continue
                delta=self.goal-p[:2]; heading=np.cos(np.arctan2(delta[1],delta[0])-p[2]); score=2*(np.linalg.norm(self.goal-self.p[:2])-np.linalg.norm(delta))+.35*heading+.3*min(c,1)-.05*abs(w)
                if score>best: best=score; action=a
        return action
    def step(self,a):
        a=np.clip(a,-1,1); old=np.linalg.norm(self.goal-self.p[:2]); self.p=self.advance(self.p,a); self.last=a; self.t+=1
        dist=np.linalg.norm(self.goal-self.p[:2]); collision=self.clearance(self.p)<=0; success=dist<.35 and not collision
        reward=5*(old-dist)-.02-.03*abs(a[1])+10*success-10*collision
        return self.observe(),float(reward),bool(success or collision),self.t>=300,{'success':bool(success),'collision':bool(collision),'distance':float(dist)}
