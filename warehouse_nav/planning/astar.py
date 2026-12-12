import heapq
import numpy as np

class Grid:
    def __init__(self, obstacles, resolution=.2, inflation=.5):
        self.res=resolution; self.origin=np.array([-15.,-10.]); self.shape=(150,100) if resolution==.2 else tuple(np.ceil(np.array([30,20])/resolution).astype(int))
        x,y=np.meshgrid(*[self.origin[i]+(np.arange(n)+.5)*resolution for i,n in enumerate(self.shape)],indexing='ij')
        self.blocked=np.zeros(self.shape,bool)
        for cx,cy,l,w in obstacles:
            self.blocked |= (abs(x-cx)<=l/2+inflation)&(abs(y-cy)<=w/2+inflation)
    def cell(self,p): return tuple(np.floor((np.asarray(p)-self.origin)/self.res).astype(int))
    def point(self,c): return self.origin+(np.asarray(c)+.5)*self.res
    def free(self,c): return all(0<=c[i]<self.shape[i] for i in range(2)) and not self.blocked[c]
    def plan(self,start,goal):
        a,b=self.cell(start),self.cell(goal)
        if not self.free(a) or not self.free(b): raise ValueError('Start or goal occupied')
        q=[(0.,0.,a)]; cost={a:0.}; parent={}
        while q:
            _,g,u=heapq.heappop(q)
            if g>cost[u]: continue
            if u==b:
                path=[u]
                while u!=a: u=parent[u]; path.append(u)
                return np.array([self.point(c) for c in path[::-1]]+[np.asarray(goal)])
            for dx,dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
                v=(u[0]+dx,u[1]+dy)
                if not self.free(v) or (dx and dy and not(self.free((u[0]+dx,u[1])) and self.free((u[0],u[1]+dy)))): continue
                ng=g+np.hypot(dx,dy)
                if ng<cost.get(v,np.inf):
                    cost[v]=ng; parent[v]=u; heapq.heappush(q,(ng+np.hypot(v[0]-b[0],v[1]-b[1]),ng,v))
        raise ValueError('No path')
    def sample_goal(self,start,rng,min_distance=5):
        for _ in range(200):
            p=self.point(tuple(rng.integers(self.shape)))
            if np.linalg.norm(p-start)<min_distance or not self.free(self.cell(p)): continue
            try: return p,self.plan(start,p)
            except ValueError: pass
        raise RuntimeError('No reachable goal sampled')
