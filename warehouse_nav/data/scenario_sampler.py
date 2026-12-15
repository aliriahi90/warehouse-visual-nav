"""Seeded scenario quotas and collision-inflated route sampling (static map)."""
from dataclasses import dataclass
import numpy as np

NAMES = ("straight_navigation", "intersection_turns", "long_complex_routes", "heading_recovery")

def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi

def schedule(probabilities, episodes, seed):
    if set(probabilities) != set(NAMES) or episodes < 1:
        raise ValueError("Expected four known scenarios and positive episodes")
    weights = np.array([probabilities[n] for n in NAMES], float)
    if not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("Invalid scenario weights")
    target = episodes * weights / weights.sum()
    counts = target.astype(int)
    for i in np.argsort(-(target-counts))[:episodes-counts.sum()]:
        counts[i] += 1
    names = np.repeat(NAMES, counts)
    np.random.default_rng(seed).shuffle(names)
    return names.tolist()

def clear_line(grid, a, b):
    """Conservative grid supercover proxy: densely sample and reject corner cuts."""
    a,b=np.asarray(a),np.asarray(b)
    cells = [grid.cell(p) for p in np.linspace(a,b,max(2,int(np.ceil(np.linalg.norm(b-a)/(grid.res/8)))+1))]
    previous=cells[0]
    for cell in cells:
        if not grid.free(cell):
            return False
        if cell[0]!=previous[0] and cell[1]!=previous[1]:
            if not (grid.free((cell[0],previous[1])) and grid.free((previous[0],cell[1]))):
                return False
        previous=cell
    return True

def simplify(grid, path):
    path=np.asarray(path,float)
    if len(path)<2: return path
    result=[path[0]]; i=0
    while i<len(path)-1:
        j=len(path)-1
        while j>i+1 and not clear_line(grid,path[i],path[j]): j-=1
        result.append(path[j]);i=j
    return np.asarray(result)

def statistics(path):
    seg=np.diff(path,axis=0); lengths=np.linalg.norm(seg,axis=1); seg=seg[lengths>1e-6]
    angles=np.arctan2(seg[:,1],seg[:,0])
    return float(lengths.sum()),float(np.abs(wrap(np.diff(angles))).sum())

@dataclass
class Scenario:
    name:str
    start:np.ndarray
    goal:np.ndarray
    yaw:float
    path:np.ndarray
    path_length:float
    turn_complexity:float

class ScenarioSampler:
    def __init__(self,grid,seed,min_goal_distance=5.,random_start=True,random_heading=True):
        self.grid=grid;self.rng=np.random.default_rng(seed);self.min_distance=min_goal_distance
        self.random_start=random_start;self.random_heading=random_heading
        self.cells=np.argwhere(~grid.blocked)
        if len(self.cells)<2: raise ValueError("Not enough free cells")
    def point(self):
        return self.grid.point(tuple(self.cells[self.rng.integers(len(self.cells))]))
    def sample(self,name):
        if name not in NAMES: raise ValueError(name)
        for _ in range(500):
            start=self.point() if self.random_start else np.array([-12.,0.])
            goal=self.point(); distance=np.linalg.norm(goal-start)
            if distance<self.min_distance:continue
            # Fast straight-route rejection; keep requested categories honest.
            line=clear_line(self.grid,start,goal)
            if name=="straight_navigation" and not line:continue
            if name in ("intersection_turns","long_complex_routes") and line:continue
            try:path=self.grid.plan(start,goal)
            except ValueError:continue
            compact=simplify(self.grid,np.vstack([start,path]))
            length,turn=statistics(compact)
            if name=="intersection_turns" and not (turn>=.65 and turn<2.9):continue
            if name=="long_complex_routes" and not (length>=15 and turn>=1.2):continue
            # Densify the simplified path to keep the shared lookahead meaningful.
            route=[compact[0]]
            for a,b in zip(compact[:-1],compact[1:]):
                route.extend(np.linspace(a,b,max(2,int(np.ceil(np.linalg.norm(b-a)/self.grid.res))+1))[1:])
            path=np.asarray(route)
            first=path[1]-path[0]; heading=np.arctan2(first[1],first[0])
            offset=self.rng.uniform(-.25,.25) if self.random_heading else 0.
            if name=="heading_recovery":offset=self.rng.choice([-1,1])*self.rng.uniform(np.pi/3,np.pi)
            return Scenario(name,start,goal,float(wrap(heading+offset)),path,length,turn)
        raise RuntimeError(f"Could not sample requested scenario {name}; adjust map or constraints")
