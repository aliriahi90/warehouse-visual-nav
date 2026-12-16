"""Reproducible, controlled single-agent traffic fixtures; no simulator dependency."""
from dataclasses import dataclass,asdict
import numpy as np
from warehouse_nav.simulation.scene_spec import SceneSpec
from warehouse_nav.planning.astar import Grid
from warehouse_nav.data.scenario_sampler import clear_line

TRAFFIC_TYPES=("crossing","oncoming","slow_lead")
ACTOR_SIDE=.65
ACTOR_HEIGHT=.85
ACTOR_RADIUS=ACTOR_SIDE/np.sqrt(2)
ROBOT_RADIUS=.43

@dataclass(frozen=True)
class Track:
    start:tuple
    end:tuple
    speed:float
    delay:float

    def __post_init__(self):
        values=np.array([*self.start,*self.end,self.speed,self.delay])
        if not np.isfinite(values).all() or self.speed<=0 or self.delay<0 or np.linalg.norm(np.subtract(self.end,self.start))<1e-6:
            raise ValueError("Invalid traffic track")

    def position(self,t):
        if not np.isfinite(t) or t<0:raise ValueError("Invalid simulation clock")
        a=np.asarray(self.start,float);delta=np.asarray(self.end,float)-a
        fraction=np.clip((t-self.delay)*self.speed/np.linalg.norm(delta),0,1)
        return a+fraction*delta

@dataclass(frozen=True)
class TrafficScenario:
    name:str
    seed:int
    start:tuple
    goal:tuple
    yaw:float
    track:Track

    def path(self):
        return np.linspace(self.start,self.goal,max(2,int(np.ceil(self.length/.2))+1))

    @property
    def length(self):return float(np.linalg.norm(np.subtract(self.goal,self.start)))

    def metadata(self):return asdict(self)

def make_scenario(seed,name):
    """Fixed default warehouse; vary direction, aisle and actor timing by seed.

    Routes intentionally cross/interact, without adaptive timing to the evaluated policy.
    Both robot and actor paths are independently collision-checked against static racks.
    """
    rng=np.random.default_rng(seed)
    sign=float(rng.choice([-1,1]))
    if name=="crossing":
        # Three horizontal aisle centers between racks; actor travels along x=0.
        y=float(rng.choice([-5.05,-1.35,2.35]))
        d=float(rng.uniform(3.6,4.6));start=(-sign*d,y);goal=(sign*d,y)
        cross_sign=float(rng.choice([-1,1]));speed=float(rng.uniform(.65,.95))
        # Approximate encounter near the intersection, but fix timing before rollout.
        span=1.75
        delay=max(0.,d/.8-span/speed+float(rng.uniform(-1.,1.)))
        track=Track((0.,y-cross_sign*span),(0.,y+cross_sign*span),speed,delay)
    elif name=="oncoming":
        start=(0.,-sign*6.2);goal=(0.,sign*6.2)
        side=float(rng.choice([-1,1]))*.58
        track=Track((side,sign*7.6),(side,-sign*7.6),float(rng.uniform(.55,.85)),float(rng.uniform(0.,1.)))
    elif name=="slow_lead":
        start=(0.,-sign*6.2);goal=(0.,sign*6.2)
        track=Track((0.,-sign*float(rng.uniform(3.6,4.2))),(0.,sign*8.65),float(rng.uniform(.3,.5)),float(rng.uniform(0.,1.)))
    else:raise ValueError(f"Unknown traffic scenario: {name}")
    yaw=float(np.arctan2(goal[1]-start[1],goal[0]-start[0])+rng.uniform(-.08,.08))
    s=TrafficScenario(name,int(seed),start,goal,yaw,track)
    validate_scenario(s)
    return s

def validate_scenario(s):
    obstacles=SceneSpec().actual()
    if not clear_line(Grid(obstacles,inflation=ROBOT_RADIUS+.1),s.start,s.goal):
        raise ValueError("Robot reference route intersects static map")
    if not clear_line(Grid(obstacles,inflation=ACTOR_RADIUS+.1),s.track.start,s.track.end):
        raise ValueError("Actor route intersects static map")
    if np.linalg.norm(np.subtract(s.start,s.track.start))<ROBOT_RADIUS+ACTOR_RADIUS+.5:
        raise ValueError("Traffic starts too close to robot")
    if np.linalg.norm(np.subtract(s.goal,s.track.end))<ROBOT_RADIUS+ACTOR_RADIUS+.5:
        raise ValueError("Parked traffic blocks goal")

def make_suite(seed,episodes,types=TRAFFIC_TYPES):
    if episodes<1 or not types or len(set(types))!=len(types) or set(types)-set(TRAFFIC_TYPES) or seed<0:
        raise ValueError("Invalid scenario schedule")
    names=[types[i%len(types)] for i in range(episodes)]
    np.random.default_rng(seed).shuffle(names)
    return [make_scenario(seed+i,name) for i,name in enumerate(names)]
