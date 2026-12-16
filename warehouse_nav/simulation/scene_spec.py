"""Pure scene geometry: shared by simulator, planners and reproducibility checks."""
from dataclasses import dataclass
import numpy as np

LAYOUTS=("default","wide","offset")
LIGHTING={"normal":3000.,"dim":750.,"bright":6500.}
CLUTTER=("none","mapped","unmapped")
WALLS=((0,10,30,.2),(0,-10,30,.2),(15,0,.2,20),(-15,0,.2,20))

@dataclass(frozen=True)
class SceneSpec:
    layout:str="default"
    lighting:str="normal"
    clutter:str="none"
    clutter_pattern:str="a"
    def __post_init__(self):
        if self.layout not in LAYOUTS or self.lighting not in LIGHTING or self.clutter not in CLUTTER or self.clutter_pattern not in ("a","b"):
            raise ValueError("Invalid scene option")
    def racks(self):
        # Default coordinates exactly match the V3 warehouse.
        aisle=3.0 if self.layout=="wide" else 2.5
        width=20.;depth=1.2;y=-width/2+aisle+depth/2;rows=[];i=0
        while y+depth/2<width/2-aisle:
            for j,x in enumerate((-5.5,5.5)):
                if self.layout=="wide":x*=6./5.5
                dy=(.35 if (i+j)%2==0 else -.35) if self.layout=="offset" else 0.
                rows.append((float(x),float(y+dy),8.,depth))
            y+=depth+aisle;i+=1
        return rows
    def extras(self):
        if self.clutter=="none":return []
        # Small physical cartons in open corridors; static, not moving agents.
        return [(.45,-4.8,.7,.7),(-.4,3.,.65,.65),(11.5,-.5,.8,.6)] if self.clutter_pattern=="a" else [(-.45,-1.4,.65,.7),(.35,5.8,.7,.65),(-11.5,1.5,.65,.8)]
    def actual(self):return self.racks()+list(WALLS)+self.extras()
    def planning(self):return self.racks()+list(WALLS)+(self.extras() if self.clutter=="mapped" else [])
    def metadata(self):
        return dict(layout=self.layout,lighting=self.lighting,clutter=self.clutter,clutter_pattern=self.clutter_pattern,
                    light_intensity=LIGHTING[self.lighting],actual_obstacles=self.actual(),planning_obstacles=self.planning())

def add_scene_args(parser,challenge=True):
    parser.add_argument("--layout",choices=LAYOUTS,default="default")
    parser.add_argument("--lighting",choices=tuple(LIGHTING),default="normal")
    parser.add_argument("--clutter",choices=CLUTTER,default="none")
    parser.add_argument("--clutter-pattern",choices=["a","b"],default="a")
    if challenge:parser.add_argument("--challenge-only",action="store_true",help="Require nominal route to intersect unmapped clutter clearance")
def scene_from_args(args):
    s=SceneSpec(args.layout,args.lighting,args.clutter,args.clutter_pattern)
    if getattr(args,"challenge_only",False) and s.clutter!="unmapped":
        raise ValueError("--challenge-only requires --clutter unmapped")
    return s

def sample_scene_scenario(spec,seed,name,init,challenge_only=False):
    """Same planner for all policies. Reject physically occupied resets/unsolvable pairs."""
    from warehouse_nav.planning.astar import Grid
    from warehouse_nav.data.scenario_sampler import ScenarioSampler,clear_line
    nominal=Grid(spec.planning(),inflation=init["obstacle_clearance"])
    sampler=ScenarioSampler(nominal,seed,init["minimum_goal_distance"],init["random_start"],init["random_heading"])
    if spec.clutter!="unmapped":
        return sampler.sample(name)
    actual=Grid(spec.actual(),inflation=init["obstacle_clearance"])
    for _ in range(100):
        s=sampler.sample(name)
        if not actual.free(actual.cell(s.start)) or not actual.free(actual.cell(s.goal)):continue
        if challenge_only and all(clear_line(actual,a,b) for a,b in zip(s.path[:-1],s.path[1:])):continue
        try:actual.plan(s.start,s.goal)
        except ValueError:continue
        return s
    raise RuntimeError(f"No feasible scenario for {name}, seed={seed}, challenge={challenge_only}")
