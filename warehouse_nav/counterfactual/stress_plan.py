"""Predeclared static stress scenes with new carton positions/dimensions."""
import numpy as np
from warehouse_nav.simulation.scene_spec import SceneSpec
from warehouse_nav.planning.astar import Grid
from warehouse_nav.data.scenario_sampler import clear_line,wrap
from warehouse_nav.counterfactual.geometry import signed_clearance,box_clear_of_obstacles

PROTOCOL='cf21a_heldout_static_v1'
COHORTS={'offset_dim':('offset','dim','a',91000),
         'wide_bright':('wide','bright','b',92000)}
PAIRS=12
# Coordinates fixed BEFORE learned policy evaluation. Three boxes per cohort.
BOXES={'a':((-0.63,-4.55,1.0,.9),(.63,3.35,1.0,1.15),(11.65,-.95,1.1,.9)),
       'b':((.85,-4.15,1.2,1.05),(-.85,3.95,1.15,1.0),(-11.7,1.05,1.0,1.25))}

class StressSpec(SceneSpec):
    def extras(self):
        return [] if self.clutter=='none' else [tuple(b) for b in BOXES[self.clutter_pattern]]

def scenes(cohort):
    layout,light,pattern,_=COHORTS[cohort]
    specs={k:StressSpec(layout,light,c,pattern) for k,c in [('clean','none'),('clutter','unmapped')]}
    for b in specs['clutter'].extras():
        if not box_clear_of_obstacles(b,specs['clean'].actual(),padding=.08):raise ValueError('Clutter overlaps nominal scene')
    return specs

def make_route(cohort,seed,index):
    specs=scenes(cohort);clean=specs['clean'];clutter=specs['clutter']
    nominal=Grid(clean.planning(),inflation=.6);actual=Grid(clutter.actual(),inflation=.6)
    rng=np.random.default_rng(seed)
    # Four fixed missions per target, no checkpoint or risk-score access.
    box=clutter.extras()[index%3]
    for _ in range(6000):
        angle=rng.uniform(-np.pi,np.pi);axis=np.array([np.cos(angle),np.sin(angle)])
        normal=np.array([-axis[1],axis[0]])
        center=np.array(box[:2])+rng.uniform(-.16,.16)*normal
        start=center-rng.uniform(2.6,3.8)*axis;goal=center+rng.uniform(2.6,3.8)*axis
        if not clear_line(nominal,start,goal):continue
        if not all(actual.free(actual.cell(z)) for z in (start,goal)):continue
        if signed_clearance(np.stack([start,goal]),clutter.actual()).min()<.25:continue
        dist=float(np.linalg.norm(goal-start))
        path=np.linspace(start,goal,int(np.ceil(dist/.2))+1)
        if signed_clearance(path,clean.actual()).min()<.17:continue
        if signed_clearance(path,[box]).min()>-.2 or clear_line(actual,start,goal):continue
        # Preserve valid calibration pose geometry, independent of policy output.
        approach=(start-np.array(box[:2]));approach/=np.linalg.norm(approach)
        calibration=np.array(box[:2])+np.array([2.1,1.8,1.4])[:,None]*approach
        if any(abs(x-cx)<=l/2+.46 and abs(y-cy)<=w/2+.46 for x,y in calibration for cx,cy,l,w in clutter.actual()):continue
        # First 1.2s motion audit must start in open nominal geometry.
        yaw=float(wrap(angle+rng.choice([-1.,1.])*rng.uniform(.20,.35)))
        motion=start+np.linspace(0,.6,8)[:,None]*np.array([np.cos(yaw),np.sin(yaw)])
        if signed_clearance(motion,clean.actual()).min()<.2:continue
        try:detour=actual.plan(start,goal)
        except ValueError:continue
        detour_length=float(np.linalg.norm(np.diff(np.vstack([start,detour]),axis=0),axis=1).sum())
        if not 1.12<=detour_length/dist<=2.0:continue
        return dict(seed=int(seed),start=[*start.tolist(),yaw],goal=goal.tolist(),path=path.tolist(),
                    planned_length=dist,target_box=list(box),feasible_detour_length=detour_length,
                    target_index=index%3,heading_offset_rad=float(wrap(yaw-angle)))
    raise RuntimeError(f'Cannot sample predetermined stress mission {cohort}/{seed}; do not replace seed')

def make_plan(cohort):
    specs=scenes(cohort);seed=COHORTS[cohort][3]
    return dict(protocol=PROTOCOL,cohort=cohort,seed=seed,pairs=PAIRS,
                scenes={k:v.metadata() for k,v in specs.items()},
                missions=[make_route(cohort,seed+i,i) for i in range(PAIRS)])

def validate_plan(plan):
    import json
    cohort=plan['cohort'];specs=scenes(cohort);seed=COHORTS[cohort][3]
    if plan['protocol']!=PROTOCOL or plan['seed']!=seed or plan['pairs']!=PAIRS or len(plan['missions'])!=PAIRS:raise ValueError('Invalid stress plan')
    if plan['scenes']!=json.loads(json.dumps({k:v.metadata() for k,v in specs.items()})):raise ValueError('Stress scene mismatch')
    if [m['seed'] for m in plan['missions']]!=list(range(seed,seed+PAIRS)):raise ValueError('Stress seed mismatch')
    for i,m in enumerate(plan['missions']):
        if m['target_index']!=i%3 or m['target_box']!=list(specs['clutter'].extras()[i%3]):raise ValueError('Stress target mismatch')
    return specs
