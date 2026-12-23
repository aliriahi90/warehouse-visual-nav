"""Pure geometry for paired development missions; never used to select commands."""
import numpy as np
from warehouse_nav.simulation.scene_spec import SceneSpec
from warehouse_nav.planning.astar import Grid
from warehouse_nav.data.scenario_sampler import clear_line,wrap
from warehouse_nav.counterfactual.geometry import signed_clearance

COHORTS={'hard':('default','normal','a'), 'shift':('offset','dim','b')}
PROTOCOL='cf19a_paired_physics_dev_v1'

def scenes(cohort):
    layout,lighting,pattern=COHORTS[cohort]
    return {k:SceneSpec(layout,lighting,clutter,pattern) for k,clutter in [('clean','none'),('clutter','unmapped')]}

def make_route(cohort,seed):
    """Random short route directed at a real unmapped box; actual free detour exists."""
    ss=scenes(cohort);clean=ss['clean'];clutter=ss['clutter']
    nominal=Grid(clean.planning(),inflation=.6)
    actual=Grid(clutter.actual(),inflation=.6)
    rng=np.random.default_rng(seed)
    boxes=clutter.extras()
    for _ in range(2000):
        box=boxes[int(rng.integers(len(boxes)))]
        angle=rng.uniform(-np.pi,np.pi);axis=np.array([np.cos(angle),np.sin(angle)])
        normal=np.array([-axis[1],axis[0]])
        center=np.array(box[:2])+rng.uniform(-.15,.15)*normal
        start=center-rng.uniform(2.2,3.5)*axis
        goal=center+rng.uniform(2.2,3.5)*axis
        if not clear_line(nominal,start,goal):continue
        if not all(actual.free(actual.cell(z)) for z in (start,goal)):continue
        if signed_clearance(np.stack([start,goal]),clutter.actual()).min()<.22:continue
        dist=float(np.linalg.norm(goal-start))
        path=np.linspace(start,goal,int(np.ceil(dist/.2))+1)
        if signed_clearance(path,clean.actual()).min()<.12:continue
        if signed_clearance(path,[box]).min()>-.15:continue
        if clear_line(actual,start,goal):continue
        try:detour=actual.plan(start,goal)
        except ValueError:continue
        if len(detour)<2:continue
        detour_length=float(np.linalg.norm(np.diff(np.vstack([start,detour]),axis=0),axis=1).sum())
        if detour_length>2*dist:continue
        yaw=float(wrap(angle+rng.uniform(-.12,.12)))
        return dict(seed=int(seed),start=[*start.tolist(),yaw],goal=goal.tolist(),path=path.tolist(),
                    planned_length=dist,target_box=list(box),feasible_detour_length=detour_length)
    raise RuntimeError(f'Cannot sample route for {cohort}, seed={seed}')

def make_plan(cohort,pairs,seed):
    if cohort not in COHORTS or pairs<1 or seed<80000:raise ValueError('Use new development seeds >=80000 and positive count')
    return dict(protocol=PROTOCOL,cohort=cohort,seed=seed,pairs=pairs,
                scenes={k:v.metadata() for k,v in scenes(cohort).items()},
                missions=[make_route(cohort,seed+i) for i in range(pairs)])
