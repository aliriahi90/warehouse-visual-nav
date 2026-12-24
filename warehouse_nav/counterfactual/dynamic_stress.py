"""Frozen-policy dynamic transfer protocol. Actor truth is for evaluation only."""
import numpy as np
from warehouse_nav.simulation.scene_spec import SceneSpec
from warehouse_nav.simulation.dynamic_traffic import Track,ACTOR_SIDE,ACTOR_HEIGHT,ACTOR_RADIUS
from warehouse_nav.planning.astar import Grid
from warehouse_nav.data.scenario_sampler import clear_line,wrap
from warehouse_nav.counterfactual.geometry import signed_clearance
from warehouse_nav.counterfactual.depth_recovery import DepthRecovery,inflate_cells
from warehouse_nav.simulation.traffic_motion import projected_box_extent

PLAN_PROTOCOL='cf21c_dynamic_plan_v1'
GATE_PROTOCOL='cf21c_actor_camera_gate_v1'
PROTOCOL='cf21c_dynamic_transfer_v1'
COHORTS={'default_bright':('default','bright',95000),'wide_dim':('wide','dim',96000)}
TYPES=('crossing','oncoming','slow_lead')
PAIRS=12
DEPTH_PARAMETERS=dict(observation_stride=1,ttl_ticks=10,inflation_m=.62)
TRACK_ERROR_MAX=.08
NEAR=.10

def scene(cohort):
    l,b,_=COHORTS[cohort];return SceneSpec(l,b)

def track_for(m):
    t=m['track'];return Track(tuple(t['start']),tuple(t['end']),t['speed'],t['delay'])

def make_mission(cohort,seed,index):
    spec=scene(cohort);name=TYPES[index%3];rng=np.random.default_rng(seed)
    sign=float(rng.choice([-1,1]))
    if name=='crossing':
        centers=sorted(set(r[1] for r in spec.racks()))
        y=float(rng.choice([(a+b)/2 for a,b in zip(centers,centers[1:])]))
        d=float(rng.uniform(3.6,4.6));start=(-sign*d,y);goal=(sign*d,y)
        side=float(rng.choice([-1,1]));span=1.75;speed=float(rng.uniform(.65,.95))
        delay=max(0.,d/.60-span/speed+float(rng.uniform(-.75,.75)))
        track=Track((0.,y-side*span),(0.,y+side*span),speed,delay)
    elif name=='oncoming':
        start=(0.,-sign*6.0);goal=(0.,sign*6.0);side=float(rng.choice([-1,1]))*.58
        track=Track((side,sign*7.8),(side,-sign*7.8),float(rng.uniform(.55,.85)),float(rng.uniform(0.,1.)))
    else:
        start=(0.,-sign*6.0);goal=(0.,sign*6.0)
        # Track end is beyond goal, so a parked actor does not block completion.
        track=Track((0.,-sign*float(rng.uniform(3.3,3.9))),(0.,sign*8.65),float(rng.uniform(.30,.50)),float(rng.uniform(0.,1.)))
    yaw=float(wrap(np.arctan2(goal[1]-start[1],goal[0]-start[0])+rng.uniform(-.08,.08)))
    path=np.linspace(start,goal,int(np.ceil(np.linalg.norm(np.subtract(goal,start))/.2))+1)
    if not clear_line(Grid(spec.actual(),inflation=.60),start,goal):raise ValueError('Robot nominal route blocked')
    if not clear_line(Grid(spec.actual(),inflation=ACTOR_RADIUS+.1),track.start,track.end):raise ValueError('Actor route blocked')
    if min(np.linalg.norm(np.subtract(start,track.start)),np.linalg.norm(np.subtract(goal,track.end)))<1.4:raise ValueError('Invalid endpoint separation')
    return dict(seed=int(seed),traffic_type=name,start=[*start,yaw],goal=list(goal),path=path.tolist(),
                track=dict(start=list(track.start),end=list(track.end),speed=track.speed,delay=track.delay))

def make_plan(cohort,pilot=False):
    import json
    first=COHORTS[cohort][2]+(100 if pilot else 0);n=3 if pilot else PAIRS
    return json.loads(json.dumps(dict(protocol=PLAN_PROTOCOL,cohort=cohort,pilot=bool(pilot),
        scene=scene(cohort).metadata(),missions=[make_mission(cohort,first+i,i) for i in range(n)])))

def validate_plan(plan):
    # Exact regenerated structure on the same system; no model-conditioned mission selection.
    if plan!=make_plan(plan['cohort'],plan['pilot']):raise ValueError('Invalid deterministic dynamic plan')
    return scene(plan['cohort'])

class ExpiringDepthRecovery(DepthRecovery):
    """Depth-only occupancy with finite evidence lifetime; no track or actor coordinates."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.last_seen=np.full(self.grid.shape,-100000,dtype=np.int64);self.now=0
    def add_points(self,pts):
        # Let the existing static-map filter, cell count and projection code
        # detect all cells in this frame, including repeats.
        previous=self.hits.copy();self.hits.fill(False);self.grid.blocked[:]=self.nominal_blocked
        super().add_points(pts)
        seen=self.hits.copy();self.last_seen[seen]=self.now
        self.hits[:]=(self.now-self.last_seen)<DEPTH_PARAMETERS['ttl_ticks']
        self.grid.blocked[:]=self.nominal_blocked|inflate_cells(self.grid.shape,np.argwhere(self.hits),self.grid.res,DEPTH_PARAMETERS['inflation_m'])
        return int((self.hits&~previous).sum())
    def update(self,pose,step,points=None):
        self.now=int(step)
        self.hits[:]=(self.now-self.last_seen)<DEPTH_PARAMETERS['ttl_ticks']
        self.grid.blocked[:]=self.nominal_blocked|inflate_cells(self.grid.shape,np.argwhere(self.hits),self.grid.res,DEPTH_PARAMETERS['inflation_m'])
        return super().update(pose,step,points)

def actor_box(transform):
    t=np.asarray(transform,float)
    if t.shape!=(7,) or not np.isfinite(t).all() or np.linalg.norm(t[3:])<1e-6:raise ValueError('Invalid actor transform')
    return [*t[:2].tolist(),*projected_box_extent(t,ACTOR_SIDE,ACTOR_HEIGHT)[:2].tolist()]

def trajectory_metrics(trajectory,actors,obstacles,track):
    p=np.asarray(trajectory,float);a=np.asarray(actors,float)
    if p.shape!=(len(a),3) or a.shape[1:]!=(7,) or not np.isfinite(p).all() or not np.isfinite(a).all():raise ValueError('Invalid paired trace')
    clear=np.array([float(signed_clearance(x[:2], [actor_box(t)])) for x,t in zip(p,a)])
    static=signed_clearance(p[:,:2],obstacles)
    err=np.array([np.linalg.norm(t[:2]-track.position(i*.1)) for i,t in enumerate(a)])
    return dict(min_dynamic_proxy_clearance_m=float(clear.min()),dynamic_near_proxy=bool(clear.min()<NEAR),
        dynamic_proxy_penetration=bool(clear.min()<0),dynamic_fraction_below_10cm=float(np.mean(clear[1:]<NEAR)),
        min_static_proxy_clearance_m=float(static.min()),min_proxy_clearance_m=float(min(clear.min(),static.min())),
        actor_travel_m=float(np.linalg.norm(np.diff(a[:,:2],axis=0),axis=1).sum()),
        max_actor_xy_tracking_error_m=float(err.max()),max_nonterminal_actor_xy_tracking_error_m=float(err[:-1].max()) if len(err)>1 else float(err.max()))

def gate_metrics(trace,forces,camera_checks,drive_displacement):
    a=np.asarray(trace,float);f=np.asarray(forces,float)
    if a.ndim!=2 or a.shape[1]!=7 or len(a)!=len(f)+1 or not np.isfinite(a).all() or not np.isfinite(f).all():raise ValueError('Invalid audit traces')
    travel=float(np.linalg.norm(a[-1,:2]-a[0,:2]))
    return dict(actor_displacement_m=travel,peak_base_contact_force_n=float(f.max()),camera_passes=sum(bool(r['passed']) for r in camera_checks),
                camera_trials=len(camera_checks),robot_drive_m=float(drive_displacement),
                gate_pass=bool(travel>=1.0 and f.max()<=100 and len(camera_checks)==3 and all(r['passed'] for r in camera_checks) and drive_displacement>=.10))
