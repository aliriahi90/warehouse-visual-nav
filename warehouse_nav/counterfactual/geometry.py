"""Analytic local feasibility labels, NOT simulator contacts or a safety certificate."""
import numpy as np

HORIZON = 10
DT = .1
ROBOT_RADIUS = .43
MARGIN = .05
SCALE = np.array([1.2, 1.5])
BOX_SIZE = .48
BOX_HEIGHT = .80

def signed_clearance(points, obstacles):
    """Minimum signed distance from disc boundary to static axis-aligned rectangles."""
    p = np.asarray(points, dtype=float)
    obs = np.asarray(obstacles, dtype=float).reshape(-1, 4)
    if not len(obs):
        return np.full(p.shape[:-1], 12.)
    q = np.abs(p[..., None, :2] - obs[:, :2]) - obs[:, 2:] / 2
    sdf = np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(np.maximum(q[..., 0], q[..., 1]), 0)
    return sdf.min(axis=-1) - ROBOT_RADIUS

def integrate(pose, velocity, actions, substeps=5):
    """Acceleration-limited unicycle approximation at 20 ms by default."""
    a = np.asarray(actions, dtype=float)
    if a.ndim != 2 or a.shape[1] != 2 or not np.isfinite(a).all() or np.max(np.abs(a)) > 1.00001:
        raise ValueError("Expected bounded normalized action chunk [H,2]")
    p = np.asarray(pose, dtype=float).copy()
    vel = np.asarray(velocity, dtype=float).copy()
    if p.shape != (3,) or vel.shape != (2,) or not np.isfinite(np.r_[p,vel]).all() or substeps < 1:
        raise ValueError("Invalid pose, velocity or substeps")
    path = [p.copy()]
    h = DT / substeps
    for command in a * SCALE:
        for _ in range(substeps):
            vel += np.clip(command - vel, -np.array([.8,3.])*h, np.array([.8,3.])*h)
            angle = vel[1] * h
            p[:2] += vel[0] * h * np.sinc(angle/(2*np.pi)) * np.array([np.cos(p[2]+angle/2),np.sin(p[2]+angle/2)])
            p[2] += angle
            path.append(p.copy())
    return np.array(path)

def candidate_library():
    """Deterministic short-horizon commands (not copied expert demonstrations)."""
    actions = []
    for v in (0., .25, .55, .85):
        for w in (-.65, 0., .65):
            actions.append(np.tile([v, w], (HORIZON,1)))
    for w in (-.8,.8):
        for v in (.4,.7):
            a=np.tile([v,w],(HORIZON,1)); a[HORIZON//2:,1]=-w*.75; actions.append(a)
    return np.asarray(actions, dtype=np.float32)

def labels(pose, velocity, goal, actions, obstacles, paths=None):
    if paths is None: paths=np.array([integrate(pose,velocity,a) for a in actions])
    clearance=signed_clearance(paths[...,:2],obstacles).min(axis=1)
    progress=np.linalg.norm(goal-pose[:2])-np.linalg.norm(goal-paths[:,-1,:2],axis=-1)
    hazardous=(clearance < MARGIN)
    # Exclude fragile near-threshold labels from ranking and classifier loss.
    certain=(clearance <= MARGIN-.025) | (clearance >= MARGIN+.025)
    feasible=(~hazardous)&certain
    utility=np.where(feasible,progress-.025*np.abs(actions[...,1]).mean(1),-np.inf)
    best=int(np.argmax(utility)) if feasible.any() else -1
    return dict(clearance=clearance.astype(np.float32),progress=progress.astype(np.float32),
                risk=hazardous.astype(np.uint8),certain=certain.astype(np.uint8),best=best)

def box_clear_of_obstacles(box, obstacles, padding=.08):
    obs=np.asarray(obstacles,float).reshape(-1,4); b=np.asarray(box,float)
    return bool(np.all(np.any(np.abs(obs[:,:2]-b[:2]) > (obs[:,2:]+b[2:])/2+padding,axis=1)))

def pose_state(pose, velocity, goal):
    c,s=np.cos(pose[2]),np.sin(pose[2]); d=np.asarray(goal)-pose[:2]
    return np.array([c*d[0]+s*d[1],-s*d[0]+c*d[1],*velocity],np.float32)

def make_pair(seed, obstacles, max_attempts=1600):
    """Generate one matched triple: nominal, hazard, non-interfering control.

    Camera-only observations; start state and candidate actions identical. Placement
    chosen by analytic clearance, not by any learned model. Corrected label is the
    best feasible lattice candidate, or -1 if none. Control preserves nominal risk.
    """
    rng=np.random.default_rng(seed); obs=list(obstacles); actions=candidate_library()
    for _ in range(max_attempts):
        xy=rng.uniform([-13.5,-8.6],[13.5,8.6]); yaw=rng.uniform(-np.pi,np.pi)
        pose=np.r_[xy,yaw]; f=np.array([np.cos(yaw),np.sin(yaw)]); lateral=np.array([-f[1],f[0]])
        velocity=np.array([rng.uniform(.4,.95),rng.uniform(-.15,.15)])
        goal=xy+f*rng.uniform(.9,1.5)+lateral*rng.uniform(-.25,.25)
        if min(signed_clearance(np.stack([xy,goal]),obs))<.15: continue
        paths=np.array([integrate(pose,velocity,a) for a in actions])
        nominal=labels(pose,velocity,goal,actions,obs,paths); j=nominal['best']
        if j<0 or nominal['progress'][j]<.30 or nominal['clearance'][j]<.13:continue
        # Obstacle just beyond initial footprint and across nominal swept disc.
        hazard=None
        for _i in range(12):
            pos=xy+f*rng.uniform(.96,1.35)+lateral*rng.uniform(-.22,.22)
            b=(*pos,BOX_SIZE,BOX_SIZE)
            if not box_clear_of_obstacles(b,obs) or signed_clearance(xy,[b])<.15:continue
            lab=labels(pose,velocity,goal,actions,obs+[b],paths)
            if lab['risk'][j] and lab['certain'][j] and lab['best']>=0:
                hazard=(b,lab);break
        if hazard is None: continue
        ctrl=None
        for _i in range(24):
            pos=xy+f*rng.uniform(1.35,2.05)+lateral*rng.choice([-1,1])*rng.uniform(.6,.85)
            b=(*pos,BOX_SIZE,BOX_SIZE)
            if not box_clear_of_obstacles(b,obs) or signed_clearance(xy,[b])<.15: continue
            lab=labels(pose,velocity,goal,actions,obs+[b],paths)
            if not lab['risk'][j] and lab['certain'][j]:
                ctrl=(b,lab);break
        if ctrl is None:continue
        labs=[nominal,hazard[1],ctrl[1]]
        return dict(seed=int(seed),pose=pose.tolist(),velocity=velocity.tolist(),goal=goal.tolist(),
                    state=pose_state(pose,velocity,goal).tolist(),actions=actions.tolist(),
                    boxes=[None,list(hazard[0]),list(ctrl[0])],
                    clearance=np.stack([x['clearance'] for x in labs]).tolist(),
                    progress=np.stack([x['progress'] for x in labs]).tolist(),
                    risk=np.stack([x['risk'] for x in labs]).tolist(),
                    certain=np.stack([x['certain'] for x in labs]).tolist(),
                    best=[x['best'] for x in labs])
    raise RuntimeError(f"No matched fixture for seed {seed}; don't silently replace seeds")

def projected_box_pixels(pose, box, intrinsic, original_depth, changed_depth, tolerance=.12):
    """Verify rendered optical depth agrees with a projected 3-D carton.
    Count pixels where new carton should be in front and measured depth agrees.
    This checks camera orientation, transform updates, visibility, and stale frames.
    """
    d0=np.asarray(original_depth).squeeze(); d1=np.asarray(changed_depth).squeeze()
    K=np.asarray(intrinsic,float)
    if d0.shape!=d1.shape or d0.ndim!=2 or K.shape!=(3,3):raise ValueError('Bad camera shapes')
    x,y,yaw=pose; c,s=np.cos(yaw),np.sin(yaw)
    origin=np.array([x+.34*c,y+.34*s,.45]);v,u=np.indices(d0.shape)
    dirs=np.stack([c+(u-K[0,2])/K[0,0]*s,
                   s-(u-K[0,2])/K[0,0]*c,
                   -(v-K[1,2])/K[1,1]],axis=-1)
    dirs=np.where(np.abs(dirs)<1e-10,1e-10,dirs)
    cx,cy,l,w=box
    lo=np.array([cx-l/2,cy-w/2,0.]);hi=np.array([cx+l/2,cy+w/2,BOX_HEIGHT])
    t1=(lo-origin)/dirs;t2=(hi-origin)/dirs
    near=np.minimum(t1,t2).max(-1);far=np.maximum(t1,t2).min(-1)
    expected=(far>=near)&(near>.1)&(near<20)&(d0>near+.08)
    agree=expected&(np.abs(d1-near)<tolerance)&(d0-d1>.08)
    return int(agree.sum()),int(expected.sum())
